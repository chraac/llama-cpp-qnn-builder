#!/bin/bash
# h1197 -- verify the SOFTPLUS negative-tail fix and that the device-KV text
# gates are unchanged.
#
# 1) op test: THREE process loads of
#       test-backend-ops -o SILU,SIGMOID,SOFTPLUS -b GAUDI0
#    with GGML_GAUDI_CLAIM_EXTRA=1 GGML_TEST_PRINT_ERR=1. Every f32 case must
#    read OK; the "neg" case (inputs [-16.6,-16.0]) NMSE is quoted. h1196 read
#    0.098-0.0995 FAIL 3/3 before the fix.
# 2) D text (device-KV, -kvo + CLAIM_DELTA/HOST_BUFT/ATTN_D256) must stay
#    5329eb6234e42966.  CLAIM_EXTRA is OFF in this cell -> SOFTPLUS runs on the
#    CPU, so the kernel change must NOT reach it.
# 3) S text (host-KV, -nkvo, no claim env) must stay b9b2f7f502141027.
# 4) SOFTPLUS-only cell (CLAIM_EXTRA=1 + SILU/SIGMOID off) WILL change its sha
#    (old f7d0ccb4e74ca20f); reported, NOT gated.
#
# 6 process loads (3 op tests + 3 llama-cli). GGML_GAUDI_LAUNCH comes from the
# driver. No OP_TRACE anywhere.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1197: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
rev=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/tmp/h1197
mkdir -p "$OUT"
strip() { sed -E 's/\x1b\[[0-9;]*m//g'; }

M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF_D=5329eb6234e42966
REF_S=b9b2f7f502141027
OLD_SP=f7d0ccb4e74ca20f
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
SP_ONLY="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0"

echo "===================== H1197 SOFTPLUS NEG-TAIL FIX ====================="
echo "rev=$rev  $(date +%H:%M:%S)  $(grep MemAvailable /proc/meminfo)"
echo "bin: $(ls -l test-backend-ops | awk '{print $5" bytes  "$6" "$7" "$8}')"

# ---------------------------------------------------------------------------
# 1) op test, three runs
# ---------------------------------------------------------------------------
base="GGML_GAUDI_CLAIM_EXTRA=1 GGML_TEST_PRINT_ERR=1"
OPS="SILU,SIGMOID,SOFTPLUS"
for k in 1 2 3; do
    log="$OUT/ops_run${k}.log"
    env $base ./test-backend-ops -o "$OPS" -b GAUDI0 > "$log" 2>&1
    rc=$?
    echo "===== ops run ${k} rc=$rc bytes=$(wc -c < "$log") ====="
    echo "----- ops run ${k} per-case (ERRDBG nmse, then verdict) -----"
    grep -aE '\[ERRDBG\]|^  [A-Z0-9_]+\(' "$log" | strip | sed 's/^/  /'
    echo "----- ops run ${k} fail/determinism -----"
    grep -aE 'ERR =|not deterministic|NaN |inf mismatch|compare failed' "$log" | strip | sed 's/^/  /'
    echo "----- ops run ${k} summary -----"
    grep -aE 'tests passed|backends passed|Failing tests' "$log" | strip | sed 's/^/  /'
    if [ -n "${RUN_LOG_PATH:-}" ] && mkdir -p "$RUN_LOG_PATH/gaudi" 2>/dev/null; then
        cp -f "$log" "$RUN_LOG_PATH/gaudi/h1197_ops_run${k}.${rev}.log" \
            && echo "  SAVED=$RUN_LOG_PATH/gaudi/h1197_ops_run${k}.${rev}.log"
    fi
done

# ---------------------------------------------------------------------------
# 2-4) text cells
# ---------------------------------------------------------------------------
text_sha() {  # text_sha <file>
    tr -d '\r' < "$1" | strip | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16
}

LAST_SHA=''
run_text() {  # run_text <tag> <kv flag> <extra env string>
    local tag="$1" kv="$2" extra="$3"
    echo "===================== TEXT $tag  kv=$kv  ENV=<$extra> ====================="
    # shellcheck disable=SC2086
    env $extra GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        timeout 900 ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 $kv --temp 0 -st \
        > "$OUT/${tag}.out" 2> "$OUT/${tag}.err" < /dev/null
    echo "rc=$?"
    grep -aE 'eval time|prompt eval time|tokens per second' "$OUT/${tag}.err" | tail -3 | sed 's/^/  PERF /'
    grep -aiE 'not supported|cannot run|ggml_abort|abort|fault|stale|corrupt|busy|ioctl' "$OUT/${tag}.err" | head -6 | sed 's/^/  SIG /'
    if [ "$(wc -c < "$OUT/${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -20 "$OUT/${tag}.err" | sed 's/^/    /'
    fi
    local sha; sha=$(text_sha "$OUT/${tag}.out")
    LAST_SHA="$sha"
    echo "TEXT_SHA_$tag=$sha"
    echo "TEXT_$tag<<<"
    tr -d '\r' < "$OUT/${tag}.out" | strip | sed -n "/^> Once upon a time/,\$p" | head -5
    echo ">>>"
    if [ -n "${RUN_LOG_PATH:-}" ]; then
        cp -f "$OUT/${tag}.out" "$RUN_LOG_PATH/gaudi/h1197_text_${tag}.${rev}.log" 2>/dev/null \
            && echo "  SAVED=$RUN_LOG_PATH/gaudi/h1197_text_${tag}.${rev}.log"
    fi
}

# D: device-KV + delta cell, CLAIM_EXTRA off -> must be REF_D
run_text D -kvo "$CELL_D"; dsha=$LAST_SHA
if [ "$dsha" = "$REF_D" ]; then echo "D_GATE=PASS ($dsha)"; else echo "D_GATE=FAIL ($dsha != $REF_D)"; fi
# S: host-KV, no claim env -> must be REF_S
run_text S -nkvo ""; ssha=$LAST_SHA
if [ "$ssha" = "$REF_S" ]; then echo "S_GATE=PASS ($ssha)"; else echo "S_GATE=FAIL ($ssha != $REF_S)"; fi
# SOFTPLUS-only: WILL change; report the new sha, do not gate
run_text SP -kvo "$CELL_D $SP_ONLY"; spsha=$LAST_SHA
echo "SOFTPLUS_ONLY_SHA=$spsha  (old=$OLD_SP)"

echo "----- fault scan -----"
f=$(grep -ahE 'PAGE_FAULT|ioctl failed| res = -|ggml_abort|GGML_ASSERT|memory fault|not completed|Device or resource busy|Segmentation' \
        "$OUT"/*.log "$OUT"/*.err 2>/dev/null | head -10)
if [ -n "$f" ]; then echo "$f" | sed 's/^/  /'; else echo "  (none)"; fi

echo "H1197_COMPLETE"
exit 0
