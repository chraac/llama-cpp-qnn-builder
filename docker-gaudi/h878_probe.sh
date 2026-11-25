#!/bin/bash
# h878 — the prepared pass: which word of the record differs, what it is worth,
# and what oracle can verify it.
#   census  : 27B tg32, PASS_CACHE=1 PC_DIFF=1 LAUNCH_TIMING=1 LPRE_SPLIT=1
#   off     : the same arm with the cache OFF (the chunk/op/flush baseline).
#   battery : MUL_MAT with the cache ON (the 532/532 correctness gate).
#   long / longoff : tg256 on / off (a longer run must keep hitting).
#   aba     : tg128 on / off / on in one container (the ordering control).
#   cli     : the llama-cli -c 512 carrier the L10 record used.
#   pp32    : prefill, off / on (the bar is "unchanged", not "faster").
#   nkvo0   : the other shipped KV regime, off / on.
#   oracle  : what llama-cli can dump, and whether temp-0 is deterministic
#             run-to-run in each KV regime.
# Two 27B loads is the per-invocation budget on the 14 GB host; each arm keeps
# to that or runs its loads sequentially.
set -u
[ -d /mnt/build_gaudi ] || { echo "h878: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h878.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT incomplete" >&2; exit 1; }
done
echo "  rev $REV  arm ${1:-census}" | tee -a "$LOG"

gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then echo "  !! MOCK ($1)" >&2; return 1; fi
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1)" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}

bench_arm() { # $1 tag, $2 on|off, ${3:-32} decode tokens
    local tag="$1"
    local mode="$2"
    local ntok="${3:-32}"
    local out="$OUT/h878_${tag}.$REV.log"
    local err="$OUT/h878_${tag}.$REV.err"
    if [ "$mode" = on ]; then
        GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_PC_DIFF=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        GGML_GAUDI_LPRE_SPLIT=1 ./llama-bench -m "$M27" -p 0 -n "$ntok" -ngl 99 -nkvo 1 -r 1 \
            > "$out" 2> "$err"
    else
        GGML_GAUDI_PASS_CACHE= GGML_GAUDI_PC_DIFF= GGML_GAUDI_LAUNCH_TIMING=1 \
        GGML_GAUDI_LPRE_SPLIT=1 ./llama-bench -m "$M27" -p 0 -n "$ntok" -ngl 99 -nkvo 1 -r 1 \
            > "$out" 2> "$err"
    fi
    local rc=$?
    echo "  [$tag] rc=$rc" | tee -a "$LOG"
    gate "$err" || return 1
    grep -aE 'L10 census|L10 pass cache FINAL|gaudi-pc-diff|gaudi-pass-cache|gaudi-timing.*(chunks:|deps:)' "$err" \
        | tail -12 | sed 's/^/   /' | tee -a "$LOG"
    grep -aE 't/s' "$out" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
}

case "${1:-census}" in
    census)
        echo "== 27B tg32, PASS_CACHE=1 PC_DIFF=1 ==" | tee -a "$LOG"
        bench_arm on on || exit 1
        ;;
    long)
        echo "== 27B tg256, PASS_CACHE=1 PC_DIFF=1 (does a longer run keep hitting?) ==" | tee -a "$LOG"
        bench_arm on256 on 256 || exit 1
        ;;
    longoff)
        echo "== 27B tg256, PASS_CACHE off (the anchor) ==" | tee -a "$LOG"
        bench_arm off256 off 256 || exit 1
        ;;
    off)
        echo "== 27B tg32, PASS_CACHE off ==" | tee -a "$LOG"
        bench_arm off off || exit 1
        ;;
    battery)
        echo "== battery, PASS_CACHE=1 ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 ./test-backend-ops -b GAUDI0 -o MUL_MAT \
            > "$OUT/h878_tbops.$REV.log" 2>&1
        gate "$OUT/h878_tbops.$REV.log" || exit 1
        grep -E 'tests passed|tests failed' "$OUT/h878_tbops.$REV.log" | tail -2 \
            | sed 's/^/   /' | tee -a "$LOG"
        ;;
    cli)
        echo "== 27B llama-cli -c 512, PASS_CACHE=1 ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_PC_DIFF=1 GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 32 --ignore-eos \
                -ngl 99 -nkvo --temp 0 > "$OUT/h878_cli.$REV.log" 2> "$OUT/h878_cli.$REV.err"
        echo "  [cli] rc=$?" | tee -a "$LOG"
        gate "$OUT/h878_cli.$REV.err" || exit 1
        grep -aE 'L10 pass cache FINAL|gaudi-pc-diff' "$OUT/h878_cli.$REV.err" | tail -5 \
            | sed 's/^/   /' | tee -a "$LOG"
        ;;
    pp32)
        echo "== 27B pp32, PASS_CACHE off / on ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE= GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 1 \
                > "$OUT/h878_pp32off.$REV.log" 2> "$OUT/h878_pp32off.$REV.err"
        gate "$OUT/h878_pp32off.$REV.err" || exit 1
        grep -a "pp32" "$OUT/h878_pp32off.$REV.log" | sed 's/^/   off /' | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 1 -r 1 \
                > "$OUT/h878_pp32on.$REV.log" 2> "$OUT/h878_pp32on.$REV.err"
        gate "$OUT/h878_pp32on.$REV.err" || exit 1
        grep -a "pp32" "$OUT/h878_pp32on.$REV.log" | sed 's/^/   on  /' | tee -a "$LOG"
        grep -aE "L10 pass cache FINAL|L10 census" "$OUT/h878_pp32on.$REV.err" | tail -2 \
            | sed 's/^/   /' | tee -a "$LOG"
        ;;
    nkvo0)
        echo "== 27B tg64 -nkvo 0, PASS_CACHE off / on ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE= ./llama-bench -m "$M27" -p 0 -n 64 -ngl 99 -nkvo 0 -r 1 \
            > "$OUT/h878_nkvo0off.$REV.log" 2> "$OUT/h878_nkvo0off.$REV.err"
        gate "$OUT/h878_nkvo0off.$REV.err" || exit 1
        grep -a "tg64" "$OUT/h878_nkvo0off.$REV.log" | sed 's/^/   off /' | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
            ./llama-bench -m "$M27" -p 0 -n 64 -ngl 99 -nkvo 0 -r 1 \
            > "$OUT/h878_nkvo0on.$REV.log" 2> "$OUT/h878_nkvo0on.$REV.err"
        gate "$OUT/h878_nkvo0on.$REV.err" || exit 1
        grep -a "tg64" "$OUT/h878_nkvo0on.$REV.log" | sed 's/^/   on  /' | tee -a "$LOG"
        grep -aE "L10 pass cache FINAL" "$OUT/h878_nkvo0on.$REV.err" | tail -1 \
            | sed 's/^/   /' | tee -a "$LOG"
        ;;
    aba)
        echo "== 27B tg128, PASS_CACHE on / off / on (A/B/A) ==" | tee -a "$LOG"
        i=1
        for mode in on off on; do
            if [ "$mode" = on ]; then pc=1; else pc=; fi
            GGML_GAUDI_PASS_CACHE="$pc" GGML_GAUDI_LAUNCH_TIMING=1 \
                ./llama-bench -m "$M27" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 \
                > "$OUT/h878_aba${i}_${mode}.$REV.log" 2> "$OUT/h878_aba${i}_${mode}.$REV.err"
            gate "$OUT/h878_aba${i}_${mode}.$REV.err" || exit 1
            grep -a "tg128" "$OUT/h878_aba${i}_${mode}.$REV.log" \
                | sed "s/^/   $i $mode /" | tee -a "$LOG"
            grep -aE "L10 pass cache FINAL" "$OUT/h878_aba${i}_${mode}.$REV.err" | tail -1 \
                | sed 's/^/   /' | tee -a "$LOG"
            i=$((i + 1))
        done
        ;;
    oracle)
        # What numeric oracle exists on the model path? (a) what llama-cli can
        # dump, (b) whether temp-0 is deterministic run-to-run in each KV
        # regime. Without (b) there is no model-level rung at all.
        echo "== what can the binaries dump ==" | tee -a "$LOG"
        ./llama-cli --help 2>&1 | grep -iE "logit|dump|prob" | head -12 \
            | sed 's/^/   /' | tee -a "$LOG"
        ./llama-bench --help 2>&1 | grep -iE "logit|dump|json" | head -6 \
            | sed 's/^/   /' | tee -a "$LOG"
        texts() { # $1 tag, $2 nkvo (0|1 — llama-cli's -nkvo is BOOLEAN), $3 pass-cache
            local tag="$1"
            local nkvo="$2"
            local pc="$3"
            local kv=""
            [ "$nkvo" = 1 ] && kv="-nkvo"
            GGML_GAUDI_PASS_CACHE="$pc" ./llama-cli -m "$M27" -c 512 \
                -p "The capital of France is" -n 24 --ignore-eos \
                -ngl 99 $kv --temp 0 -st \
                > "$OUT/h878_or_${tag}.$REV.log" 2> "$OUT/h878_or_${tag}.$REV.err" < /dev/null
            gate "$OUT/h878_or_${tag}.$REV.err" || return 1
            tr -d '\r' < "$OUT/h878_or_${tag}.$REV.log" \
                | sed -E 's/\x1b\[[0-9;]*m//g' \
                | sed -n '/^> The capital of France is/,$p' \
                | grep -v '^\[ Prompt' | sha256sum | cut -c1-16
        }
        for reg in 0 1; do
            a=$(texts "k${reg}a" "$reg" "") || exit 1
            b=$(texts "k${reg}b" "$reg" "") || exit 1
            c=$(texts "k${reg}on" "$reg" 1) || exit 1
            echo "   nkvo=$reg off/off: $a vs $b" | tee -a "$LOG"
            if [ "$a" = "$b" ]; then
                echo "   nkvo=$reg DETERMINISTIC" | tee -a "$LOG"
            else
                echo "   nkvo=$reg NONDETERMINISTIC" | tee -a "$LOG"
            fi
            echo "   nkvo=$reg off/on: $a vs $c" | tee -a "$LOG"
            if [ "$a" = "$c" ]; then
                echo "   nkvo=$reg CACHE-ON MATCHES OFF" | tee -a "$LOG"
            else
                echo "   nkvo=$reg *** CACHE-ON DIFFERS ***" | tee -a "$LOG"
            fi
            grep -aE "L10 pass cache FINAL" "$OUT/h878_or_k${reg}on.$REV.err" | tail -1 \
                | sed 's/^/   /' | tee -a "$LOG"
        done
        ;;
    tbops)
        # The FULL op suite, numeric per test, cache OFF then ON. This is the
        # broadest numeric gate the project has; MUL_MAT alone was 532 cases.
        echo "== test-backend-ops test (all ops), cache OFF then ON ==" | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE= ./test-backend-ops test -b GAUDI0 \
            > "$OUT/h878_tbops_all_off.$REV.log" 2>&1
        gate "$OUT/h878_tbops_all_off.$REV.log" || exit 1
        grep -aE "tests passed|tests failed" "$OUT/h878_tbops_all_off.$REV.log" | tail -3 \
            | sed 's/^/   off /' | tee -a "$LOG"
        GGML_GAUDI_PASS_CACHE=1 ./test-backend-ops test -b GAUDI0 \
            > "$OUT/h878_tbops_all_on.$REV.log" 2>&1
        gate "$OUT/h878_tbops_all_on.$REV.log" || exit 1
        grep -aE "tests passed|tests failed" "$OUT/h878_tbops_all_on.$REV.log" | tail -3 \
            | sed 's/^/   on  /' | tee -a "$LOG"
        grep -aE "L10 pass cache FINAL" "$OUT/h878_tbops_all_on.$REV.log" | tail -1 \
            | sed 's/^/   /' | tee -a "$LOG"
        ;;
    *)
        echo "unknown arm '$1' (census|off|long|longoff|battery|cli|pp32|nkvo0|aba|oracle|tbops)" >&2
        exit 2 ;;
esac
echo "[h878_probe] done"
