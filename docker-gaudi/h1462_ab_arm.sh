#!/bin/bash
# h1462 Item 3 product A/B arms (run inside the device container from
# /mnt/build_gaudi).  Knob GGML_GAUDI_Q8_XP is set HERE: on = "1", off = not
# exported at all.  Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first.
#
# usage:
#   h1462_ab_arm.sh mech  <27bq8|1bq8> <on|off>
#   h1462_ab_arm.sh rate  <27bq8|1bq8> <on|off> <round>
#   h1462_ab_arm.sh text  <27bq8|1bq8> <on|off>
#   h1462_ab_arm.sh ppl   <27bq8|1bq8> <on|off>
#   h1462_ab_arm.sh battery <on|off>
#   h1462_ab_arm.sh guard27q4|guard1bq4km|guardf8|guardmixed <on|off> <round>
set -u
RAW_MODE="${1:-}"
MODE="$RAW_MODE"
FLIP=0
case "$RAW_MODE" in
    flipmech)       FLIP=1; MODE=mech ;;
    fliprate)       FLIP=1; MODE=rate ;;
    fliptext)       FLIP=1; MODE=text ;;
    flipppl)        FLIP=1; MODE=ppl ;;
    flipbattery)    FLIP=1; MODE=battery ;;
    flipguard27q4)  FLIP=1; MODE=guard27q4 ;;
    flipguard1bq4km) FLIP=1; MODE=guard1bq4km ;;
    flipguardf8)    FLIP=1; MODE=guardf8 ;;
    flipguardmixed) FLIP=1; MODE=guardmixed ;;
esac
case "$MODE" in
    mech|rate) KEY="${2:-}"; ARM="${3:-}"; ROUND="${4:-}" ;;
    text|ppl)  KEY="${2:-}"; ARM="${3:-}"; ROUND="" ;;
    battery)   KEY="";        ARM="${2:-}"; ROUND="" ;;
    guard27q4|guard1bq4km|guardf8|guardmixed) KEY=""; ARM="${2:-}"; ROUND="${3:-}" ;;
    *)         KEY="${2:-}"; ARM="${3:-}"; ROUND="${4:-}" ;;
esac
TREE="${H1462_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1462_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1462_ab"
mkdir -p "$OUT" || exit 1

PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

# Clear every inherited knob.
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
)
TRACE_EXTRA=(
    "GGML_GAUDI_Q8_TRACE=1"
    "GGML_GAUDI_LAUNCH_TIMING=1"
)
KNOB_ENV=()
if [ "$FLIP" = 1 ]; then
    case "$ARM" in
        new) ;;
        old) KNOB_ENV+=("GGML_GAUDI_Q8_XP=0") ;;
        *) echo "bad arm '$ARM'" >&2; exit 2 ;;
    esac
else
    case "$ARM" in
        on)  KNOB_ENV+=("GGML_GAUDI_Q8_XP=1") ;;
        off) ;;
        *) echo "bad arm '$ARM'" >&2; exit 2 ;;
    esac
fi
PREFIX=""
[ "$FLIP" = 1 ] && PREFIX="flip"

# Resolve the model for KEY; prints the path.
model_for() {
    local k="$1" p=""
    case "$k" in
        27bq8)      p="$TREE/models/Qwen3.8-27B-q8.gguf";;
        1bq8)       p="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf";;
        guard27q4)  p="$TREE/models/Qwen3.8-27B-q4.gguf";;
        guard1bq4km) p="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf";;
        guardf8)    p="$TREE/../models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf";;
        guardmixed) p="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf";;
        *) echo ""; return 1;;
    esac
    if [ ! -f "$p" ]; then
        case "$k" in
            guardf8)    p="/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf";;
            guardmixed) p="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf";;
            *)          p="$TREE/../models/$(basename "$p")";;
        esac
    fi
    echo "$p"
}

CUR_MODEL=""
hdr() { # <label> <cmdstr> <extra env...>
    local label=$1 cmdstr=$2; shift 2
    echo "=== h1462 ab $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "xp_kernel_md5: $(md5sum kernels/gemv_q8_0_lanes_xp_gaudi2.o kernels/quantize_q8_1_pack_xp_gaudi2.o kernels/gemv_q8_0_lanes_c_gaudi2.o kernels/gemv_q8_0_lanes_gu_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "model: $CUR_MODEL"
    echo "cmd: $cmdstr"
    local e
    for e in "$@"; do echo "  env $e"; done
    echo "--- BEGIN $label ---"
}

run_bench() { # <label> <model> <cmdstr> <args...>
    local label=$1 model=$2 cmdstr=$3; shift 3
    [ -f "$model" ] || { echo "model missing: $model" >&2; exit 1; }
    CUR_MODEL="$model"
    local -a allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    # F8 guards add WEIGHT_ON_DEVICE; q8 models and non-F8 guards do not.
    if [ "$MODE" = guardf8 ] || [ "$MODE" = guardmixed ]; then
        allenv+=("GGML_GAUDI_WEIGHT_ON_DEVICE=1")
    fi
    if [ "$MODE" = mech ]; then
        allenv+=("${TRACE_EXTRA[@]}")
    fi
    hdr "$label" "$cmdstr" "${allenv[@]}"
    env "${allenv[@]}" ./llama-bench -m "$model" "$@" </dev/null
    local rc=$?
    echo "--- END $label rc=$rc ---"
    exit $rc
}

text_summary() { # <stderr-file> <stdout-file> <label>
    python3 -I - "$1" "$2" <<'PY'
import re, sys, hashlib
try:
    err = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    err = ""
try:
    out = open(sys.argv[2], encoding="utf-8", errors="replace").read()
except OSError:
    out = ""
def strip_ansi(t):
    return re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', t)
def strip_gaudi(t):
    return "\n".join(l for l in t.split("\n") if "[gaudi-" not in l)
def sha16(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]
e = strip_ansi(err); o = strip_ansi(out)
ids = re.findall(r'next token: +([0-9]+)', e)
ids_s = ' '.join(ids)
ids_sha = hashlib.sha256((ids_s + '\n').encode()).hexdigest()[:16] if ids else '-'
i = o.find('\n> '); j = o.find('\n\n[ Prompt:')
if i >= 0 and j > i:
    resp = o[i + 3:j]
    resp_bytes = len(resp); resp_sha = sha16(resp)
else:
    resp = o; resp_bytes = len(resp); resp_sha = sha16(resp)
os_ = strip_gaudi(o); es_ = strip_gaudi(e)
combined = (o + "\n" + e)
comb_s = strip_gaudi(combined)
print("next_token_ids: n=%d sha=%s ids=%s" % (len(ids), ids_sha, ids_s))
print("stdout_response: bytes=%d sha=%s" % (resp_bytes, resp_sha))
print("stripped_stdout: bytes=%d sha=%s" % (len(os_), sha16(os_)))
print("stripped_stderr: bytes=%d sha=%s" % (len(es_), sha16(es_)))
print("stripped_combined: bytes=%d sha=%s" % (len(comb_s), sha16(comb_s)))
print("log_sizes: stdout_raw=%d stderr_raw=%d stdout_nonempty=%s stderr_nonempty=%s" % (
    len(out), len(err), len(o.strip()) > 0, len(e.strip()) > 0))
PY
}

case "$MODE" in
    mech|rate)
        MODEL="$(model_for "$KEY")" || { echo "bad model key '$KEY'" >&2; exit 2; }
        if [ "$KEY" = 27bq8 ]; then
            ARGS=(-p 512 -n 64 -r 3 -ngl 99 -lm dio -v)
            ARGSTR="-p 512 -n 64 -r 3 -ngl 99 -lm dio -v"
        else
            ARGS=(-p 512 -n 64 -r 5 -ngl 99 -lm dio -v)
            ARGSTR="-p 512 -n 64 -r 5 -ngl 99 -lm dio -v"
        fi
        if [ "$MODE" = mech ]; then
            run_bench "${PREFIX}mech_${KEY}_${ARM}" "$MODEL" \
                "./llama-bench -m $MODEL $ARGSTR  (arm=$ARM; trace=Q8_TRACE+LAUNCH_TIMING)" "${ARGS[@]}"
        else
            run_bench "${PREFIX}rate_${KEY}_${ARM}r${ROUND}" "$MODEL" \
                "./llama-bench -m $MODEL $ARGSTR  (arm=$ARM round=$ROUND)" "${ARGS[@]}"
        fi
        ;;
    text)
        MODEL="$(model_for "$KEY")" || { echo "bad model key '$KEY'" >&2; exit 2; }
        [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
        CUR_MODEL="$MODEL"
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        OUTF="$OUT/${PREFIX}text_${KEY}_${ARM}.stdout.txt"
        ERRF="$OUT/${PREFIX}text_${KEY}_${ARM}.stderr.txt"
        hdr "${PREFIX}text_${KEY}_${ARM}" \
            "./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st  (arm=$ARM)" \
            "${allenv[@]}"
        rm -f "$OUTF" "$ERRF"
        env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=${PREFIX}text_${KEY}_${ARM} arm=$ARM rc=$rc"
        text_summary "$ERRF" "$OUTF" "${PREFIX}text_${KEY}_${ARM}"
        echo "TEXT_FILES key=$KEY arm=$ARM stdout=$OUTF stderr=$ERRF"
        echo "--- END ${PREFIX}text_${KEY}_${ARM} rc=$rc ---"
        exit $rc
        ;;
    ppl)
        MODEL="$(model_for "$KEY")" || { echo "bad model key '$KEY'" >&2; exit 2; }
        [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
        [ -x ./llama-perplexity ] || { echo "llama-perplexity missing in $TREE" >&2; exit 3; }
        CORPUS="$TREE/h1363_ppl_corpus.txt"
        [ -f "$CORPUS" ] || { echo "corpus missing: $CORPUS" >&2; exit 1; }
        CUR_MODEL="$MODEL"
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        hdr "${PREFIX}ppl_${KEY}_${ARM}" \
            "./llama-perplexity -m $MODEL -f $CORPUS -c 64 -b 64 --chunks 16 -ngl 99 -nkvo -lm dio -v  (arm=$ARM)" \
            "${allenv[@]}"
        env "${allenv[@]}" ./llama-perplexity -m "$MODEL" -f "$CORPUS" -c 64 -b 64 \
            --chunks 16 -ngl 99 -nkvo -lm dio -v </dev/null
        rc=$?
        echo "--- END ${PREFIX}ppl_${KEY}_${ARM} rc=$rc ---"
        exit $rc
        ;;
    battery)
        CUR_MODEL="(test-backend-ops MUL_MAT battery)"
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        hdr "${PREFIX}battery_${ARM}" \
            "./test-backend-ops test -b GAUDI0 -o MUL_MAT  (arm=$ARM)" \
            "${allenv[@]}"
        env "${allenv[@]}" ./test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null
        rc=$?
        echo "--- END ${PREFIX}battery_${ARM} rc=$rc ---"
        exit $rc
        ;;
    guard27q4)
        MODEL="$(model_for guard27q4)"
        run_bench "${PREFIX}guard27q4_${ARM}r${ROUND}" "$MODEL" \
            "./llama-bench -m $MODEL -p 1024 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v  (arm=$ARM round=$ROUND)" \
            -p 1024 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
        ;;
    guard1bq4km)
        MODEL="$(model_for guard1bq4km)"
        run_bench "${PREFIX}guard1bq4km_${ARM}r${ROUND}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 64 -r 5 -ngl 99 -lm dio -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 64 -r 5 -ngl 99 -lm dio -v
        ;;
    guardf8)
        MODEL="$(model_for guardf8)"
        run_bench "${PREFIX}guardf8_${ARM}r${ROUND}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    guardmixed)
        MODEL="$(model_for guardmixed)"
        run_bench "${PREFIX}guardmixed_${ARM}r${ROUND}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    *)
        echo "usage: $0 mech|rate <27bq8|1bq8> <on|off> [round] | text|ppl <27bq8|1bq8> <on|off> | battery <on|off> | guard27q4|guard1bq4km|guardf8|guardmixed <on|off> <round>" >&2
        exit 2
        ;;
esac
