#!/bin/bash
# h1466 flagless A/B arms (run inside the device container from /mnt/build_gaudi).
# Knob GGML_GAUDI_ARC_DEBUG (strict opt-in, default OFF) is set HERE:
#   off = not exported at all (the new default); on = exported as "1".
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first.
#
# usage:
#   h1466_ab_arm.sh smoke      <off|on>
#   h1466_ab_arm.sh rate       <off|on> <round>
#   h1466_ab_arm.sh text       <off|on>
#   h1466_ab_arm.sh guard1bq4  <off|on>
#   h1466_ab_arm.sh guardmixed <off|on>
set -u
MODE="${1:-}"
ARM="${2:-}"
ROUND="${3:-}"
TREE="${H1466_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1466_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1466_ab"
mkdir -p "$OUT" || exit 1

PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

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
KNOB_ENV=()
case "$ARM" in
    off) ;;
    on)  KNOB_ENV+=("GGML_GAUDI_ARC_DEBUG=1") ;;
    *) echo "bad arm '$ARM'" >&2; exit 2 ;;
esac

CUR_MODEL=""
hdr() { # <label> <cmdstr> <extra env...>
    local label=$1 cmdstr=$2; shift 2
    echo "=== h1466 ab $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "model: $CUR_MODEL"
    echo "cmd: $cmdstr"
    local e
    for e in "$@"; do echo "  env $e"; done
    echo "--- BEGIN $label ---"
}

run_bench() { # <label> <model> <cmdstr> <extra-boolean> <args...>
    local label=$1 model=$2 cmdstr=$3 extra=${4:-0}; shift 4
    [ -f "$model" ] || { echo "model missing: $model" >&2; exit 1; }
    CUR_MODEL="$model"
    local -a allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    if [ "$extra" = 1 ]; then
        allenv+=("GGML_GAUDI_WEIGHT_ON_DEVICE=1")
    fi
    hdr "$label" "$cmdstr" "${allenv[@]}"
    env "${allenv[@]}" ./llama-bench -m "$model" "$@" </dev/null
    local rc=$?
    echo "--- END $label rc=$rc ---"
    exit $rc
}

text_summary() { # <stderr-file> <stdout-file>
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
print("next_token_ids: n=%d sha=%s ids=%s" % (len(ids), ids_sha, ids_s))
print("stdout_response: bytes=%d sha=%s" % (resp_bytes, resp_sha))
print("stripped_stderr: bytes=%d sha=%s" % (len(strip_gaudi(e)), sha16(strip_gaudi(e))))
print("log_sizes: stdout_raw=%d stderr_raw=%d stdout_nonempty=%s stderr_nonempty=%s" % (
    len(out), len(err), len(o.strip()) > 0, len(e.strip()) > 0))
PY
}

case "$MODE" in
    smoke|rate)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        ARGS=(-p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v)
        ARGSTR="-p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v"
        if [ "$MODE" = smoke ]; then
            run_bench "smoke_${ARM}" "$MODEL" \
                "./llama-bench -m $MODEL $ARGSTR  (arm=$ARM)" 0 "${ARGS[@]}"
        else
            run_bench "rate_${ARM}r${ROUND}" "$MODEL" \
                "./llama-bench -m $MODEL $ARGSTR  (arm=$ARM round=$ROUND)" 0 "${ARGS[@]}"
        fi
        ;;
    text)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
        CUR_MODEL="$MODEL"
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        OUTF="$OUT/text_${ARM}.stdout.txt"
        ERRF="$OUT/text_${ARM}.stderr.txt"
        hdr "text_${ARM}" \
            "./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st  (arm=$ARM)" \
            "${allenv[@]}"
        rm -f "$OUTF" "$ERRF"
        env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=text_${ARM} arm=$ARM rc=$rc"
        text_summary "$ERRF" "$OUTF"
        echo "TEXT_FILES arm=$ARM stdout=$OUTF stderr=$ERRF"
        echo "--- END text_${ARM} rc=$rc ---"
        exit $rc
        ;;
    guard1bq4)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        run_bench "guard1bq4_${ARM}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -lm dio -v  (arm=$ARM)" 0 \
            -p 512 -n 256 -r 3 -ngl 99 -lm dio -v
        ;;
    guardmixed)
        MODEL="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        [ -f "$MODEL" ] || MODEL="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        run_bench "guardmixed_${ARM}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v  (arm=$ARM)" 1 \
            -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    *)
        echo "usage: $0 smoke|rate <off|on> [round] | text|guard1bq4|guardmixed <off|on>" >&2
        exit 2
        ;;
esac
