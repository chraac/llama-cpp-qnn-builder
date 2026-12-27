#!/bin/bash
# h1458 Q8_0 slot kernel pre-registered gate arms (run inside the device
# container from /mnt/build_gaudi).  The knob GGML_GAUDI_MOE_SLOT_QUANT_Q8 is
# set HERE, inside the container script.  Every other GGML_GAUDI_* knob
# inherited from the container is cleared first.
#
# usage:
#   h1458_q8_arm.sh stageA <on|off> <1>   mechanism run: -p 512 -n 128 -r 1 -v
#                                         + GGML_GAUDI_LAUNCH_TIMING=1
#                                         + GGML_GAUDI_Q8_TRACE=1
#   h1458_q8_arm.sh bench  <on|off> <r>   rate run: -p 512 -n 128 -r 3 -v
#   h1458_q8_arm.sh text   <on|off>       greedy 64-token llama-cli text (info)
#   h1458_q8_arm.sh ppl    <on|off>       llama-perplexity (needs the binary
#                                         and h1363_ppl_corpus.txt in TREE)
#
# Q8 flagless flip gate (knob now default ON):
#   h1458_q8_arm.sh flip     <new|old> <r>  same as bench; new = knob not
#                                           exported at all, old = exported "0"
#   h1458_q8_arm.sh fliptext <new|old>      greedy text pair (same prompt/settings)
#   h1458_q8_arm.sh flipppl  <new|old>      perplexity pair (same corpus/chunks)
#   h1458_q8_arm.sh guardq4|guard27|guardf8|guardb1 <new|old> <r>
#                                           F7 guards: Q4-flip-gate commands and
#                                           regime (SET_ROWS_STRIDED=1,
#                                           LAUNCH_TIMING=1), knob new/old.
set -u
MODE="${1:-}"
ARM="${2:-}"
ROUND="${3:-}"
TREE="${H1458_Q8_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1458q8_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1458_q8_gate"
mkdir -p "$OUT" || exit 1

PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"
MODEL="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
[ -f "$MODEL" ] || MODEL="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"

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
    "GGML_GAUDI_WEIGHT_ON_DEVICE=1"
)
TRACE_EXTRA=(
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_Q8_TRACE=1"
)
KNOB_ENV=()
case "$MODE" in
    flip|fliptext|flipppl|guardq4|guard27|guardf8|guardb1)
        # flagless flip: new = knob not exported at all; old = exported as "0"
        case "$ARM" in
            new) ;;
            old) KNOB_ENV+=("GGML_GAUDI_MOE_SLOT_QUANT_Q8=0") ;;
            *) echo "bad arm '$ARM' for $MODE" >&2; exit 2 ;;
        esac
        ;;
    *)
        case "$ARM" in
            on)  KNOB_ENV+=("GGML_GAUDI_MOE_SLOT_QUANT_Q8=1") ;;
            off) ;;
            *) echo "bad arm '$ARM'" >&2; exit 2 ;;
        esac
        ;;
esac

hdr() { # <label> <cmdstr> <extra env...>
    local label=$1 cmdstr=$2; shift 2
    echo "=== h1458 q8 $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "slot_kernel_md5: $(md5sum kernels/moe_q8_0_slot_gemv_kc_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "model: $MODEL"
    echo "cmd: $cmdstr"
    local e
    for e in "$@"; do echo "  env $e"; done
    echo "--- BEGIN $label ---"
}

run_bench() { # <label> <cmdstr> <args...>
    local label=$1 cmdstr=$2; shift 2
    local -a envv=("${BASE[@]}")
    case "$MODE" in
        guardq4|guard27|guardf8|guardb1)
            # the Q4 flip gate's guard regime (h1458_flip_arm.sh BASE + GUARD_EXTRA)
            envv+=("GGML_GAUDI_SET_ROWS_STRIDED=1" "GGML_GAUDI_LAUNCH_TIMING=1")
            ;;
    esac
    local -a allenv=("${envv[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    [ "$MODE" = stageA ] && allenv+=("${TRACE_EXTRA[@]}")
    [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
    hdr "$label" "$cmdstr" "${allenv[@]}"
    env "${allenv[@]}" ./llama-bench -m "$MODEL" "$@" </dev/null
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
def strip(t):
    return re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', t)
e = strip(err); o = strip(out)
ids = re.findall(r'next token: +([0-9]+)', e)
ids_s = ' '.join(ids)
ids_sha = hashlib.sha256((ids_s + '\n').encode()).hexdigest()[:16] if ids else '-'
i = o.find('\n> '); j = o.find('\n\n[ Prompt:')
if i >= 0 and j > i:
    resp = o[i + 3:j]
    resp_bytes = len(resp); resp_sha = hashlib.sha256(resp.encode()).hexdigest()[:16]
else:
    resp_bytes = 0; resp_sha = '-'
print("next_token_ids: n=%d sha=%s ids=%s" % (len(ids), ids_sha, ids_s))
print("stdout_response: bytes=%d sha=%s" % (resp_bytes, resp_sha))
PY
}

case "$MODE" in
    stageA)
        run_bench "stageA_${ARM}" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 1 -ngl 99 -nkvo 0 -lm mmap -v  (arm=$ARM; trace=LAUNCH_TIMING+Q8_TRACE)" \
            -p 512 -n 128 -r 1 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    bench)
        run_bench "bench_${ARM}r${ROUND}" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    flip)
        run_bench "flip_${ARM}r${ROUND}" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    text)
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        OUTF="$OUT/text_${ARM}.stdout.txt"
        ERRF="$OUT/text_${ARM}.stderr.txt"
        hdr "text_${ARM}" \
            "./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm mmap -st -v  (arm=$ARM)" \
            "${allenv[@]}"
        rm -f "$OUTF" "$ERRF"
        env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm mmap -st -v </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=text_${ARM} arm=$ARM rc=$rc"
        text_summary "$ERRF" "$OUTF"
        echo "TEXT_FILES arm=$ARM stdout=$OUTF stderr=$ERRF"
        echo "--- END text_${ARM} rc=$rc ---"
        exit $rc
        ;;
    fliptext)
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        OUTF="$OUT/fliptext_${ARM}.stdout.txt"
        ERRF="$OUT/fliptext_${ARM}.stderr.txt"
        hdr "fliptext_${ARM}" \
            "./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm mmap -st -v  (arm=$ARM)" \
            "${allenv[@]}"
        rm -f "$OUTF" "$ERRF"
        env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm mmap -st -v </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=fliptext_${ARM} arm=$ARM rc=$rc"
        text_summary "$ERRF" "$OUTF"
        echo "TEXT_FILES arm=$ARM stdout=$OUTF stderr=$ERRF"
        echo "--- END fliptext_${ARM} rc=$rc ---"
        exit $rc
        ;;
    ppl)
        [ -x ./llama-perplexity ] || { echo "llama-perplexity missing in $TREE (not a build target of this tree)" >&2; exit 3; }
        CORPUS="$TREE/h1363_ppl_corpus.txt"
        [ -f "$CORPUS" ] || { echo "corpus missing: $CORPUS" >&2; exit 1; }
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        hdr "ppl_${ARM}" \
            "./llama-perplexity -m $MODEL -f $CORPUS -c 64 -b 64 --chunks 16 -ngl 99 -nkvo -lm mmap -v  (arm=$ARM)" \
            "${allenv[@]}"
        env "${allenv[@]}" ./llama-perplexity -m "$MODEL" -f "$CORPUS" -c 64 -b 64 \
            --chunks 16 -ngl 99 -nkvo -lm mmap -v </dev/null
        rc=$?
        echo "--- END ppl_${ARM} rc=$rc ---"
        exit $rc
        ;;
    flipppl)
        [ -x ./llama-perplexity ] || { echo "llama-perplexity missing in $TREE" >&2; exit 3; }
        CORPUS="$TREE/h1363_ppl_corpus.txt"
        [ -f "$CORPUS" ] || { echo "corpus missing: $CORPUS" >&2; exit 1; }
        allenv=("${BASE[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        hdr "flipppl_${ARM}" \
            "./llama-perplexity -m $MODEL -f $CORPUS -c 64 -b 64 --chunks 16 -ngl 99 -nkvo -lm mmap -v  (arm=$ARM)" \
            "${allenv[@]}"
        env "${allenv[@]}" ./llama-perplexity -m "$MODEL" -f "$CORPUS" -c 64 -b 64 \
            --chunks 16 -ngl 99 -nkvo -lm mmap -v </dev/null
        rc=$?
        echo "--- END flipppl_${ARM} rc=$rc ---"
        exit $rc
        ;;
    guardq4)
        MODEL="$TREE/models/Qwen4-35B-A3B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen4-35B-A3B-q4.gguf"
        run_bench "guardq4_${ARM}r${ROUND}" \
            "./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
        ;;
    guard27)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        run_bench "guard27_${ARM}r${ROUND}" \
            "./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
        ;;
    guardf8)
        MODEL="/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf"
        run_bench "guardf8_${ARM}r${ROUND}" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v  (arm=$ARM round=$ROUND)" \
            -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    guardb1)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
        run_bench "guardb1_${ARM}r${ROUND}" \
            "./llama-bench -m $MODEL -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm dio -v  (arm=$ARM round=$ROUND)" \
            -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm dio -v
        ;;
    *)
        echo "usage: $0 stageA|bench <on|off> <round> | text|ppl <on|off> | flip <new|old> <round> | fliptext|flipppl <new|old> | guardq4|guard27|guardf8|guardb1 <new|old> <round>" >&2
        exit 2
        ;;
esac
