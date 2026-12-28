#!/bin/bash
# h1472 attention-at-prefill A/B arms (run inside the device container from
# /mnt/build_gaudi; tree build_gaudi_h1471, rev in h1471_rev.txt).
# Base env as h1471_pp plus GGML_GAUDI_BATCH=1 in EVERY arm; every inherited
# GGML_GAUDI_*/GAUDI_* knob is cleared first. One optional extra per arm:
# GGML_GAUDI_ATTN_PREFILL=1. mixed adds GGML_GAUDI_WEIGHT_ON_DEVICE=1.
#
# usage:
#   h1472_attn_arm.sh bench27    <base|attn> <tag>
#   h1472_attn_arm.sh text27     <base|attn> <tag>
#   h1472_attn_arm.sh bench1b    <base|attn> <tag>
#   h1472_attn_arm.sh benchmixed <base|attn> <tag>
set -u
MODE="${1:-}"
ARM="${2:-}"
TAG="${3:-1}"
case "$MODE" in bench27|text27|bench1b|benchmixed) ;;
    *) echo "usage: $0 bench27|text27|bench1b|benchmixed <base|attn> <tag>" >&2; exit 2 ;;
esac
case "$ARM" in base|attn) ;;
    *) echo "usage: $0 bench27|text27|bench1b|benchmixed <base|attn> <tag>" >&2; exit 2 ;;
esac
TREE="${H1472_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1471_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1472_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1472_attn"
mkdir -p "$OUT" || exit 1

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
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_BATCH=1"
)
EXTRA_ENV=()
if [ "$ARM" = attn ]; then
    EXTRA_ENV+=("GGML_GAUDI_ATTN_PREFILL=1")
fi

PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"
CUR_MODEL=""

hdr() { # <label> <cmdstr> <env...>
    local label=$1 cmdstr=$2
    shift 2
    echo "=== h1472 attn $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "model: $CUR_MODEL"
    echo "cmd: $cmdstr"
    local e
    for e in "$@"; do echo "  env $e"; done
    echo "--- BEGIN $label ---"
}

run_bench() { # <label> <model> <cmdstr> <args...>
    local label=$1 model=$2 cmdstr=$3
    shift 3
    [ -f "$model" ] || { echo "model missing: $model" >&2; exit 1; }
    CUR_MODEL="$model"
    local -a allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})
    hdr "$label" "$cmdstr" "${allenv[@]}"
    env "${allenv[@]}" ./llama-bench -m "$model" "$@" </dev/null
    local rc=$?
    echo "--- END $label rc=$rc ---"
    exit $rc
}

case "$MODE" in
    bench27)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        run_bench "bench27_${ARM}_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio  (arm=$ARM tag=$TAG)" \
            -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio
        ;;
    text27)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
        CUR_MODEL="$MODEL"
        label="text27_${ARM}_${TAG}"
        OUTF="$OUT/text27_${ARM}.stdout.txt"
        ERRF="$OUT/text27_${ARM}.stderr.txt"
        TEXTF="$OUT/text27_${ARM}.txt"
        cmdstr="./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st  (arm=$ARM tag=$TAG)"
        local_allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})
        hdr "$label" "$cmdstr" "${local_allenv[@]}"
        rm -f "$OUTF" "$ERRF" "$TEXTF"
        env "${local_allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
            -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
        rc=$?
        cat "$ERRF"
        echo "CLI_RUN tag=$label rc=$rc"
        python3 -I - "$OUTF" "$TEXTF" <<'PY'
import sys
try:
    o = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    o = ""
i = o.find("\n> ")
j = o.find("\n\n[ Prompt:")
resp = o[i + 3:j] if (i >= 0 and j > i) else o
open(sys.argv[2], "w", encoding="utf-8").write(resp)
PY
        if [ -f "$TEXTF" ]; then
            tbytes=$(wc -c < "$TEXTF" | tr -d ' ')
            tsha=$(sha256sum "$TEXTF" | awk '{print $1}')
        else
            tbytes=0
            tsha=missing
        fi
        if [ "$tbytes" -eq 0 ]; then
            tempty=yes
        else
            tempty=no
        fi
        echo "TEXT_FILE arm=$ARM path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
        echo "TEXT_FILES arm=$ARM stdout=$OUTF stderr=$ERRF"
        echo "--- END $label rc=$rc ---"
        exit $rc
        ;;
    bench1b)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        run_bench "bench1b_${ARM}_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 0 -r 5 -ngl 99 -lm dio  (arm=$ARM tag=$TAG)" \
            -p 512 -n 0 -r 5 -ngl 99 -lm dio
        ;;
    benchmixed)
        MODEL="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        [ -f "$MODEL" ] || MODEL="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        EXTRA_ENV+=("GGML_GAUDI_WEIGHT_ON_DEVICE=1")
        run_bench "benchmixed_${ARM}_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm mmap  (arm=$ARM tag=$TAG)" \
            -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm mmap
        ;;
esac
