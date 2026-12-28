#!/bin/bash
# h1470 clean model-test arms (run inside the device container from
# /mnt/build_gaudi).  Same base env as the h1469 census arms EXCEPT that
# GGML_GAUDI_LAUNCH_TIMING is NOT set; every inherited GGML_GAUDI_*/GAUDI_*
# knob is cleared first, so the shipped defaults apply.  guardmixed adds
# GGML_GAUDI_WEIGHT_ON_DEVICE=1 exactly as the h1468 script does.
#
# usage:
#   h1470_model_arm.sh rate <tag>
#   h1470_model_arm.sh guard1bq4 <tag>
#   h1470_model_arm.sh guardmixed <tag>
set -u
MODE="${1:-}"
TAG="${2:-1}"
TREE="${H1470_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1470_unknown"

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
)
EXTRA_ENV=()

CUR_MODEL=""
hdr() { # <label> <cmdstr> <env...>
    local label=$1 cmdstr=$2
    shift 2
    echo "=== h1470 model $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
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
    rate)
        MODEL="$TREE/models/Qwen3.8-27B-q4.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/Qwen3.8-27B-q4.gguf"
        run_bench "rate_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v  (tag=$TAG)" \
            -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
        ;;
    guard1bq4)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$MODEL" ] || MODEL="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        run_bench "guard1bq4_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 256 -r 3 -ngl 99 -lm dio -v  (tag=$TAG)" \
            -p 512 -n 256 -r 3 -ngl 99 -lm dio -v
        ;;
    guardmixed)
        MODEL="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        [ -f "$MODEL" ] || MODEL="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        EXTRA_ENV=("GGML_GAUDI_WEIGHT_ON_DEVICE=1")
        run_bench "guardmixed_${TAG}" "$MODEL" \
            "./llama-bench -m $MODEL -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v  (tag=$TAG)" \
            -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
        ;;
    *)
        echo "usage: $0 rate <tag> | guard1bq4 <tag> | guardmixed <tag>" >&2
        exit 2
        ;;
esac
