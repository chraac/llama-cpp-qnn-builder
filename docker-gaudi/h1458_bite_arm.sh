#!/bin/bash
# h1458 registry-bite card arms, run inside the device container from
# /mnt/build_gaudi.  Knob is set HERE: GGML_GAUDI_MOE_SLOT_QUANT=1.
# usage: h1458_bite_arm.sh tbo | decode64 | decode1
set -u
MODE="${1:-}"
TREE="${H1458_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=h1458bite_unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1458_slot_bite"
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
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_MOE_SLOT_QUANT=1"
)
echo "=== h1458 bite $MODE @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "binary_md5: $(md5sum ./llama-bench ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "slot_kernel_md5: $(md5sum kernels/moe_q4_0_slot_gemv_kc_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
MODEL_Q4="$TREE/models/Qwen4-35B-A3B-q4.gguf"
[ -f "$MODEL_Q4" ] || MODEL_Q4="$TREE/../models/Qwen4-35B-A3B-q4.gguf"
case "$MODE" in
    tbo)
        echo "cmd: ./test-backend-ops test -b GAUDI0 -o MUL_MAT_ID"
        echo "--- BEGIN tbo ---"
        env "${BASE[@]}" ./test-backend-ops test -b GAUDI0 -o MUL_MAT_ID </dev/null
        rc=$?
        echo "--- END tbo rc=$rc ---"
        exit $rc
        ;;
    decode64|decode1)
        if [ "$MODE" = decode64 ]; then N=64; else N=1; fi
        echo "cmd: ./llama-bench -m $MODEL_Q4 -p 0 -n $N -r 3 -ngl 99 -nkvo 0 -lm dio -v"
        echo "--- BEGIN $MODE ---"
        env "${BASE[@]}" "GGML_GAUDI_LAUNCH_TIMING=1" ./llama-bench -m "$MODEL_Q4" \
            -p 0 -n "$N" -r 3 -ngl 99 -nkvo 0 -lm dio -v </dev/null
        rc=$?
        echo "--- END $MODE rc=$rc ---"
        exit $rc
        ;;
    *)
        echo "usage: $0 tbo | decode64 | decode1" >&2
        exit 2
        ;;
esac
