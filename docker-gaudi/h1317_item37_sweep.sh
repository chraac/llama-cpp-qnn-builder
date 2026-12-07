#!/bin/bash
# h1317 Item 37: per-op census of test-backend-ops under the scal pass.
# The wrapper (run_device.sh --env ...) supplies the scal-pass environment
# (SCAL_OPERANDS/SCAL_PASS/SCAL_COPY/SCAL_PASS_ROUTE); this script only sets the
# kernel ELF dir and loops over the ops. It prints nothing to stdout and retries
# nothing; every datum lands in a file under /mnt/run_logs/gaudi/ (fetchable to
# run_logs/gaudi/device/).
#
# The ops can be given as arguments. With none, the ordered Phase-1 executed-op
# list is used: passing all 24 names on argv makes run_device.sh's summary-log
# basename 354 bytes (it sanitises the whole '--' command into the filename),
# which exceeds NAME_MAX 255 on the card host, so its ': > $_log' would fail and
# the sweep would never start. The command is therefore kept short and the list
# lives here.
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels

OPS=(
    ADD MUL_MAT SWIGLU GET_ROWS ROPE_SET_ROWS MUL RMS_NORM RMS_NORM_SCALE
    RMS_NORM_MUL_ADD RMS_NORM_MUL_ROPE ADD_RMS_NORM ADD_RMS_NORM_MUL ADD_ADD
    MUL_MAT_HADAMARD MUL_MAT_PREC_SRC1_BF16 MUL_MAT_PREC_SRC1_F32
    MUL_MAT_PREC_SRC1_BF16_SRC0 MUL_MAT_W4A8 MUL_MAT_W4A4 MUL_MAT_ADD ROPE
    FILL FLASH_ATTN_EXT MUL_MAT_FUSION
)
if [ "$#" -gt 0 ]; then
    OPS=("$@")
fi

DATADIR=/mnt/run_logs/gaudi
STATUS=$DATADIR/h1317_item37_scal_status.txt
mkdir -p "$DATADIR"
: > "$STATUS"

start=$SECONDS
for op in "${OPS[@]}"; do
    t0=$SECONDS
    timeout 420 ./test-backend-ops test -b GAUDI0 -o "$op" \
        > "$DATADIR/h1317_item37_scal_$op.log" 2>&1
    rc=$?
    dt=$(( SECONDS - t0 ))
    printf '%s %d %d\n' "$op" "$rc" "$dt" >> "$STATUS"

    # 137/139: the card reset and killed the process -- stop, do not retry.
    if [ "$rc" -eq 137 ] || [ "$rc" -eq 139 ]; then
        break
    fi
    # Hard cap on the whole loop: 75 minutes.
    if [ $(( SECONDS - start )) -gt 4500 ]; then
        break
    fi
done
exit 0
