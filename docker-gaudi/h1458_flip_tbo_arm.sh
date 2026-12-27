#!/bin/bash
# h1458 flip: one short registry-bite arm.  test-backend-ops MUL_MAT_ID with
# GGML_GAUDI_MOE_SLOT_QUANT=1 set HERE (inside the container script); every
# other knob unset except the base regime and PASS_CACHE=1; no trace knobs.
set -u
TREE="${H1458_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=h1458flip_unknown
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
    "GGML_GAUDI_MOE_SLOT_QUANT=1"
)
echo "=== h1458 flip tbo MUL_MAT_ID @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "binary_md5: $(md5sum ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "slot_kernel_md5: $(md5sum kernels/moe_q4_0_slot_gemv_kc_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "cmd: ./test-backend-ops test -b GAUDI0 -o MUL_MAT_ID"
echo "  env ${BASE[*]}"
echo "--- BEGIN tbo ---"
env "${BASE[@]}" ./test-backend-ops test -b GAUDI0 -o MUL_MAT_ID </dev/null
rc=$?
echo "--- END tbo rc=$rc ---"
exit $rc
