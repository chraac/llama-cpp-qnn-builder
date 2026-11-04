#!/bin/bash
# h54 probe -- MME one-variable: enable the second output store.
# storeEn1 (header 0x028 bit 23) set, baseAddrCOut1 (0x000) = C + 2*DIM_K
# (+512 B = one spatial row). Everything else is h53's descriptor.
#
#   mme    the rung itself (qid 16, one descriptor + command pair, no model)
#   post   post-run canary: smoke rung (device-alive check after a reset)
#
# Zero model loads; the bring-up rungs are their own launcher.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

echo "=== h54 $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $(cat /mnt/build_gaudi/build_rev.txt 2>/dev/null) ==="
echo "--- device nodes ---"
ls -l /dev/accel/ 2>&1 | sed 's/^/  /'

arm_mme() {
    echo "=== mme_hello_mul (storeEn1=1, COut1 = C + 512 B) ==="
    timeout 120 ./gaudi-bringup mme_hello_mul > /tmp/h54_mme.out 2>&1
    local rc=$?
    sed 's/^/  /' /tmp/h54_mme.out
    echo "=== mme_hello_mul rc=$rc ==="
}

arm_post() {
    echo "=== smoke (post-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
}

case "${1:-}" in
    mme)  arm_mme ;;
    post) arm_post ;;
    *)
        echo "usage: $0 {mme|post}" >&2
        exit 2
        ;;
esac
