#!/bin/bash
# h53 probe -- MME one-variable: clear masterWaitForSlaveFence in the sync word
# (0x1BF7F -> 0x13F7F), everything else identical to the h52 probe.
#
#   mme    the rung itself (qid 16, one descriptor + command pair, no model)
#   post   post-run canary: H3 smoke rung (device-alive check after a reset)
#
# Zero model loads; the bring-up rungs are their own launcher.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

echo "=== h53 $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $(cat /mnt/build_gaudi/build_rev.txt 2>/dev/null) ==="
echo "--- device nodes ---"
ls -l /dev/accel/ 2>&1 | sed 's/^/  /'

arm_mme() {
    echo "=== mme_hello_mul (sync word 0x13F7F) ==="
    timeout 120 ./gaudi-bringup mme_hello_mul > /tmp/h53_mme.out 2>&1
    local rc=$?
    sed 's/^/  /' /tmp/h53_mme.out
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
