#!/bin/bash
# h48 probe -- M6 item 0: the MME hello-multiply over raw CS.
# One rung per invocation; run_device.sh splits on ';', '|' and '&&', so every
# arm is a function call, never a shell one-liner.
#
#   mme    the rung itself (qid 16, one descriptor + command pair, no model)
#   post   post-reset canary: the H3 smoke rung, after a device reset
#
# Zero model loads. Keep GGML_GAUDI_BATCH out of the way: the bring-up rungs
# are their own launcher and the batch pass is not involved.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

echo "=== h48 $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $(cat /mnt/build_gaudi/build_rev.txt 2>/dev/null) ==="
echo "--- device nodes ---"
ls -l /dev/accel/ 2>&1 | sed 's/^/  /'

arm_mme() {
    echo "=== mme_hello_mul ==="
    # 200 ms for the nullDesc retire, 1000 ms for the multiply (defaults)
    ./gaudi-bringup mme_hello_mul > /tmp/h48_mme.out 2>&1
    local rc=$?
    sed 's/^/  /' /tmp/h48_mme.out
    echo "=== mme_hello_mul rc=$rc ==="
}

arm_post() {
    echo "=== smoke (post-reset canary) ==="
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
