#!/bin/bash
# h56 probe -- M8 arm 1: the MME CB is only the descriptor LBW write + the
# execute command + one explicit fence-0 increment immediate (PACKET_WAIT
# cycles=0, inc_val=1, id=0). No PACKET_FENCE and no eng/msg barrier, so no
# packet waits on an engine job the MME never declares. One variable against
# h55's step 2: the CB packet composition (descriptor bytes unchanged).
#
#   attest   H3 smoke rung: hlthunk open/count/hw_ip/version + NOP CB
#   launch   mme_hello_mul with GAUDI_MME_ARM=1 (the M8 arm 1 CB)
#   post     smoke, then a journalctl -k snapshot (reset / AXI evidence)
#
# Zero model loads; the bring-up rungs are their own launcher. One rung per
# invocation. A BUSY arm leaks its CS (hlthunk has no CS abort) and FD close
# resets the device (~40 s); run `post` after a failing `launch`.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

echo "=== h56 $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $(cat /mnt/build_gaudi/build_rev.txt 2>/dev/null) ==="
echo "--- device nodes ---"
ls -l /dev/accel/ 2>&1 | sed 's/^/  /'

arm_attest() {
    echo "=== smoke (pre-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
}

arm_launch() {
    echo "=== mme_hello_mul (GAUDI_MME_ARM=1: desc + cmd + fence-0 inc) ==="
    GAUDI_MME_ARM=1 timeout 120 ./gaudi-bringup mme_hello_mul > /tmp/h56_mme_arm1.out 2>&1
    local rc=$?
    sed 's/^/  /' /tmp/h56_mme_arm1.out
    echo "=== mme_hello_mul (arm1) rc=$rc ==="
}

arm_post() {
    echo "=== smoke (post-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
    echo "=== journalctl -k (last 120 lines) ==="
    journalctl -k -n 120 --no-pager 2>&1 | sed 's/^/  /'
}

case "${1:-}" in
    attest) arm_attest ;;
    launch) arm_launch ;;
    post)   arm_post ;;
    *)
        echo "usage: $0 {attest|launch|post}" >&2
        exit 2
        ;;
esac
