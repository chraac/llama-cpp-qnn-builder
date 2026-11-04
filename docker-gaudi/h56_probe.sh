#!/bin/bash
# h56 probe -- M8 arm 2: step 2's descriptor + command CB, byte for byte,
# submitted as a scheduler ECB list through the scal CCB stream instead of a
# direct-CS chunk on qid 16. One variable against h55's step 2: the dispatch
# layer. The CB carries the vendored header's static-desc opcode
# (ECB_CMD_STATIC_DESC_V2 = 4; the shipped libscal.so build writes 5), and the
# rung prints the 28-byte ring program so the log can be checked against the
# prediction below.
#
#   attest   H3 smoke rung: hlthunk open/count/hw_ip/version + NOP CB
#   launch   mme_hello_mul with GAUDI_MME_ARM=2 (the ECB-list dispatch)
#   post     smoke, then a kernel-journal snapshot (reset / AXI evidence)
#
# FW prerequisite: the driver loads no ARC FW, so the scal transports are
# inert until scal's init is replayed, and rung_fw_bringup is a different
# rung on its own fd. A fresh load therefore leaves the scheduler DCCM zeroed
# and the heartbeat frozen; the arm prints that state, and on a fresh card the
# expected record is "PI rung, nothing consumed". Do not auto-run fw_bringup
# from here: a separate process is a separate fd.
#
# Zero model loads; the bring-up rungs are their own launcher. One rung per
# invocation. Arm 2 has no CS, so a non-consuming arm cannot wedge the queue
# the way a BUSY legacy chunk does; the teardown (disarm monitor, zero SOB)
# still runs first. Run `post` after an arm that resets the device.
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
    echo "=== prediction: program w0=00000129 (UPDATE_RECIPE_BASE_V2, opcode 9, ==="
    echo "===             1 addr, 1 group), w1=00000000 (MME group),          ==="
    echo "===             w4=0000c007 (DISPATCH, opcode 7, group 0, single     ==="
    echo "===             static+dynamic), w5=00000001 (static offset 0x100>>8); ==="
    echo "===             static list w0 = (cpu 31 << 8) | (CB bytes << 16) | 4 ==="
    echo "=== mme_hello_mul (GAUDI_MME_ARM=2: desc+cmd CB as a scal-CCB ECB list) ==="
    GAUDI_MME_ARM=2 timeout 120 ./gaudi-bringup mme_hello_mul > /tmp/h56_mme_arm2.out 2>&1
    local rc=$?
    sed 's/^/  /' /tmp/h56_mme_arm2.out
    echo "=== mme_hello_mul (arm2) rc=$rc ==="
}

arm_post() {
    echo "=== smoke (post-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
    # journalctl is absent in the device container (h55): this prints the
    # container's view; read the host journal over SSH for reset/AXI lines.
    echo "=== journalctl -k (last 120 lines, may be absent in-container) ==="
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
