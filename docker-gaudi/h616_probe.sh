#!/bin/bash
# h616 -- MME arm D, the production launch-program SHAPE. Model-free: the seam's
# mme_mulmat map rung (mme_submit_fp16_abt -> two 768-B QMAN CBs -> the h586
# two-chunk ssc=1 carrier -> the scal-stream dispatch). Arm D changes the
# scheduler RING PROGRAM only (4 recipe bases over 2 groups, alloc barrier
# target 36 over 4 group types, a 4-group dispatch barrier, two dispatches
# MME-then-TPC); the ECB lists stay where the seam put them (ss->ecb_area()).
#
# WHAT THIS SETTLES
#   control: reproduce h607's readout on the committed binary -- CMD 0,
#            C 0/81920, [MMEMAT FAIL], 0 faults.
#   shape:   GGML_GAUDI_MME_SHAPE=production -- does 0xB004 reach 0x3FF (the CB
#            was fetched) and does CQ_TSZ/CQ_PTR move off their control values?
#   fence:   GGML_GAUDI_MME_SHAPE=production-fence -- + FENCE_INC_IMMEDIATE and
#            the trailing release-only barrier 0x10800A06 (only if shape >= 0x3FF).
#
# The control is a KNOWN FAIL (the engine never executes the CB): the map rung
# exits rc 1 on its own [MMEMAT FAIL]. The gate here is the launcher attestation
# and 0 faults, not [MMEMAT PASS]. The register table (MME_CTRL / CMD / desc0
# and QMAN CQ_TSZ / CQ_PTR / PQ_PI / PQ_CI / CP_STS0) is the datum.
#
# IDENTITY: build_gaudi/build_rev.txt names the dev rev. One container, one
# process at a time. A MOCK line or a missing attestation voids the arm. Any
# device fault is recorded verbatim and the arm STOPS (0 faults budgeted).
# Usage: ./h616_probe.sh control | shape | fence
set -u

[ -d /mnt/build_gaudi ] || { echo "h616: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h616 rev=$REV out=$OUT arm=${1:-}"

FAULT_RE='tpc_hbw_rresp_err|not completed|reset|AXI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|VA-0 fault'

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log -- 0 faults. rc 1 is the rung's own [MMEMAT FAIL], allowed.
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" | sed 's/^/    /' >&2
        return 1
    fi
    return 0
}

# the register table: the two lines the rung prints after the wait.
regs() { # $1 = log
    grep -E '^\[MMEMAT\] MME_CTRL|^\[MMEMAT\] QMAN|^\[MMEMAT\] C [0-9]|^\[MMEMAT (PASS|FAIL)\]' "$1" |
        sed 's/^/  /'
}

arm_shape() { # $1 = arm name, rest = env assignments
    local arm="$1"; shift
    local log="$OUT/h616_${arm}.$REV.log"
    echo "--- mme_mulmat h616 arm=$arm ---"
    env GAUDI_MMEMAT_ARM=map "$@" ./gaudi-bringup mme_mulmat >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E 'scal-stream: raw dispatch|scal-stream: submit|arm D fence|mme_shape' "$log" | sed 's/^/  /' | head
    regs "$log"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    echo "[h616 $arm] captured (rc=$rc)"
    return 0
}

case "${1:-}" in
    control) arm_shape control ;;
    shape)   arm_shape shape GGML_GAUDI_MME_SHAPE=production ;;
    fence)   arm_shape fence GGML_GAUDI_MME_SHAPE=production-fence ;;
    *) echo "usage: $0 control | shape | fence" >&2; exit 2 ;;
esac
