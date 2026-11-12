#!/bin/bash
# h209 in-container driver: fw_image gate (all three images) then the card arms
# in the pre-registered order, ONE container.
#   ctl6      : GAUDI_M3B_CORE=6  (TPC completion FW; the control)
#   mme31     : GAUDI_M3B_CORE=31 (the MME completion FW; the variable)
#   cfg31     : only if mme31 faults/looks odd -- read the engine regs, no reload
#   noverify  : only if mme31 faults/looks odd -- MME loader without readback
# Decision rules are pre-registered (A load / B drain / C numerics); do not add arms.
#
# 2026-11-13 (dev 5a92ea384): the ctl6 arm completed HALT/SM/scheduler (status
# 0, four scheduler arcs out of halt) and then faulted before STEP_SCHED_HB with
# PCIE_ADDR_DEC_ERR (H/W 412), resetting the device (~40 s). That is the h60
# 2026-11-04 result and the h3-oracle §18/§21 wall, not the completion FW.
# The guard below stops on a nonzero control: the first version queued the MME
# arm inside the reset window and only collected `no session (fd -1)`.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
REV=${REV:-unknown}
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

say() { echo "[h209] $*"; }

keys() { # keys <log>: the exact decision lines
    local log=$1
    grep -E "\[FWI |\[FWB-ENG|\[MME CHAIN\]|\[MME INFO\]|\[MME STATUS\] step|\[MME RESULT\] step|\[MME (PASS|FAIL)\]|\[MME ARM2\] (steps|verdict)|\[MME\] hand ref|\[MME\]   w" "$log" | head -60
}

fwimage() {
    local log="$OUT/h209_fwimage.${REV}.log"
    say "=== fw_image gate begin $(date -Is) ==="
    timeout 120 ./gaudi-bringup fw_image --fw-dir /opt/habanalabs/engines_fw > "$log" 2>&1
    local rc=$?
    say "=== fw_image exit $rc ==="
    grep -E "\[FWI" "$log"
    return $rc
}

run_arm() { # run_arm <name> <env assignments...>
    local name=$1; shift
    local log="$OUT/h209_${name}.${REV}.log"
    if [ ! -e /dev/accel/accel0 ]; then
        say "ABORT $name: /dev/accel/accel0 missing"; return 99
    fi
    say "=== arm $name begin $(date -Is) dev=/dev/accel/accel0 ==="
    env "$@" timeout 300 ./gaudi-bringup mme_hello_mul > "$log" 2>&1
    local rc=$?
    say "=== arm $name exit $rc ==="
    keys "$log"
    return $rc
}

case "${1:-all}" in
all)
    say "rev=$REV host=$(hostname) pwd=$PWD date=$(date -Is)"
    fwimage || { say "STOP: fw_image gate failed (Falsifier A at the parse stage)"; exit 1; }

    run_arm ctl6    GAUDI_M3B_CORE=6  GAUDI_MME_CHAIN=1 GAUDI_MME_ARM=2
    ctl_rc=$?
    say "ctl6 rc=$ctl_rc"
    if [ "$ctl_rc" -ne 0 ]; then
        # The control precondition ("the chain init completes") is what the
        # MME arm depends on. A fault here is the §18 wall, not the FW file.
        say "STOP: control precondition failed (rc=$ctl_rc). Do NOT run the MME arm"
        say "in the reset window; the device needs ~40 s and a passing smoke."
        say "=== done $(date -Is) ==="
        exit 0
    fi

    run_arm mme31   GAUDI_M3B_CORE=31 GAUDI_MME_CHAIN=1 GAUDI_MME_ARM=2
    mme_rc=$?
    say "mme31 rc=$mme_rc"

    mlog="$OUT/h209_mme31.${REV}.log"
    odd=0
    if grep -q "\[FWB-ENG FAIL\]" "$mlog"; then odd=1; fi
    if [ "$mme_rc" -ne 0 ] && ! grep -q "\[MME RESULT\] step2" "$mlog"; then odd=1; fi
    if [ "$mme_rc" -eq 124 ]; then odd=1; fi
    if [ "$odd" -eq 1 ]; then
        say "mme31 odd/fault (rc=$mme_rc) -> pre-registered diagnostic controls"
        run_arm cfg31    GAUDI_M3B_CFG_ONLY=1 GAUDI_M3B_CORE=31 GAUDI_MME_CHAIN=1 GAUDI_MME_ARM=2
        say "cfg31 rc=$?"
        run_arm noverify GAUDI_M3B_NOVERIFY=1 GAUDI_M3B_CORE=31 GAUDI_MME_CHAIN=1 GAUDI_MME_ARM=2
        say "noverify rc=$?"
    else
        say "mme31 decisive (rc=$mme_rc); no diagnostic arms (pre-registered stop)"
    fi
    say "=== done $(date -Is) ==="
    ;;
*)
    echo "usage: $0 all" >&2; exit 2
    ;;
esac
exit 0
