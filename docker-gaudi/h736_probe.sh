#!/bin/bash
# h736 -- the last TPC static-list variant: base[1] EXECUTE = the kernel .text VA.
#   mme        : the proven E1 MME carrier        -- control (must RETIRE)
#   tpc820n7k  : tpc820n7 with ONE array element moved -- addrs4[1] = k_va
#                (the TPC kernel .text VA) instead of reg_dev + RECIPE_OFF.
#                Everything else is tpc820n7: gc_nop=1, bases {0,1,2,7}, the
#                224-B production NOP blob at base[7], alloc(rel=1,alloc=1).
# The carrier image is REQUIRED (without GAUDI_MCARR_IMAGE the static
# descriptors stay pristine, MME_CMD 0x0, and the control reads VACUOUS).
# Stop rules: the control must RETIRE before the arm runs; a device FAULT ends
# the slot (no retry, no sweep); read a fault from dmesg, not this log.
set -u
[ -d /mnt/build_gaudi ] || { echo "h736: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

run_arm() {
    local arm="$1" log="$OUT/h736_${1}.${REV}.log"
    local -a e=(GAUDI_H696_CELL="$arm" GAUDI_MCARR_IMAGE="${H736_IMAGE:-h383_base.bin}"
                GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}")
    [ "$arm" = mme ] || e+=(GAUDI_H696_ABN=1 GAUDI_H696_TARGET=25)
    env "${e[@]}" ./gaudi-bringup h696_mixed >"$log" 2>&1
    local rc=$?
    echo "--- h736 arm=$arm rc=$rc log=$log"
    grep -E '^\[H696\]|^\[H727\]|^\[H706\]' "$log" | grep -E 'program:|VERDICT|credit|TPC CB|H727|barrier wait|hits=' | sed 's/^/    /'
    if grep -q 'MOCK launcher' "$log"; then echo "  !! MOCK -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop" >&2; grep -Em2 "$FAULT_RE" "$log" >&2; return 2; fi
    if grep -q '> RETIRES' "$log"; then echo "  => $arm RETIRES"; return 0; fi
    echo "  => $arm did NOT retire"
    return 1
}

run_arm mme; rc_ctrl=$?
[ "$rc_ctrl" -eq 2 ] && { echo "h736: control UNRECALIBRATED (fault/mock) -- arm not run"; exit 2; }
run_arm tpc820n7k; rc=$?
[ "$rc" -eq 2 ] && exit 2
[ "$rc" -eq 0 ] && { echo "h736: tpc820n7k RETIRES -- base[1]=k_va is the differential (TPC-OPEN)"; exit 0; }
echo "h736: tpc820n7k did NOT retire (see VERDICT; dmesg for any ARC fault)"
exit 1
