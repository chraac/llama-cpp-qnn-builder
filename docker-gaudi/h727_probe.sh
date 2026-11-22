#!/bin/bash
# h727 -- arm 2, mirroring h706's proven invocation: the carrier image is
# REQUIRED (without GAUDI_MCARR_IMAGE the static descriptors stay pristine,
# MME_CMD 0x0, and the MME control reads VACUOUS), and non-mme arms take
# GAUDI_H696_ABN=1 / GAUDI_H696_TARGET=25.
#   mme      : the proven E1 MME carrier        -- control (RETIRES)
#   tpc820n7 : gc_nop=1 + the 224-B production NOP kernel at base[7] +
#              bases {0,1,2,7} + alloc(rel=1,alloc=1) in one packet
# Stop rules: a device FAULT ends the slot (no retry, no sweep).
set -u
[ -d /mnt/build_gaudi ] || { echo "h727: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'

run_arm() {
    local arm="$1" log="$OUT/h727_${1}.${REV}.log"
    local -a e=(GAUDI_H696_CELL="$arm" GAUDI_MCARR_IMAGE="${H727_IMAGE:-h383_base.bin}"
                GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}")
    [ "$arm" = mme ] || e+=(GAUDI_H696_ABN=1 GAUDI_H696_TARGET=25)
    env "${e[@]}" ./gaudi-bringup h696_mixed >"$log" 2>&1
    local rc=$?
    echo "--- h727 arm=$arm rc=$rc log=$log"
    grep -E '^\[H696\]|^\[H727\]|^\[H706\]' "$log" | grep -E 'program:|VERDICT|credit|TPC CB|H727|barrier wait' | sed 's/^/    /'
    if grep -q 'MOCK launcher' "$log"; then echo "  !! MOCK -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop" >&2; grep -Em2 "$FAULT_RE" "$log" >&2; return 2; fi
    if grep -q '> RETIRES' "$log"; then echo "  => $arm RETIRES"; return 0; fi
    echo "  => $arm did NOT retire"
    return 1
}

run_arm mme; rc_ctrl=$?
[ "$rc_ctrl" -eq 2 ] && { echo "h727: control UNRECALIBRATED (fault/mock) -- arm not run"; exit 2; }
run_arm tpc820n7; rc=$?
[ "$rc" -eq 2 ] && exit 2
[ "$rc" -eq 0 ] && { echo "h727: tpc820n7 RETIRES -- the production gc_nop recipe is the differential"; exit 0; }
echo "h727: tpc820n7 did NOT retire (see VERDICT)"
exit 1
