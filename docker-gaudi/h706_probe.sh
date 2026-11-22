#!/bin/bash
# h706 -- the TPC engine-group dispatch form ladder. One fresh `gaudi-bringup`
# process per arm (scal_init cannot coexist across arms). The single variable is
# the TPC CB's static-desc offset (recipe_base+0x1200 in h696 -> +0x820, the
# seam's own one-chunk offset); tpc820e adds dispatch eng_offset=256.
#
#   mme     : the proven E1 MME carrier (one group, target 5)      -- control (RETIRES)
#   tpc     : h696's exact TPC form, CB at recipe_base+0x1200       -- calibration (TIMEOUT)
#   tpc820  : the same TPC form, CB at recipe_base+0x820            -- the discriminator
#   tpc820e : tpc820 + dispatch eng_offset=256
#
# Stop rules: the mme control is recorded, not stopped on. Among the TPC arms,
# stop at the first RETIRES. A device FAULT ends the slot: no retry, no sweep.
#
# Usage: ./h706_probe.sh <mme|tpc|tpc820|tpc820n|tpc820e|all>
#   tpc820n : tpc820 + gc_nop=1 on the TPC dispatch -- the ONE bit production's
#             captured TPC dispatch carries (mme-code-research-archive.md:3250).
set -u

[ -d /mnt/build_gaudi ] || { echo "h706: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

run_arm() {
    local arm="$1" log="$OUT/h706_${1}.${REV}.log"
    local -a e=(GAUDI_H696_CELL="$arm" GAUDI_MCARR_IMAGE="${H706_IMAGE:-h383_base.bin}"
                GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}")
    [ "$arm" = mme ] || e+=(GAUDI_H696_ABN=1 GAUDI_H696_TARGET=25)
    env "${e[@]}" ./gaudi-bringup h696_mixed >"$log" 2>&1
    local rc=$?
    echo "--- h706 arm=$arm rc=$rc log=$log"
    grep -E '^\[H696\]|^\[H706\]' "$log" | grep -E 'program:|VERDICT|credit|TPC CB|H706' | sed 's/^/    /'
    if grep -q 'MOCK launcher' "$log"; then echo "  !! MOCK -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop" >&2; grep -Em2 "$FAULT_RE" "$log" >&2; return 2; fi
    if grep -q '> RETIRES' "$log"; then echo "  => $arm RETIRES"; return 0; fi
    echo "  => $arm did NOT retire"
    return 1
}

ARM="${1:-all}"
if [ "$ARM" != all ]; then run_arm "$ARM"; exit $?; fi

# control first (recorded, never a stop); then the TPC ladder, stop at first retire
run_arm mme; rc_ctrl=$?
[ "$rc_ctrl" -eq 2 ] && exit 2          # a fault/mock on the control is uncalibrated
run_arm tpc;   rc=$?; [ "$rc" -eq 2 ] && exit 2; [ "$rc" -eq 0 ] && { echo "h706: h696 tpc form RETIRES at this rev"; exit 0; }
run_arm tpc820; rc=$?; [ "$rc" -eq 2 ] && exit 2; [ "$rc" -eq 0 ] && { echo "h706: tpc820 RETIRES -- CB offset 0x820 is the differential"; exit 0; }
run_arm tpc820n; rc=$?; [ "$rc" -eq 2 ] && exit 2; [ "$rc" -eq 0 ] && { echo "h706: tpc820n RETIRES -- gc_nop=1 (production's bit) is the differential"; exit 0; }
run_arm tpc820e; rc=$?; [ "$rc" -eq 2 ] && exit 2; [ "$rc" -eq 0 ] && { echo "h706: tpc820e RETIRES -- eng_offset=256 is the differential"; exit 0; }
echo "h706: every TPC form did NOT retire -- CLOSE naming the single-desc-static-list class"
exit 1
