#!/bin/bash
# h749 -- bf16 on the PROVEN MME carrier (mme_scal_carrier), model-free.
#   fp16 : CONTROL (GAUDI_MME_DT=8) -- must [MCARR PASS] first (h679: 275.7 TFLOPS)
#   bf16 : the arm (GAUDI_MME_DT=9) -- credit + NMSE <= 1e-05 vs the CPU-bf16 ref
# One variable: the A/B dtype. C stays fp16 (dataTypeOut), so a PASS is recorded
# as "engine-accepts-bf16, accuracy bounded by the fp16 C store".
# A device FAULT ends the lane: no retry, no sweep.
set -u
[ -d /mnt/build_gaudi ] || { echo "h749: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h749: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
M="${GAUDI_MMEMAT_M:-512}"; N="${GAUDI_MMEMAT_N:-17408}"; K="${GAUDI_MMEMAT_K:-5120}"
NMSE_BAR='1e-05'

run_arm() { # $1=name  $2=dt
    local name="$1" dt="$2"
    local log="$OUT/h749_${name}.${REV}.log"
    echo "--- h749 arm=$name GAUDI_MME_DT=$dt M=$M N=$N K=$K ---"
    env GAUDI_MME_DT="$dt" GAUDI_MMEMAT_M="$M" GAUDI_MMEMAT_N="$N" GAUDI_MMEMAT_K="$K" \
        SCAL_CFG_OVERRIDE_PATH=scal_patch_256.json GAUDI_MCARR_IMAGE=h383_base.bin \
        GAUDI_MCARR_OPONE=1 GAUDI_MCARR_RINGPLACE=1 GAUDI_MCARR_FWPRINT=0 GAUDI_H649_OPS=global \
        ./gaudi-bringup mme_scal_carrier >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[MCARR (PASS|FAIL|NMSE|C )' "$log" | tail -4 | sed 's/^/    /'
    if grep -q 'MOCK launcher' "$log"; then echo "  !! MOCK -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop (confirm in dmesg)" >&2; grep -Em2 "$FAULT_RE" "$log" >&2; return 2; fi
    grep -q '^\[MCARR PASS\]' "$log" && return 0
    return 1
}

run_arm fp16 8; rc_fp16=$?
[ "$rc_fp16" -eq 2 ] && { echo "h749: control fault/mock -- arm not run"; exit 2; }
if [ "$rc_fp16" -ne 0 ]; then
    echo "h749: the fp16 CONTROL did not [MCARR PASS] -- apparatus uncalibrated; bf16 NOT read"
    exit 1
fi
run_arm bf16 9; rc_bf16=$?
[ "$rc_bf16" -eq 2 ] && exit 2
nmse="$(grep -oE 'nmse [0-9.eE+-]+' "$OUT/h749_bf16.${REV}.log" | awk '{print $2}' | tail -1)"
echo "== h749 verdict: fp16 PASS, bf16 rc=$rc_bf16 nmse=${nmse:-none} bar=$NMSE_BAR =="
[ "$rc_bf16" -eq 0 ] && { echo "h749: SEAM-ON -- bf16 retires (nmse ${nmse:-?}); engine-accepts-bf16, accuracy bounded by the fp16 C store"; exit 0; }
echo "h749: CLOSE -- bf16 did not pass; name the site from the log"
exit 1
