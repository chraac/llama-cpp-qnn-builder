#!/bin/bash
# h737 -- the bf16 MME seam, model-free on the seam's own rung.
#   fp16 : the CONTROL (knob absent-equivalent DT=8) -- must retire 1 credit
#   bf16 : the arm (GAUDI_MME_DT=9) -- must retire with NMSE <= 1e-05 vs the
#          rung's CPU reference (pre-registered; do NOT move it after the read)
# One variable: the dtype. Same shape (M=512 N=17408 K=5120), same carrier env.
# The carrier image is REQUIRED: without GAUDI_MCARR_IMAGE the static
# descriptors stay pristine and the run reads VACUOUS (MME_CMD 0x0).
# A device FAULT ends the lane: no variant sweep, no retry.
set -u
[ -d /mnt/build_gaudi ] || { echo "h737: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h737: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
M="${GAUDI_MMEMAT_M:-512}"; N="${GAUDI_MMEMAT_N:-17408}"; K="${GAUDI_MMEMAT_K:-5120}"
IMG="${H737_IMAGE:-h383_base.bin}"
NMSE_BAR='1e-05'

run_arm() { # $1=name  $2=dt
    local name="$1" dt="$2"
    local log="$OUT/h737_${name}.${REV}.log"
    echo "--- h737 arm=$name GAUDI_MME_DT=$dt M=$M N=$N K=$K ---"
    env GAUDI_MME_DT="$dt" GAUDI_MMEMAT_ARM=num \
        GAUDI_MMEMAT_M="$M" GAUDI_MMEMAT_N="$N" GAUDI_MMEMAT_K="$K" \
        GAUDI_MCARR_IMAGE="$IMG" GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}" \
        ./gaudi-bringup mme_mulmat >"$log" 2>&1
    local rc=$?
    echo "  rc=$rc log=$log"
    grep -E '^\[MMEMAT( |  *(PASS|FAIL))|mme-mulmat seam ENGAGED' "$log" | tail -6 | sed 's/^/    /'
    if grep -q 'MOCK launcher' "$log"; then echo "  !! MOCK -- nothing ran" >&2; return 2; fi
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT -- stop (confirm in dmesg)" >&2; grep -Em2 "$FAULT_RE" "$log" >&2; return 2; fi
    if grep -q 'seam ENGAGED' "$log"; then echo "    (seam ENGAGED: $(grep -m1 -o 'dt=[a-z0-9]*' "$log"))"; fi
    return $rc
}

# The CONTROL first: an uncalibrated fp16 arm makes the bf16 read meaningless.
run_arm fp16 8; rc_fp16=$?
[ "$rc_fp16" -eq 2 ] && { echo "h737: control fault/mock -- arm not run"; exit 2; }
run_arm bf16 9; rc_bf16=$?
[ "$rc_bf16" -eq 2 ] && exit 2

nmse_bf16="$(grep -E '^\[MMEMAT (PASS|FAIL)\]' "$OUT/h737_bf16.${REV}.log" | grep -o 'nmse [0-9.eE+-]*' | awk '{print $2}' | tail -1)"
echo "== h737 verdict: control_rc=$rc_fp16 bf16_rc=$rc_bf16 bf16_nmse=${nmse_bf16:-none} bar=$NMSE_BAR =="
if [ "$rc_fp16" -ne 0 ]; then
    echo "h737: control did NOT retire -- the apparatus is uncalibrated; no bf16 read (record it)"
    exit 1
fi
if [ "$rc_bf16" -eq 0 ]; then
    echo "h737: SEAM-ON -- bf16 retires with nmse ${nmse_bf16:-?} (<= $NMSE_BAR); record it as engine-accepts-bf16 (the fp16 C store bounds accuracy)"
    exit 0
fi
echo "h737: CLOSE -- the bf16 arm did not pass; name the site from the log (reject / cast / C store)"
exit 1
