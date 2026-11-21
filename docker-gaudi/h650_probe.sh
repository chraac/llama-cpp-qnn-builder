#!/bin/bash
# h650 -- the real 27B prefill GEMM on the MME, with A/B/C in scal's own
# `global_hbm` pool. One shape, one run, model-free.
#
# The shape is the largest real 27B prefill GEMM (h642): the fused ffn gate+up,
# M=512 N=27648 K=5120.  A = 512x5120 f16 = 5.0 MiB, B = 27648x5120 f16 =
# 270.0 MiB, C = 512x27648 f16 = 27.0 MiB (the generator stores fp16 C; the
# handover's "fp32 54 MiB" is wrong for this descriptor -- see the Outcome).
#
# Two numbers, one submit:
#   1. does a 270 MiB single operand run?  PASS = NMSE <= 1e-6, MME_CMD
#      0x000083ff, A round-trips byte-exact, one completion credit per submit,
#      and A/B/C VAs non-zero and distinct.
#   2. the PDMA publish of B into global_hbm, timed and printed as GB/s (h637
#      measured 25.6 GB/s into hbm_shared; global_hbm is unmeasured).
#
# The carrier is the proven h649 recipe byte-for-byte: the working CB/image/
# launch/`pdma_rx0` read-back, operands from `global_hbm` (GAUDI_H649_OPS=global).
# The ONLY additions are GAUDI_H650_SHAPE=ffn (the shape default) and a timed
# extra B fill on the same PDMA path before the normal operand publish.
#
# A device FAULT ends the lane: no variant sweep, no second shape, no retry.
# No ARC0 DCCM block read (GAUDI_MCARR_FWPRINT=0). One credit per submit.
#
# Usage: ./h650_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h650: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
# the shared recorded-carrier env block + its assertion (staged flat beside the
# probe: run_device.sh ships build_gaudi/ only)
CARRIER_ENV_SH="${CARRIER_ENV_SH:-/mnt/build_gaudi/carrier_env.sh}"
[ -f "$CARRIER_ENV_SH" ] || { echo "h650: $CARRIER_ENV_SH missing (stage docker-gaudi/tools/carrier_env.sh beside the probe)" >&2; exit 1; }
# shellcheck source=docker-gaudi/tools/carrier_env.sh
. "$CARRIER_ENV_SH"
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h650 rev=$REV out=$OUT"

PATCH="$CARRIER_PATCH"
IMG="$CARRIER_IMAGE"
[ -f "$PATCH" ] || { echo "h650: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }
[ -f "$IMG" ]   || { echo "h650: $IMG missing (the h340 carrier image)" >&2; exit 1; }

# A fault stops the lane. A clean API refusal (scal_alloc rc != 0, VA 0) or a
# descriptor-plan refusal is NOT a fault and must not match. Same set as h649.
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|not completed'

# the proven carrier env is the shared block; the h650 shape is the one addition.
LOG="$OUT/h650_ffn.$REV.log"
echo "--- gaudi-bringup mme_scal_carrier [ffn global] ---"
( cd /tmp && env "${CARRIER_ENV[@]}" GAUDI_H650_SHAPE=ffn \
      GAUDI_MMEMAT_M=512 GAUDI_MMEMAT_N=27648 GAUDI_MMEMAT_K=5120 \
      /mnt/build_gaudi/gaudi-bringup mme_scal_carrier ) >"$LOG" 2>&1
RC=$?
echo "  rc=$RC log=$LOG"

echo "  --- decoded ---"
grep -E '^\[MCARR\] (scal_init|h650 shape|h649 operands|h650 descriptor|region dev|pdma B-fill|launch submit|launch wait|credit|C [0-9]|C ==|NMSE|h650 SUMMARY|A round-trip)' "$LOG" | sed 's/^/  /'
grep -E '^\[MCARR (PASS|FAIL)\]' "$LOG" | sed 's/^/  /'

if grep -q 'MOCK' "$LOG"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  !! FAULT in $LOG -- device-level signal; STOP (report and exit)" >&2
    grep -Em3 "$FAULT_RE" "$LOG" | sed 's/^/    /' >&2
    exit 2
fi

# apparatus assertion BEFORE the verdict: the seeded image, the recorded pool
# (global_hbm), the retire witness (MME_CMD 0x83ff).
carrier_assert "$LOG" || exit $?

# ---- verdict: the numbers the brief gates on --------------------------------
init=$(grep -m1 '^\[MCARR\] scal_init rc=' "$LOG" | sed 's/.*rc=\(-*[0-9]*\).*/\1/')
nmse=$(grep -m1 '^\[MCARR\] NMSE' "$LOG" | sed 's/.*NMSE \([^ ]*\).*/\1/')
cmd=$(grep -m1 'witness after:' "$LOG" | sed 's/.*MME_CMD=\(0x[0-9a-fA-F]*\).*/\1/')
art=$(grep -m1 '^\[MCARR\] A round-trip:' "$LOG" | sed 's/.*round-trip: \([0-9]*\/[0-9]*\).*/\1/')
vdline=$(grep -m1 '^\[MCARR\] h650 shape ' "$LOG" | sed 's/^\[MCARR\] //')
fillline=$(grep -m1 '^\[MCARR\] h650 fill B ' "$LOG" | sed 's/^\[MCARR\] //')
sumline=$(grep -m1 '^\[MCARR\] h650 SUMMARY' "$LOG" | sed 's/^\[MCARR\] //')
gbs=$(printf '%s\n' "$fillline" | sed -n 's/.*-> \([0-9.]*\) GB\/s.*/\1/p')
A_BYTES=5242880   # 512*5120*2

pass=1
[ "${init:-x}" = "0" ] || pass=0
if [ -n "${nmse:-}" ] && ! awk -v n="$nmse" 'BEGIN{exit !(n+0 <= 1e-6)}'; then pass=0; fi
[ "${cmd:-}" = "0x000083ff" ] || pass=0
[ "${art:-}" = "$A_BYTES/$A_BYTES" ] || pass=0
grep -q '^\[MCARR\] credit +1: arrived' "$LOG" || pass=0
printf '%s\n' "$vdline" | grep -q 'nonzero+distinct yes' || pass=0
grep -q '^\[MCARR\] h650 fill B ' "$LOG" || pass=0
if [ -n "${gbs:-}" ] && ! awk -v g="$gbs" 'BEGIN{exit !(g+0 > 0)}'; then pass=0; fi
grep -q '^\[MCARR PASS\]' "$LOG" || pass=0

echo "h650 RESULT: scal_init_rc=${init:-?} NMSE=${nmse:-?} MME_CMD=${cmd:-?} A_round_trip=${art:-?} fill_GBs=${gbs:-?} rc=$RC"
echo "  ${vdline:-<no h650 shape line>}"
echo "  ${fillline:-<no fill line>}"
echo "  ${sumline:-<no summary line>}"

if [ "$pass" -eq 1 ]; then
    echo "h650 PASS -- a 270 MiB real-shape operand runs on the MME from global_hbm"
    exit 0
fi
echo "h650 NOT PASS -- see $LOG"
exit 1
