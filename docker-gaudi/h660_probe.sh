#!/bin/bash
# h660 -- does a FENCED legacy CS give a completion under scal_init?
#
# Pre-registered, model-free, one model-free card experiment. h656 Arm 0
# measured that under scal_init the shipped FENCE-FREE legacy CS (lin_dma_copy's
# body) is accepted and NEVER retires (seq 34 status 1 BUSY) and the mapped-CB
# completion DB never fires (counter 0). Archive §11.9 measured, pre-scal, that a
# legacy CS carrying a fence-0 increment kept the CS BUSY while the engine ran
# and the SOB fired. This lane asks whether an explicit fence increment plus a
# backend-SOB increment gives a completion under scal_init where the fence-free
# form does not.
#
# Three arms, one process each, same binary, run 0 -> 1 -> 2:
#   0  fenced CS,   NO scal_init      (the fenced form itself; device alloc)
#   1  fence-free CS, WITH scal_init  (reproduces h656's BUSY)
#   2  fenced CS,   WITH scal_init    (the hypothesis)
#
# Arms 1/2 copy scal `host_shared` pool VA -> VA (h656 a0's shape). The witness
# is the backend SOB (read before/after via READBLOCK; a delta of 1 is the
# signal), NOT the CS status. PASS (arm 2) = destination bytes match AND the SOB
# fired within the timeout.
#
# A device FAULT ends the lane: no retry, no variant sweep, no second form.
# Never program a core address into a device engine; no ARC0 DCCM read.
#
# Usage: ./h660_probe.sh [arm=0,1,2] [n=BYTES] [timeout_us=US] [reset_s=SECS]
#   GAUDI_H660_CFG      scal config (default ":/default.json")
#   GAUDI_H660_DCORE    SOB dcore (default 0)
#   GAUDI_H660_SOB      fixed SOB id (default: the backend's sm_ids pool)
set -u

H660_ARMS="0 1 2"
H660_N=4194304
H660_TIMEOUT_US=2000000
# a BUSY CS resets the device at fd close (h656: ~12 s; the runbook allows ~40 s)
H660_RESET_S=45
for _a in "$@"; do
    case "$_a" in
        arm=*)        H660_ARMS="${_a#arm=}" ;;
        n=*)          H660_N="${_a#n=}" ;;
        timeout_us=*) H660_TIMEOUT_US="${_a#timeout_us=}" ;;
        reset_s=*)    H660_RESET_S="${_a#reset_s=}" ;;
        *) echo "h660: unknown arg '$_a'" >&2; exit 2 ;;
    esac
done

[ -d /mnt/build_gaudi ] || { echo "h660: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h660: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h660_fenced_cs.${REV}.log"
: > "$LOG"

# A fault stops the lane. A clean API refusal / BUSY CS is NOT a fault.
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err'

echo "===== h660 fenced-CS-under-scal (arms=$H660_ARMS n=$H660_N) rev=$REV =====" | tee -a "$LOG"

rc_all=0
first=1
for arm in $H660_ARMS; do
    if [ "$first" = 1 ]; then
        first=0
    else
        echo "h660: ${H660_RESET_S}s reset window before arm $arm (a BUSY CS resets at fd close)" | tee -a "$LOG"
        sleep "$H660_RESET_S"
    fi
    echo "----- h660 arm $arm -----" | tee -a "$LOG"
    env -u SCAL_CFG_OVERRIDE_PATH \
        GAUDI_H660_ARM="$arm" \
        GAUDI_H660_N="$H660_N" \
        GAUDI_H660_TIMEOUT_US="$H660_TIMEOUT_US" \
        GAUDI_H660_CFG="${GAUDI_H660_CFG:-:/default.json}" \
        GAUDI_H660_DCORE="${GAUDI_H660_DCORE:-0}" \
        ./gaudi-bringup h660_fenced_cs 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    echo "h660: arm $arm rc=$rc" | tee -a "$LOG"
    if grep -qE "$FAULT_RE" "$LOG"; then
        echo "h660: DEVICE FAULT signature in the log -- the lane ends here (no retry)" | tee -a "$LOG"
        exit 3
    fi
    rc_all=$rc
done

# summary: the rung's own [H660 ...] rows, one line per arm
grep -E '^\[H660 ' "$LOG" | sed 's/^/  /' | tee -a "$LOG"

# arm 2 is the pre-registered experiment; its row is the lane's answer.
a2="$(grep -E '^\[H660 (PASS|FAIL)\] arm 2 ' "$LOG" | tail -1)"
case "$a2" in
    '')  echo "h660 RESULT: arm 2 did not run" | tee -a "$LOG" ;;
    *'[H660 PASS] arm 2 '*) echo "h660 RESULT: arm 2 PASS -- a fence gives a completion under scal_init" | tee -a "$LOG" ;;
    *)   echo "h660 RESULT: arm 2 FAIL -- no completion under scal_init (a complete result)" | tee -a "$LOG" ;;
esac
exit "$rc_all"
