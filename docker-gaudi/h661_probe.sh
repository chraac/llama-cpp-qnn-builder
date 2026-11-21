#!/bin/bash
# h661 -- is the completion witness ordered after the DMA?
#
# h660 arm 2 showed an in-band SOB increment (msg_long) fires under a
# never-retiring CS and the copy lands byte-exact. This lane asks the question
# that makes the witness usable: at the INSTANT the SOB moves, has the DMA
# finished writing? A witness that fires early is worse than none.
#
# One copy per process (a BUSY CS wedges its queue; the fd-close reset is
# expected, not a fault). Arms:
#   after   DMA chunks, then WAIT(0,1,0) + msg_long(SOB inc)   -- the test
#   before  msg_long(SOB inc), then WAIT + DMA chunks          -- the inversion
#           control: it should read SHORT at the instant. If it also reads
#           COMPLETE the instrument has no resolution -> INCONCLUSIVE.
#
# The instant read is NOT a full sweep: the tight SOB poll is followed at once
# by the destination's ORDER-LAST 4 KiB (a sequential DMA writes it last), then
# a sparse head/mid/tail sample. The full sweep runs only after a 100 ms settle.
#
# Usage: ./h661_probe.sh [after|before|all] [reps=N] [n=BYTES] [reset_s=SECS] [timeout_us=US]
#   default: all, after x3, before x1, n=48 MiB, 45 s reset window
#   GAUDI_H661_CFG / GAUDI_H661_DCORE / GAUDI_H661_SOB pass through.
set -u

MODE=all
AFTER_REPS=3
BEFORE_REPS=1
H661_N=50331648            # 48 MiB; 2*n must fit the 128 MB host_shared pool
H661_TIMEOUT_US=5000000
# a BUSY CS resets the device at fd close (h656/h660: ~40 s window)
H661_RESET_S=45
for _a in "$@"; do
    case "$_a" in
        after|before|all) MODE="$_a" ;;
        reps=*)       AFTER_REPS="${_a#reps=}"; BEFORE_REPS="${_a#reps=}" ;;
        n=*)          H661_N="${_a#n=}" ;;
        timeout_us=*) H661_TIMEOUT_US="${_a#timeout_us=}" ;;
        reset_s=*)    H661_RESET_S="${_a#reset_s=}" ;;
        *) echo "h661: unknown arg '$_a'" >&2; exit 2 ;;
    esac
done

[ -d /mnt/build_gaudi ] || { echo "h661: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h661: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h661_ordering.${REV}.log"
: > "$LOG"

# A fault stops the lane. A clean API refusal / BUSY CS is NOT a fault.
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err'

echo "===== h661 ordering witness (mode=$MODE n=$H661_N after=$AFTER_REPS before=$BEFORE_REPS) rev=$REV =====" | tee -a "$LOG"

first=1
rc_all=0
run_arm() {
    local arm="$1" rep="$2"
    if [ "$first" = 1 ]; then
        first=0
    else
        echo "h661: ${H661_RESET_S}s reset window before $arm rep $rep (a BUSY CS resets at fd close)" | tee -a "$LOG"
        sleep "$H661_RESET_S"
    fi
    echo "----- h661 arm $arm rep $rep -----" | tee -a "$LOG"
    env -u SCAL_CFG_OVERRIDE_PATH \
        GAUDI_H661_ORDER="$arm" \
        GAUDI_H661_N="$H661_N" \
        GAUDI_H661_TIMEOUT_US="$H661_TIMEOUT_US" \
        GAUDI_H661_SETTLE_MS=100 \
        GAUDI_H661_CFG="${GAUDI_H661_CFG:-:/default.json}" \
        GAUDI_H661_DCORE="${GAUDI_H661_DCORE:-0}" \
        ${GAUDI_H661_SOB:+GAUDI_H661_SOB="$GAUDI_H661_SOB"} \
        ./gaudi-bringup h661_ordering 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    echo "h661: arm $arm rep $rep rc=$rc" | tee -a "$LOG"
    if grep -qE "$FAULT_RE" "$LOG"; then
        echo "h661: DEVICE FAULT signature in the log -- the lane ends here (no retry)" | tee -a "$LOG"
        exit 3
    fi
    rc_all=$rc
}

case "$MODE" in
    after)
        for r in $(seq 1 "$AFTER_REPS"); do run_arm after "$r"; done ;;
    before)
        for r in $(seq 1 "$BEFORE_REPS"); do run_arm before "$r"; done ;;
    all)
        for r in $(seq 1 "$AFTER_REPS");  do run_arm after  "$r"; done
        for r in $(seq 1 "$BEFORE_REPS"); do run_arm before "$r"; done ;;
esac

# summary: the rung's own RESULT rows, one per process
grep -E '^\[H661 RESULT\]' "$LOG" | sed 's/^/  /' | tee -a "$LOG"
exit "$rc_all"
