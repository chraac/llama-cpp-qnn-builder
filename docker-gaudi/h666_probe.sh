#!/bin/bash
# h666 -- the COPY that completes: a real d2d copy (distinct data) on scal's
# compute0 PDMA stream under scal_init, priced against the legacy-CS copy on the
# same binary, at 4 KiB / 64 KiB / 4 MiB.
#
# Arm 1 (scal PDMA, gaudi-bringup h637_scal_arena arm=copy): src=pattern A, dst
#   pre-filled with a DIFFERENT pattern ~A, one submit per copy, one scal
#   completion credit, then a head/mid/tail d2h verify that dst now reads A.
#   GAUDI_H666_REPS single-copy submits per cell; the timing is submit->credit.
# Arm 2 (legacy-CS control, gaudi-bringup h666_legacy_copy): lin_dma_copy's body
#   (N x <=64 KiB LIN_DMA packets, no barrier, no fence) on the copy qid, NO
#   scal_init, same three sizes; the timing is submit->CS-retire. This is the
#   pre-scal cost the scal route is compared against.
#
# A device FAULT ends the lane. A per-cell FAIL (credit timeout, byte mismatch)
# does not: the control still runs, so the cost comparison has both numbers.
#
# Usage: ./h666_probe.sh
set -u

[ -d /mnt/build_gaudi ] || { echo "h666: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h666 rev=$REV out=$OUT"

PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] || { echo "h666: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }

# Same set as h637/h649/h650/h651: a device-level signal, not a clean API refusal.
FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

REPS="${H666_REPS:-8}"
TMO="${H666_TIMEOUT_US:-5000000}"

# ── arm 1: the scal PDMA copy (compute0, under scal_init) ───────────────────
LOG1="$OUT/h666_scalcopy.$REV.log"
echo "--- gaudi-bringup h637_scal_arena arm=copy (scal PDMA d2d copy) ---"
env GAUDI_H637_ARM=copy \
    SCAL_CFG_OVERRIDE_PATH="$PATCH" \
    GAUDI_H666_REPS="$REPS" \
    GAUDI_H666_TIMEOUT_US="$TMO" \
    ./gaudi-bringup h637_scal_arena >"$LOG1" 2>&1
RC1=$?
echo "  rc=$RC1 log=$LOG1"
grep -E '^\[H637\] arm=|^\[H637\] compute0|^\[H666\]|^\[H666 (PASS|FAIL)\]' "$LOG1" | sed 's/^/  /'
if grep -q 'MOCK' "$LOG1"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOG1"; then
    echo "  !! FAULT in $LOG1 -- device-level signal; STOP" >&2
    grep -Em3 "$FAULT_RE" "$LOG1" | sed 's/^/    /' >&2
    exit 2
fi

# ── arm 2: the legacy-CS copy control (NO scal_init, same binary) ───────────
LOG2="$OUT/h666_legacycopy.$REV.log"
echo "--- gaudi-bringup h666_legacy_copy (legacy-CS copy control, no scal_init) ---"
env GAUDI_H666_REPS="$REPS" \
    GAUDI_H666_TIMEOUT_US="$TMO" \
    ./gaudi-bringup h666_legacy_copy >"$LOG2" 2>&1
RC2=$?
echo "  rc=$RC2 log=$LOG2"
grep -E '^\[H666-legacy' "$LOG2" | sed 's/^/  /'
if grep -q 'MOCK' "$LOG2"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOG2"; then
    echo "  !! FAULT in $LOG2 -- device-level signal; STOP" >&2
    grep -Em3 "$FAULT_RE" "$LOG2" | sed 's/^/    /' >&2
    exit 2
fi

# ── the per-cell table (contract trace: credit wait=0 per cell) ────────────
echo "--- per-cell table: scal PDMA then legacy CS ---"
grep -hE '^\[H666\] cell|^\[H666-legacy\] cell|^\[H666 (PASS|FAIL)\]|^\[H666-legacy (PASS|FAIL)\]' \
    "$LOG1" "$LOG2" | sed 's/^/  /'

if grep -q '^\[H666 PASS\]' "$LOG1" && grep -q '^\[H666-legacy PASS\]' "$LOG2"; then
    echo "h666 PASS -- both arms' 3 cells credited and byte-verified; compare the timings above"
    exit 0
fi
echo "h666 NOT PASS -- see $LOG1 and $LOG2"
exit 1
