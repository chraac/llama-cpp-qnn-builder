#!/bin/bash
# h696 -- the mixed-group execution arm: does ONE scal compute0 program carrying
# MME + TPC (+ PDMA) retire on ONE scal_completion_group_wait credit, with every
# destination byte-verified non-vacuously?
#
# One arm per invocation (one fresh process each, in the plan's order):
#   mme      : the proven E1 MME carrier (one group, target 5)      — control
#   tpc      : one TPC engine-group dispatch of a REAL add_f32 CB    — control
#   mix      : MME (g0) + TPC (g1) under ONE alloc + one dispatch barrier
#   pdma_grp : mix + PDMA as a THIRD barrier group (the plan's untested form)
#   pdma_sig : mix + a signal_to_cg PDMA packet in the same program (vendor join)
#
# Destinations (each pre-filled DISTINCT, byte-checked after):
#   MME  -> C  = A*B^T (fp16 512x256x256 vs host ref; C-in 0x7E00)
#   TPC  -> to = ta + tb (1.5 + 2.25 = 3.75; to-in -1.0)
#   PDMA -> dst = ramp 0..0xFF (dst-in 0xA5)
# Prints VACUOUS when a destination still holds its pre-fill. A device FAULT
# ends the lane: no variant sweep, no retry.
#
# Usage: ./h696_probe.sh <mme|tpc|mix|pdma_grp|pdma_sig>
#   H696_IMAGE     carrier image (default h383_base.bin) for mme/mix/pdma arms
#   H696_TARGET    alloc-barrier target override
#   H696_ABN       alloc-barrier num_engine_group_type override (0 vendor / n)
set -u

ARM="${1:-}"
case "$ARM" in
    mme|tpc|mix|pdma_grp|pdma_sig) ;;
    *) echo "usage: h696_probe.sh <mme|tpc|mix|pdma_grp|pdma_sig>" >&2; exit 2 ;;
esac

[ -d /mnt/build_gaudi ] || { echo "h696: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h696 arm=$ARM rev=$REV out=$OUT"

# A fault stops the lane. A clean API refusal is NOT a fault.
FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err'

IMAGE="${H696_IMAGE:-h383_base.bin}"
LOG="$OUT/h696_${ARM}.${REV}.log"
echo "--- gaudi-bringup h696_mixed cell=$ARM ---"
env GAUDI_H696_CELL="$ARM" \
    GAUDI_MCARR_IMAGE="$IMAGE" \
    GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}" \
    GAUDI_H696_TARGET="${H696_TARGET:-}" \
    GAUDI_H696_ABN="${H696_ABN:-}" \
    ./gaudi-bringup h696_mixed >"$LOG" 2>&1
RC=$?
echo "  rc=$RC log=$LOG"

echo "  --- decoded ---"
grep -E '^\[H696\]' "$LOG" | sed 's/^/  /'

if grep -q 'MOCK launcher' "$LOG"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  !! FAULT in $LOG -- device-level signal; STOP (report and exit)" >&2
    grep -Em3 "$FAULT_RE" "$LOG" | sed 's/^/    /' >&2
    exit 2
fi
if grep -q '> RETIRES' "$LOG"; then
    echo "h696 $ARM RETIRES (one credit, every destination non-vacuous)"
    exit 0
fi
echo "h696 $ARM CLOSE -- see $LOG"
exit 1
