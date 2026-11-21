#!/bin/bash
# h654 -- the EDMA engines fill a scal buffer in the VENDOR'S FULL SHAPE.
#
# h653 dispatched a STATIC-ONLY ECB list on EDMA_COMPUTE_GROUP: accepted
# (submit 0), never executed (wait -2, witness 0/4, destination untouched). The
# vendor DMA recipe always also carries the dynamic half -- an `edma_wd_ctxt_t`
# copied into the ARC's DCCM by a SCHED_DMA and activated by WD_FENCE_AND_EXE.
# This run adds it: the same static register program PLUS the vendor dynamic
# WorkDist, dispatched with the proven E1 launch (recipe base 2 = dynamic,
# ALLOC_BARRIER_V2, DISPATCH_COMPUTE_ECB_LIST_V3 ssc=1/eng_offset=1, FENCE_INC,
# release barrier). src/dst are scal `global_hbm` buffers; the destination is
# byte-verified; each engine's wr_comp write lands in its own hbm_shared slot.
#
# One `scal_init` per cell (a fresh process each): a wedge in one cell cannot
# contaminate the next. The cells run only if the previous one EXECUTED (a
# non-zero witness AND both 4 KiB samples matching), per the handover's order.
#
#   cell 1   4 MiB x1      (the small-transfer floor)
#   cell 2  64 MiB x1
#   cell 3  64 MiB x16     (= 1 GiB of traffic -- THE number)
#
# PASS: >= 400 GB/s at 1 GiB with the completion crediting, a non-zero witness
# and the destination byte-verified. A clean "still never executes" is a
# complete result -- it closes the EDMA carrier question.
#
# A device FAULT ends the lane: no variant sweep, no retry, no second command
# form. Never program a core address into a device engine; no ARC0 DCCM read.
#
# Usage: ./h654_probe.sh
#   H654_ENGINES=N    engines dispatched (default 4; 5+ in one CS time out)
#   H654_REPS=N       reps of the 1 GiB cell (default 16)
#   H654_TIMEOUT_US   per-cell completion wait (default 5000000)
set -u

[ -d /mnt/build_gaudi ] || { echo "h654: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
[ -x ./gaudi-bringup ] || { echo "h654: ./gaudi-bringup missing" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h654_edma_full.$REV.log"
: > "$LOG"

PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] || { echo "h654: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }

# A fault stops the lane. A clean API refusal is NOT a fault and must not match.
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|EDMA.*AXI'

run_cell() {
    local n="$1"
    echo "===== h654 cell $n =====" >>"$LOG"
    env GAUDI_H637_ARM=h654 \
        SCAL_CFG_OVERRIDE_PATH="$PATCH" \
        GAUDI_H654_CELL="$n" \
        GAUDI_H654_ENGINES="${H654_ENGINES:-4}" \
        GAUDI_H654_REPS="${H654_REPS:-16}" \
        GAUDI_H654_TIMEOUT_US="${H654_TIMEOUT_US:-5000000}" \
        ./gaudi-bringup h637_scal_arena >>"$LOG" 2>&1
    local rc=$?
    echo "  cell $n gaudi-bringup rc=$rc"
    grep -E '^\[H654\] (cell|.*cluster)' "$LOG" | tail -2 | sed 's/^/  /'
    if grep -Eq "$FAULT_RE" "$LOG"; then
        echo "  !! FAULT in $LOG -- device-level signal; STOP (report and exit)" >&2
        grep -Em3 "$FAULT_RE" "$LOG" | sed 's/^/    /' >&2
        return 2
    fi
    if grep -q 'card-only rung' "$LOG" || grep -q 'MOCK launcher' "$LOG"; then
        echo "  !! MOCK/stub -- nothing ran" >&2
        return 2
    fi
    local line
    line="$(grep -E '^\[H654\] cell ' "$LOG" | tail -1)"
    if [ -z "$line" ]; then
        echo "  cell $n produced no cell line (pre-dispatch refusal? see $LOG)" >&2
        return 3
    fi
    if echo "$line" | grep -q 'witness 0/' || ! echo "$line" | grep -q 'head MATCH' || \
       ! echo "$line" | grep -q 'tail MATCH'; then
        echo "  cell $n did NOT execute/verify -- vendor full shape still does not fill" >&2
        return 3
    fi
    echo "  cell $n EXECUTED + byte-verified -- go on"
    return 0
}

echo "h654 rev=$REV out=$OUT"
echo "--- gaudi-bringup h637_scal_arena arm=h654 (EDMA vendor full shape) ---"

run_cell 1; r1=$?
if [ "$r1" -ne 0 ]; then
    echo "h654 STOP after cell 1 (rc=$r1); log=$LOG"
    [ "$r1" -eq 2 ] && exit 2
    exit 1
fi
run_cell 2; r2=$?
if [ "$r2" -ne 0 ]; then
    echo "h654 STOP after cell 2 (rc=$r2); log=$LOG"
    [ "$r2" -eq 2 ] && exit 2
    exit 1
fi
run_cell 3; r3=$?
echo "h654 done: cells 1=$r1 2=$r2 3=$r3 log=$LOG"
grep -E '^\[H654 (PASS|FAIL)\]' "$LOG" | sed 's/^/  /'
[ "$r3" -eq 2 ] && exit 2
exit 0
