#!/bin/bash
# h653 -- the EDMA engine-group fill through scal's OWN scheduler.
#
# The stake: the MME's 47.72 GiB weight plane costs 2.00 s per load at the PDMA
# route's 25.6 GB/s; at the EDMA engines' measured 621.8 GB/s it would cost
# 82 ms. This run is the rung that decides it.
#
# What is measured: a static ECB list carrying one DMA descriptor register
# program per EDMA engine (cpu_index 0..3), dispatched with
# DISPATCH_COMPUTE_ECB_LIST_V3 on EDMA_COMPUTE_GROUP, wrapped in
# UPDATE_RECIPE_BASE_V2 + ALLOC_BARRIER_V2 + DISPATCH_BARRIER, then one
# completion-group credit. src/dst are both scal `global_hbm` buffers; src is
# patterned once (untimed PDMA h2d). Each descriptor's write-completion message
# lands in its own hbm witness slot (an independent "the DMA finished" proof),
# and the destination's 4 KiB head and tail are read back and compared.
#
#   cell 1   4 MiB x1      (small-transfer floor)
#   cell 2  64 MiB x1
#   cell 3  64 MiB x16     (= 1 GiB of traffic -- THE number)
#
# PASS: >= 400 GB/s at 1 GiB with the completion crediting and the bytes
# matching. A clean "no path" is a valid outcome -- the negative is recorded.
#
# A device FAULT ends the lane: no variant sweep, no retry, no second command
# form. Never program a core address into a device engine; no ARC0 DCCM block
# read.
#
# Usage: ./h653_probe.sh
#   H653_ENGINES=N   engines dispatched (default 4; 5+ in one CS time out)
#   H653_REPS=N      reps of the 1 GiB cell (default 16)
#   H653_TIMEOUT_US  per-cell completion wait (default 5000000)
set -u

[ -d /mnt/build_gaudi ] || { echo "h653: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
echo "h653 rev=$REV out=$OUT"

PATCH="/mnt/build_gaudi/scal_patch_256.json"
[ -f "$PATCH" ] || { echo "h653: $PATCH missing (stage docker-gaudi/scal_patch_256.json)" >&2; exit 1; }

# A fault stops the lane. A clean API refusal (alloc FAIL rc != 0) is NOT a fault
# and must not match. Same set as h637/h649/h650/h651.
FAULT_RE='tpc_hbw_rresp_err|not completed|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|EDMA.*AXI'

LOG="$OUT/h653_edma_fill.$REV.log"
echo "--- gaudi-bringup h637_scal_arena arm=h653 (EDMA engine-group fill via scal scheduler) ---"
env GAUDI_H637_ARM=h653 \
    SCAL_CFG_OVERRIDE_PATH="$PATCH" \
    GAUDI_H653_ENGINES="${H653_ENGINES:-4}" \
    GAUDI_H653_REPS="${H653_REPS:-16}" \
    GAUDI_H653_TIMEOUT_US="${H653_TIMEOUT_US:-5000000}" \
    ./gaudi-bringup h637_scal_arena >"$LOG" 2>&1
RC=$?
echo "  rc=$RC log=$LOG"

echo "  --- decoded ---"
grep -E '^\[H637\] (arm=|pools:|compute0|buffers:)' "$LOG" | sed 's/^/  /'
grep -E '^\[H653\]' "$LOG" | sed 's/^/  /'
grep -E '^\[H653 (PASS|FAIL)\]' "$LOG" | sed 's/^/  /'

if grep -q 'MOCK' "$LOG"; then echo "  !! MOCK launcher -- nothing ran" >&2; exit 2; fi
if grep -Eq "$FAULT_RE" "$LOG"; then
    echo "  !! FAULT in $LOG -- device-level signal; STOP (report and exit)" >&2
    grep -Em3 "$FAULT_RE" "$LOG" | sed 's/^/    /' >&2
    exit 2
fi

if grep -q '^\[H653 PASS\]' "$LOG"; then
    echo "h653 PASS -- the EDMA scheduler fill is above"
    exit 0
fi
echo "h653 NOT PASS -- see $LOG"
exit 1
