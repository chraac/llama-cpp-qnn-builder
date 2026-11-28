#!/bin/bash
# h1065 item 1 -- measure the device-side handoff between two dependent
# kernels, and decide whether it is policy or hardware.
#
# RESULT 0 (agent-plans .../h1065-handoff-latency.md) established that the
# ordering cost is paid only ACROSS TPC partitions: a producer publishes the
# pass sequence into a completion word (flush + global store) and a consumer on
# another TPC polls it (cache_invalidate + load). This driver runs the
# `handoff_probe` rung, which measures that on the four registered probe ELFs
# (signal / wait_so / wait_idx / wait_nop):
#
#   arm 1 same  : signal, wait_so on ONE queue       (floor: the wait is free)
#   arm 2 cross : signal, wait_so on two partitions  (the handoff)
#   arm 3 nop   : signal, wait_nop on two partitions (same launches, no dep)
#   arm 4       : cross/same at E = 1,2,3,5 edges    (per-edge accumulation)
#   arm 5       : wait_idx vs wait_so @ E=EP         (is the poll form a cost)
#
# Each chain is ONE CS (submit_at_group). The rung prints [HANDOFF ...] rows; the
# falsifier and per-edge figure are rendered by the rung itself. The driver only
# gates the card and records the log. No model, no BE change.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1065: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1065_handoff.$REV.log"; : > "$LOG"
FAULT_RE='tpc_hbw_rresp_err|tpc_illegal_instruction|CS [0-9]+ not completed|Device or resource busy|no usable device|exceeds LUT cache'

echo "== h1065 handoff latency rev=$REV ==" | tee -a "$LOG"

# idle-card gate (a smoke rung in the same container must see the real card)
./gaudi-bringup smoke > "$OUT/h1065_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2|hlthunk launcher: card' "$OUT/h1065_smoke.$REV.log" \
    || { echo "  !! smoke (no real card: idle gate failed)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK (card present)" | tee -a "$LOG"

RUNS="${H1065_RUNS:-10}"
WARM="${H1065_WARMUP:-3}"
EP="${H1065_EP:-32}"
QIDA="${H1065_QIDA:-20}"
QIDB="${H1065_QIDB:-132}"

run_sweep() {
    local log="$OUT/h1065_handoff_main.$REV.log"
    env GAUDI_HANDOFF_RUNS="$RUNS" GAUDI_HANDOFF_WARMUP="$WARM" GAUDI_HANDOFF_EP="$EP" \
        GAUDI_HANDOFF_QIDA="$QIDA" GAUDI_HANDOFF_QIDB="$QIDB" \
        ./gaudi-bringup handoff_probe > "$log" 2>&1
    local rc=$?
    echo "[h1065 sweep runs=$RUNS warm=$WARM ep=$EP qidA=$QIDA qidB=$QIDB] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[HANDOFF' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then
        echo "   !! FAULT in $log" | tee -a "$LOG"
    fi
    return $rc
}

run_sweep
echo "== done ==" | tee -a "$LOG"
