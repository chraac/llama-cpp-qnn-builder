#!/bin/bash
# h1054b -- the missing control for h1054: does the epilogue still cost anything
# at the REAL shape (1 chain per partition)?
#
# h1054 measured stage 4 (the body) at k=17408 items=10 parts=10 -> 502.2 us,
# 88.7 GB/s weight-only. That is either (a) the epilogue, or (b) single-chain
# latency that has nothing to do with the epilogue. h1032's ladder was measured
# at items=128 (10.7 chains/partition), so it cannot answer this.
#
# Arms (all k=17408, parts=10, one container):
#   stage 0  load only
#   stage 1  + u4->u8 convert
#   stage 2  + acc16 x2 MAC
#   stage 3  + shuffle + activation plane
#   stage 4  + w_d scales + fold/convert + mul + mac + store   (the body)
# at items=10 (1 chain/part) and items=40 (4 chains/part).
#
# If stage 3 at 1 chain also reads ~89 GB/s, the epilogue is irrelevant at the
# real shape and the limiter is chain-level memory parallelism. If stage 3 reads
# several hundred, the epilogue is even bigger than h1033 measured.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1054b: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1054b.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== h1054b real-shape stage control rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1054b_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1054b_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

run_one() { # stage items
    local stage=$1 items=$2
    local log="$OUT/h1054b_s${stage}_i${items}.$REV.log"
    env GAUDI_STAGE="$stage" GAUDI_STAGE_K=17408 GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS=10 GAUDI_STAGE_DCORE_MASK=0x3 \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1054b stage=$stage items=$items parts=10] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\] (stage=|median)' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
}

for I in 10 40; do
    for S in 0 1 2 3 4; do
        run_one $S $I
    done
done

echo "== done ==" | tee -a "$LOG"
