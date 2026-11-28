#!/bin/bash
# h1054c -- resolve the h1054 contradiction: is the rung partitioning at all?
#
# h1054/h1054b measured stage 4 at k=17408 items=10 parts=10 -> 502 us, i.e.
# 8.9 GB/s per TPC. The doc's per-op oracle (SS2.1) says the SAME shape on the
# real dispatch is 543.6 us at ONE partition (82 GB/s on one TPC) and 140.0 us
# at twelve. Two readings, mutually exclusive:
#   (a) the rung does not partition -> every stage probe since h1032 measured
#       one partition's worth of work and the "TPC scaling" columns are noise;
#   (b) the rung partitions fine, and stage 4 is ~9x slower per TPC than the
#       shipped body -> the ladder measured a different kernel.
# This sweep separates them: hold the shape fixed, move `parts`.
#   parts=1  -> all 10 items on one partition, serial per item: ~10x one item
#               if the rung partitions, ~1x if it does not.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1054c: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1054c.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== h1054c parts sweep (rung partitioning control) rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1054c_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1054c_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

run_one() { # stage items parts
    local stage=$1 items=$2 parts=$3
    local log="$OUT/h1054c_s${stage}_i${items}_p${parts}.$REV.log"
    env GAUDI_STAGE="$stage" GAUDI_STAGE_K=17408 GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK=0x3 \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1054c stage=$stage items=$items parts=$parts] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\] (stage=|median)' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
}

for P in 1 2 4 10; do
    run_one 4 10 $P
    run_one 0 10 $P
done

echo "== done ==" | tee -a "$LOG"
