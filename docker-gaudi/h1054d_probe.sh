#!/bin/bash
# h1054d -- is the rung's `parts` knob inert? (the h1054c follow-up)
#
# h1054c: at k=17408 items=10, parts 1/2/4/10 all give 502.4-502.7 us for stage 4
# and 345.9-346.5 us for stage 0 -- `parts` changed nothing. But the real-dispatch
# oracle (doc SS2.1) moves the same shape 543.6 us @1 -> 140.0 us @12, and h1032
# reported 1.34 -> 2.35 TB/s for stages 0-3 when its driver varied parts 12 -> 24
# *together with* the DCORE mask. Two arms separate the knobs:
#   A. the h1032 shape (k=5120 items=128): parts=1 vs parts=12, mask held at 0x3.
#      If they differ, `parts` works and h1054c's flatness is a small-shape effect.
#      If identical, `parts` is inert and every stage arm since h1032 ran on the
#      partition count the launcher picks on its own.
#   B. k=17408 items=40: mask 0x3 vs 0xF. If identical, the TPC count cannot help
#      a 4-item-per-partition launch either; if 0xF wins, the mask is the knob.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1054d: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1054d.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== h1054d parts-vs-mask control rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1054d_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1054d_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

run_one() { # stage k items parts mask
    local stage=$1 k=$2 items=$3 parts=$4 mask=$5
    local log="$OUT/h1054d_s${stage}_k${k}_i${items}_p${parts}_m${mask}.$REV.log"
    env GAUDI_STAGE="$stage" GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1054d s=$stage k=$k i=$items p=$parts m=$mask] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\] median' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
}

# A. the h1032 shape: does `parts` do anything when the mask is held fixed?
run_one 4 5120 128 1  0x3
run_one 4 5120 128 12 0x3
run_one 0 5120 128 1  0x3
run_one 0 5120 128 12 0x3

# B. does the TPC mask do anything at 4 items per partition?
run_one 4 17408 40 10 0x3
run_one 4 17408 40 10 0xF

echo "== done ==" | tee -a "$LOG"
