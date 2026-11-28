#!/bin/bash
# h1066 body work — INEXACT PERF PRICE of an all-bf16 epilogue on the shipped
# blk128 decode body (gemv_q4_0_blk128bf16) against the shipped body
# (gemv_q4_0_blk128shuf) over the SAME w_q plane.
#
# THIS IS A PRICING PROBE, NOT A FEATURE. The bf16 body carries the accumulator
# in bf16 across the whole block loop (8-bit mantissa over 544 blocks), so its
# output is numerically WRONG by construction. Never shipped, never a default.
# The outputs are NOT diffed for equality: they must differ.
#
# Four arms, one container:
#   shuf  10 items / 10 parts   one item per partition  (the real decode shape)
#   bf16  10 items / 10 parts   THE NUMBER
#   shuf 128 items / 12 parts   saturated               (control: bf16 must not help)
#   bf16 128 items / 12 parts   saturated
# k = 17408 -> w_q = items*512*8704 = 44.56 MB (10 items) / 570.4 MB (128 items).
# The stage_probe rung's descriptor is the production blk128 dispatch form:
# {w_pad,1} f32 store, n_tok = 1, one work item = one 512-row block.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1066_bf16: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1066_bf16_inexact.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== INEXACT — PERF PROBE ONLY: bf16 epilogue price, rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1066_bf16_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1066_bf16_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

K=17408
MED=0
run_one() { # body items parts mask
    local body=$1 items=$2 parts=$3 mask=$4
    local log="$OUT/h1066_bf16_${body}_i${items}_p${parts}_m${mask}.$REV.log"
    local bytes=$(( items * 512 * (K / 2) ))
    env GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1066-bf16 body=$body k=$K items=$items parts=$parts mask=$mask w_q=$bytes] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\]' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
    MED=$(awk '/median .* us\/run/{print $3; exit}' "$log")
    [ -n "$MED" ] || MED=0
}

ratio() { # label bytes us_a us_b
    awk -v L="$1" -v B="$2" -v ta="$3" -v tb="$4" 'BEGIN{
        if (ta<=0 || tb<=0) { printf "[RATIO %s] NOVAL %s=%s %s=%s\n", L, "shuf", ta, "bf16", tb; exit }
        printf "[RATIO %s] shuf=%.1f us %.1f GB/s | bf16=%.1f us %.1f GB/s | bf16/shuf per-byte=%.3fx (%.1f%% better)\n",
            L, ta, B/(ta*1e-6)/1e9, tb, B/(tb*1e-6)/1e9, ta/tb, 100.0*(ta/tb - 1.0)
    }' | tee -a "$LOG"
}

# --- the real shape: one item per partition ---
B10=$(( 10 * 512 * (K / 2) ))
run_one shuf 10 10 0x3; A=$MED
run_one bf16 10 10 0x3; B=$MED
ratio "i10_p10" "$B10" "$A" "$B"

# --- the saturated shape: 12 TPCs, every TPC fed ---
B128=$(( 128 * 512 * (K / 2) ))
run_one shuf 128 12 0x3; C=$MED
run_one bf16 128 12 0x3; D=$MED
ratio "i128_p12" "$B128" "$C" "$D"

echo "== done (INEXACT — PERF PROBE ONLY) ==" | tee -a "$LOG"
