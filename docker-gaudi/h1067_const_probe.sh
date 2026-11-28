#!/bin/bash
# h1067 DISCRIMINATOR — is the blk128 epilogue's cost the ARITHMETIC
# (mul_x2 + mac_x2) or the DEPENDENCY on the w_d / x_d scale loads?
#
# THIS IS A PRICING PROBE, NOT A FEATURE. The const body
# (gemv_q4_0_blk128const) is the shipped body with its epilogue scale operands
# (the per-row f16 w_d load and the x_d activation scale) replaced by REGISTER
# CONSTANTS 1.0; its output is numerically WRONG by construction. Never
# shipped, never a default. The outputs are NOT diffed: they must differ.
#
# Four arms, one container (one build):
#   shuf   10 items / 10 parts   one item per partition  (the real decode shape)
#   const  10 items / 10 parts   THE NUMBER -- ~400 us => LOAD DEPENDENCY;
#                                ~500 us => ARITHMETIC
#   shuf  128 items / 12 parts   saturated                (control)
#   const 128 items / 12 parts   saturated (at 10.7 chains latency is hidden,
#                                so the two must NOT separate if the story is latency)
# k = 17408 -> w_q = items*512*8704 = 44.56 MB (10 items) / 570.4 MB (128 items).
# The const arm reads LESS than the shuf arm (no w_d 5.57 MB + no x_d); the
# rung's `reads` line still counts both, so GB/s OVERSTATES the const
# denominator. Compare MICROSECONDS, not bytes.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1067_const: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1067_const_inexact.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== INEXACT — PERF PROBE ONLY: epilogue discriminator (const vs shuf), rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1067_const_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1067_const_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

K=17408
MED=0
run_one() { # body items parts mask
    local body=$1 items=$2 parts=$3 mask=$4
    local log="$OUT/h1067_const_${body}_i${items}_p${parts}_m${mask}.$REV.log"
    local bytes=$(( items * 512 * (K / 2) ))
    env GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1067-const body=$body k=$K items=$items parts=$parts mask=$mask w_q=$bytes] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\]' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
    MED=$(awk '/median .* us\/run/{print $3; exit}' "$log")
    [ -n "$MED" ] || MED=0
}

ratio() { # label us_a(shuf) us_b(const)
    awk -v L="$1" -v ta="$2" -v tb="$3" 'BEGIN{
        if (ta<=0 || tb<=0) { printf "[DELTA %s] NOVAL shuf=%s const=%s\n", L, ta, tb; exit }
        printf "[DELTA %s] shuf=%.1f us | const=%.1f us | const/shuf=%.3fx (%+.1f%% vs shipped)\n",
            L, ta, tb, tb/ta, 100.0*(tb/ta - 1.0)
    }' | tee -a "$LOG"
}

# --- the real shape: one item per partition ---
run_one shuf 10 10 0x3; A=$MED
run_one const 10 10 0x3; B=$MED
ratio "i10_p10" "$A" "$B"

# --- the saturated shape: 12 TPCs, every TPC fed ---
run_one shuf 128 12 0x3; C=$MED
run_one const 128 12 0x3; D=$MED
ratio "i128_p12" "$C" "$D"

echo "== done (INEXACT — PERF PROBE ONLY) ==" | tee -a "$LOG"
