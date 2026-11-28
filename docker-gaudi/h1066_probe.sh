#!/bin/bash
# h1066 item 1 (the last open arm) -- price the "look" load-use variant
# (gemv_q4_0_blk128look) against the shipped 512-row body (gemv_q4_0_blk128shuf)
# over the SAME w_q plane, plus the bitwise output diff.
#
# The plan's item 0 closed card-free: the look body keeps the emitted word count
# DEAD FLAT (215 bundles, 50 loop cw) and only moves the four per-group weight
# loads one group earlier, but compiles at 41 VRF / 512 B VLM. The plan's 0-VLM
# gate rejected it on convention, yet the spill is a parked pair across the c0
# loop (2 stores preheader, 2 loads after, ZERO inside the loop) -- so its cost
# is per LAUNCH, not per block, and was unmeasured. This settles it.
#
# Both bodies run the real ELFs by name (GAUDI_STAGE_BODY=shuf|look) through the
# stage_probe rung, with the stage-4 / production descriptor: {w_pad,1} f32 store,
# n_tok=1, index_space[1]=1. `GAUDI_STAGE_ITEMS` is the number of 512-row GROUPS
# and BOTH bodies use the same index space (items work items), so the plane is
# identical:
#   k=17408, items=10  ->  w_pad = 5120 rows, w_q = 5120*8704 = 44.56 MB
#   shuf body: index_space[0] = 10 (512-row items)
#   look body: index_space[0] = 10 (512-row items)
# One item per partition is the real decode shape: parts=10, mask=0x3 (12 TPCs).
#
# The bitwise diff: both arms dump their f32 output (GAUDI_STAGE_DUMPFILE) to
# $OUT; the two dumps are compared off-line on the dev box. The rung's planes
# are a fixed deterministic pattern and x_d is filled non-zero for a real body,
# so the output is non-zero and the diff is meaningful. A load-use change cannot
# alter a value, so the expectation is BITWISE EQUAL.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1066: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1066.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== h1066 look4 load-use price rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1066_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1066_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

K=17408
ITEMS=10
PARTS=10
MASK=0x3
MED=0
run_one() { # body dumpfile
    local body=$1 dump=$2
    local log="$OUT/h1066_${body}_p${PARTS}_m${MASK}.$REV.log"
    env GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$ITEMS" \
        GAUDI_STAGE_PARTS="$PARTS" GAUDI_STAGE_DCORE_MASK="$MASK" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 GAUDI_STAGE_DUMPFILE="$dump" \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1066 body=$body k=$K items=$ITEMS parts=$PARTS mask=$MASK] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\]' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
    MED=$(awk '/median .* us\/run/{print $3; exit}' "$log")
    [ -n "$MED" ] || MED=0
}

BQ=$(( ITEMS * 512 * (K / 2) ))   # w_q bytes = 44,564,480
echo "[h1066] w_q = $BQ bytes ($(awk -v b=$BQ 'BEGIN{printf "%.2f", b/1e6}') MB)" | tee -a "$LOG"

run_one shuf "$OUT/h1066_out_shuf.bin"; A_shuf=$MED
run_one look "$OUT/h1066_out_look.bin"; A_look=$MED

awk -v tu=$A_shuf -v tl=$A_look -v B=$BQ 'BEGIN{
    if (tu<=0 || tl<=0) { printf "[RATIO] NOVAL shuf=%s look=%s\n",tu,tl; exit }
    printf "[RATIO] shuf=%.1f us %.1f GB/s | look=%.1f us %.1f GB/s | look/shuf per-byte=%.3fx (%.1f%% better)\n",
        tu, B/(tu*1e-6)/1e9, tl, B/(tl*1e-6)/1e9, tu/tl, 100.0*(tu/tl - 1.0)
}' | tee -a "$LOG"

echo "== done ==" | tee -a "$LOG"
