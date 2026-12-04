#!/bin/bash
# h1226 item 1 -- the SPMU event vocabulary on the blk128 stage ladder, zero build.
#
# SUPERSEDED by h1247_spmu2.sh (h1258). This driver passed the BARE
# GAUDI_SPMU_Q4X_KERNEL name. The fixture matches the table's ggml_-prefixed
# KERNEL column, so the bare form silently dispatched a DIFFERENT body (h1247
# item 2 run 1 vs run 2, rev bced337dc4). This driver's 1-TPC walls 640.30 /
# 640.19 / 629.75 us are therefore INVALID (bare-name body); the prefixed-name
# reference 344.72 / 344.12 / 333.75 us is BODY-SPECIFIC to the retired plain
# shuf object. h1268 retargets this driver to the reader-only `_xr` body (the
# substitution objects in kernels_h126/* are renamed to that descriptor
# spelling); its wall is a new datum, not 344 us. Kept for the record.
#
# The h108 differential join decoded 11 of 24 TPC-EML event ids into memory/stream
# and compute families using stimuli with known static mixes (stream/gemv/q8/mx/fa)
# but never a q4_0 blk128 arm ("q4_0's VPU 81 has no runtime fingerprint",
# gaudi-runtime-profiling.md §3). This driver runs the same sweep over the stage
# ladder that already isolates the body's pieces: stage 3 (loads only), 5 (+w_d
# loads), 9 (+f16->f32 convert), 7 (+mul/mac), 4 (the complete body), the const
# twin (full body, no scale loads) and the shipped ELF. Each stage object is
# substituted under the shipped name in its own GGML_GAUDI_KERNEL_PATH dir
# (h1220b's zero-build trick), so one fixture/plane/descriptor runs them all and
# the event deltas are attributable to the stage difference.
#
# The SPMU is one instance (dcore0/TPC0 EML) and the q4x fixture launches ONE TPC,
# so this fingerprints the body's own mix -- it does NOT see h1224's multi-TPC
# contention curve. That limitation is part of the record.
#
# Validity anchors (pre-registered, amended after first contact; CORRECTED h1258,
# RE-BASED h1268):
#   * h1226's 640.30 / 640.19 / 629.75 us walls are INVALID (bare-name body).
#     The 344.72 / 344.12 / 333.75 / 343.93 us prefixed-name walls are
#     BODY-SPECIFIC to the retired plain `shuf` object. h1253 deleted that body,
#     so this driver now runs the reader-only `_xr` body; its 1-TPC wall is a NEW
#     datum, not 344 us. The 91.96 us SPMU arm (h1253 item 4(h)) is SHAPE-UNKNOWN
#     and not comparable. The substitution anchor stays: stage4 (the body's
#     complete inner loop) must read within ~5 % of the shipped `_xr` arm.
#     If stage 4 diverges from the prefix, the substitution/descriptor did not
#     take: stop.
#   * stage 3/5/9/7/const are wrong-arithmetic BY DESIGN -> NOSCHECK too.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1226: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1226_spmu.$REV.log"; : > "$LOG"
SCRATCH=/mnt/build_gaudi/kernels_h126
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|\[SPMU FAIL\]'
FAULTS=0
N=0
ARMS=""

echo "== h1226 -- SPMU event sweep on the blk128 stage ladder (one TPC, q4x stimulus), rev=$REV ==" | tee -a "$LOG"
for d in "$SCRATCH"/*; do [ -d "$d" ] && echo "  $(basename "$d"): $(ls "$d" | tr '\n' ' ')" | tee -a "$LOG"; done
./gaudi-bringup smoke > "$OUT/h1226_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1226_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1226_smoke.$REV.log" | head -1))" | tee -a "$LOG"

# run <label> <kernel-path> <0|1 noscheck>
run() {
    local label=$1 path=$2 noscheck=$3
    local log="$OUT/h1226_${label}.$REV.log"
    local nosenv=""
    [ "$noscheck" = 1 ] && nosenv="GAUDI_Q4X_NOSCHECK=1"
    env $nosenv \
        GGML_GAUDI_KERNEL_PATH="$path" \
        GAUDI_SPMU_STIM=q4x GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128shuf_xr \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 \
        GAUDI_SPMU_RUNS=100 GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_WARMUP=3 \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    ARMS="$ARMS $label"
    local spot med
    spot=$(grep -aoE 'spot-check (PASS|FAIL)' "$log" | head -1 | awk '{print $2}')
    med=$(sed -n 's/^\[SPMU\] sweep *[0-9]* |.*| *\([0-9.]*\)$/\1/p' "$log" | head -1)
    awk -F'|' '/^\[SPMU\] sweep *[0-9]+ *\|/ {
        gsub(/ /, "", $1); sub(/^\[SPMU\]sweep/, "", $1);
        gsub(/ /, "", $5); gsub(/ /, "", $6); gsub(/ /, "", $7);
        print $1 "\t" $5 "\t" $6 "\t" $7
    }' "$log" > "$OUT/h1226_arm_${label}.tsv"
    local fault=""
    if grep -Eq "$FAULT_RE" "$log"; then fault="FAULT"; FAULTS=$((FAULTS + 1)); fi
    if [ ! -s "$OUT/h1226_arm_${label}.tsv" ]; then fault="NOSWEEP"; FAULTS=$((FAULTS + 1)); fi
    printf "%-8s spot=%-4s med_us=%-10s rows=%-3s rc=%s %s\n" \
        "$label" "${spot:--}" "${med:--}" "$(wc -l < "$OUT/h1226_arm_${label}.tsv")" "$rc" "$fault" | tee -a "$LOG"
}

run shipped ./kernels 1
run stage4  "$SCRATCH/stage4" 1
run stage3  "$SCRATCH/stage3" 1
run stage5  "$SCRATCH/stage5" 1
run stage9  "$SCRATCH/stage9" 1
run stage7  "$SCRATCH/stage7" 1
run const   "$SCRATCH/const"  1

# matrix: event id x arm, delta/launch (delta/cycle in parens)
{
    printf "ev"; for l in $ARMS; do printf "\t%s" "$l"; done; printf "\n"
    for e in $(seq 0 23); do
        printf "%2d" "$e"
        for l in $ARMS; do
            v=$(awk -F'\t' -v e="$e" '$1==e {printf "%s (%s)", $2, $3}' "$OUT/h1226_arm_$l.tsv")
            printf "\t%s" "${v:-NA}"
        done
        printf "\n"
    done
} | tee -a "$LOG"

echo "[h1226] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
