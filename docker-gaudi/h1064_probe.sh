#!/bin/bash
# h1064 items 1-2 -- price the 256-row HALF-item body against the shipped
# 512-row body over the SAME w_q plane, plus the bitwise output diff.
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe GAUDI_STAGE_BODY=half arm and
# gemv_q4_0_blk128half were retired; the rung now REFUSES "half". Kept for the
# round's log only.
#
# Both bodies run the real ELFs by name (GAUDI_STAGE_BODY=shuf|half) through the
# stage_probe rung, with the stage-4 / production descriptor: {w_pad,1} f32 store,
# n_tok=1, index_space[1]=1. `GAUDI_STAGE_ITEMS` is the number of 512-row GROUPS
# for BOTH bodies, so the plane is identical:
#   k=17408, items=10  ->  w_pad = 5120 rows, w_q = 5120*8704 = 44.56 MB
#   shuf body: index_space[0] = 10 (512-row items)
#   half body: index_space[0] = 20 (256-row items)
#
# Arms: parts {10,16} x masks {0x3 = 12 TPCs, 0xF = 24 TPCs}. NOTE the launcher
# clamps parts to the 512-row-group item count for the SHIPPED body (items=10),
# so at parts=16 the shipped body runs 10 effective partitions while the half
# body (items=20) can use up to 16 (capped at sram: 12 at mask 0x3, 16 at 0xF).
# The parts=10 arms are the clean same-effective-parts comparison; the ratio is
# still printed at every (parts,mask) and annotated.
#
# The bitwise diff: the parts=10 mask=0x3 arms also dump their f32 output
# (GAUDI_STAGE_DUMPFILE) to $OUT; the two dumps are compared off-line on the
# dev box. The rung's planes are a fixed deterministic pattern, so two separate
# invocations see identical inputs.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1064: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1064.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'

echo "== h1064 half-item price rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1064_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1064_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

K=17408
ITEMS=10
MED=0
run_one() { # body parts mask dumpfile
    local body=$1 parts=$2 mask=$3 dump=${4:-}
    local log="$OUT/h1064_${body}_p${parts}_m${mask}.$REV.log"
    local denv=""
    [ -n "$dump" ] && denv="GAUDI_STAGE_DUMPFILE=$dump"
    env GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$ITEMS" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 $denv \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1064 body=$body k=$K items=$ITEMS parts=$parts mask=$mask] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\]' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
    MED=$(awk '/median .* us\/run/{print $3; exit}' "$log")
    [ -n "$MED" ] || MED=0
}

# --- the price arms (parts 10 then 16, mask 0x3 then 0xF); dump at p10/0x3 ---
run_one shuf 10 0x3 "$OUT/h1064_out_shuf_10_3.bin"; A_shuf_10_3=$MED
run_one half 10 0x3 "$OUT/h1064_out_half_10_3.bin"; A_half_10_3=$MED
run_one shuf 16 0x3;                                 A_shuf_16_3=$MED
run_one half 16 0x3;                                 A_half_16_3=$MED
run_one shuf 10 0xF;                                 A_shuf_10_F=$MED
run_one half 10 0xF;                                 A_half_10_F=$MED
run_one shuf 16 0xF;                                 A_shuf_16_F=$MED
run_one half 16 0xF;                                 A_half_16_F=$MED

BQ=$(( ITEMS * 512 * (K / 2) ))   # w_q bytes = 44,564,480
echo "[h1064] w_q = $BQ bytes ($(awk -v b=$BQ 'BEGIN{printf "%.2f", b/1e6}') MB)" | tee -a "$LOG"

# effective partition counts (launcher clamp): min(parts, sram=6*popcount(mask)),
# then min(., items); items = 10 (shuf) / 20 (half).
report() { # parts mask shuf_us half_us
    awk -v p=$1 -v m=$2 -v tu=$3 -v th=$4 -v B=$BQ 'BEGIN{
        sp = (m=="0x3") ? 12 : 24;
        ef = p; if (ef>sp) ef=sp; if (ef>10) ef=10;   # shipped body: items=10
        eh = p; if (eh>sp) eh=sp; if (eh>20) eh=20;   # half body: items=20
        if (tu<=0 || th<=0) { printf "[RATIO] parts=%s mask=%s NOVAL shuf=%s half=%s\n",p,m,tu,th; exit }
        ratio = tu/th;
        cls = (ef==eh) ? "same-eff-parts" : "eff-parts-differ";
        printf "[RATIO] parts=%s mask=%s eff_parts shuf=%d half=%d (%s) | shuf=%.1f us %.1f GB/s | half=%.1f us %.1f GB/s | half/full per-byte=%.3fx\n",
            p, m, ef, eh, cls, tu, B/(tu*1e-6)/1e9, th, B/(th*1e-6)/1e9, ratio
    }' | tee -a "$LOG"
}
report 10 0x3 "$A_shuf_10_3" "$A_half_10_3"
report 16 0x3 "$A_shuf_16_3" "$A_half_16_3"
report 10 0xF "$A_shuf_10_F" "$A_half_10_F"
report 16 0xF "$A_shuf_16_F" "$A_half_16_F"

echo "== done ==" | tee -a "$LOG"
