#!/bin/bash
# h1032 -- the staged blk128 load-rate probes (plan items 0 and 1).
#
# Runs, in one container:
#   * gaudi-bringup smoke (idle-card gate)
#   * stage 0 (load-only) and stage 1 (+convert) at 12 and 24 TPCs, at a base
#     traffic (128 items = 160 MiB of weight) and 8x (1024 items = 1.25 GiB)
#   * t = floor + traffic/R fitted per (stage, parts) from the two sizes
#
# Stage 0 walks the shipped blk128 body's OWN weight address pattern; stage 1
# adds v_convert_u4_to_u8_all_b. The rung (GAUDI_STAGE* knobs) is card-only.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1032: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1032.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot'

echo "== h1032 stage_probe rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1032_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1032_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

# 128 items * (512 rows * (K/2) bytes) = 128 * 1,310,720 B = 160 MiB of weight
B_PER_ITEM=1310720

MED=0
run_one() { # stage parts mask items tag
    local stage=$1 parts=$2 mask=$3 items=$4 tag=$5
    local log="$OUT/h1032_s${stage}_p${parts}_${tag}.$REV.log"
    env GAUDI_STAGE="$stage" GAUDI_STAGE_K=5120 GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 GAUDI_STAGE_DEBUG=1 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1032 s=$stage p=$parts items=$items $tag] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\]|STAGE (PASS|FAIL)' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
    MED=$(awk '/median .* us\/run/{print $3; exit}' "$log")
    [ -n "$MED" ] || MED=0
}

fit_arm() { # stage parts mask
    local stage=$1 parts=$2 mask=$3
    run_one "$stage" "$parts" "$mask" 128 base
    local t1="$MED"
    run_one "$stage" "$parts" "$mask" 1024 x8
    local t2="$MED"
    local b1=$((128 * B_PER_ITEM))
    local b2=$((1024 * B_PER_ITEM))
    awk -v t1="$t1" -v t2="$t2" -v b1="$b1" -v b2="$b2" -v p="$parts" -v s="$stage" 'BEGIN{
        if (t1 <= 0 || t2 <= 0)  { printf "[FIT] stage=%s parts=%d NO-MEASURE\n", s, p; exit }
        if (t2 <= t1)            { printf "[FIT] stage=%s parts=%d NO-FIT (t8=%.1f <= tbase=%.1f)\n", s, p, t2, t1; exit }
        R = (b2 - b1) / (t2 - t1);          # bytes per us
        f = t1 - b1 / R;                    # launch floor, us
        gbps = R / 1000.0;                  # B/us -> GB/s (decimal)
        printf "[FIT] stage=%s parts=%d floor=%.1f us R=%.1f GB/s (%.1f GB/s/TPC) sub_base=%.1f sub_8x=%.1f GB/s\n",
               s, p, f, gbps, gbps / p, b1 / (t1 - f) / 1000.0, b2 / (t2 - f) / 1000.0
    }' | tee -a "$LOG"
}

# stages: positional args select which to fit (default all five); each stage
# gets parts 12 (mask 0x3) and 24 (mask 0xF), base + 8x.
STAGES="${*:-0 1 2 3 4}"
for s in $STAGES; do
    case "$s" in
        0) fit_arm 0 12 0x3; fit_arm 0 24 0xF ;;
        1) fit_arm 1 12 0x3; fit_arm 1 24 0xF ;;
        2) fit_arm 2 12 0x3; fit_arm 2 24 0xF ;;
        3) fit_arm 3 12 0x3; fit_arm 3 24 0xF ;;
        4) fit_arm 4 12 0x3; fit_arm 4 24 0xF ;;
        *) echo "[h1032] unknown stage '$s'" | tee -a "$LOG" ;;
    esac
done

echo "== done ==" | tee -a "$LOG"
