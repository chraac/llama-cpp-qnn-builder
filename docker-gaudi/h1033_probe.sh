#!/bin/bash
# h1033 -- the blk128 epilogue bisect (plan items 0-2).
#
# h1032 showed the blk128 body's cap is its epilogue: stages 0-3 (load, convert,
# MAC, shuffle+activation) all read 1.33-1.34 TB/s and adding the w_d scales +
# fold/convert/multiply/store drops stage 4 to 685 GB/s with no TPC scaling.
# This driver prices the parts:
#   * stage 5 = stage 3 + the four w_d f16 scale loads per block (the second
#     plane's access pattern, digested into the int chains; no fold/convert/mul)
#   * stage 6 = stage 5 + the v1+v2 fold and convert_short128_to_float128
#   * stage 7 = stage 6 + the scale multiply into four float128 accs (the
#     faithful body minus the store)
#   * stage 9 (7a) = stage 6 + the f16->f32 convert ALONE (the h1033 CORRECTION:
#     isolate the convert_half128_to_float128 from stage 7's mul+mac). 8 is
#     reserved for h1054's twin.
#   * stage 10 = stage 9 with the DEFAULT (de-interleave) swizzle on the w_d
#     f16->f32 convert instead of SW_LINEAR -- a rate probe only (the body needs
#     SW_LINEAR for row/lane order), not a candidate.
#   * stage 4 (optional arg) = the body complete; stage4 - stage7 prices the
#     store by difference. Re-running stage 4 in THIS container/rev is the
#     cleanest store A/B.
#
# Runs, in one container:
#   * gaudi-bringup smoke (idle-card gate)
#   * each selected stage at 12 and 24 TPCs, at base traffic (128 items) and 8x
#     (1024 items)
#   * t = floor + traffic/R fitted per (stage, parts) from the two sizes, for
#     BOTH weight-only (w_q) and all-reads (w_q + x_q + w_d [+ x_d on stage 7])
set -u
[ -d /mnt/build_gaudi ] || { echo "h1033: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1033.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot'

echo "== h1033 stage_probe rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1033_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1033_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

# per-item traffic (k=5120): w_q = 512 rows * (K/2) B; x_q and w_d are nb*1024 B
# each; x_d is nb*4 B and only the faithful body (stage 7) reads it.
K=5120
NB=$((K / 32))                      # 160 32-k blocks
B_WQ=$((512 * (K / 2)))             # 1,310,720 B  weight-only
B_XQ=$((NB * 1024))                 # 163,840 B    packed activation plane (3+)
B_WD=$((NB * 1024))                 # 163,840 B    w_d f16 scales (4-7)
B_XD=$((NB * 4))                    # 640 B        x_d activation scales (4,7)

MED=0
run_one() { # stage parts mask items tag
    local stage=$1 parts=$2 mask=$3 items=$4 tag=$5
    local log="$OUT/h1033_s${stage}_p${parts}_${tag}.$REV.log"
    env GAUDI_STAGE="$stage" GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" \
        GAUDI_STAGE_RUNS=10 GAUDI_STAGE_WARMUP=3 GAUDI_STAGE_DEBUG=1 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    echo "[h1033 s=$stage p=$parts items=$items $tag] rc=$rc" | tee -a "$LOG"
    grep -aE '^\[STAGE\]|STAGE (PASS|FAIL)' "$log" | sed 's/^/   /' | tee -a "$LOG"
    if grep -Eq "$FAULT_RE" "$log"; then echo "   !! FAULT in $log" | tee -a "$LOG"; fi
    MED=$(awk '/median .* us\/run/{print $3; exit}' "$log")
    [ -n "$MED" ] || MED=0
}

fit_one() { # label stage parts t1 t2 b1 b2
    awk -v t1="$4" -v t2="$5" -v b1="$6" -v b2="$7" -v p="$3" -v s="$2" -v lab="$1" 'BEGIN{
        if (t1 <= 0 || t2 <= 0)  { printf "[FIT] %-11s stage=%s parts=%d NO-MEASURE\n", lab, s, p; exit }
        if (t2 <= t1)            { printf "[FIT] %-11s stage=%s parts=%d NO-FIT (t8=%.1f <= tbase=%.1f)\n", lab, s, p, t2, t1; exit }
        R = (b2 - b1) / (t2 - t1);          # bytes per us
        f = t1 - b1 / R;                    # launch floor, us
        gbps = R / 1000.0;                  # B/us -> GB/s (decimal)
        printf "[FIT] %-11s stage=%s parts=%d floor=%.1f us R=%.1f GB/s (%.1f GB/s/TPC) sub_base=%.1f sub_8x=%.1f GB/s\n",
               lab, s, p, f, gbps, gbps / p, b1 / (t1 - f) / 1000.0, b2 / (t2 - f) / 1000.0
    }' | tee -a "$LOG"
}

fit_arm() { # stage parts mask
    local stage=$1 parts=$2 mask=$3
    local xd=0; [ "$stage" = 7 ] && xd=$B_XD
    local wr=$((B_WQ + B_XQ + B_WD + xd))   # all-reads per item for this stage

    run_one "$stage" "$parts" "$mask" 128 base
    local t1="$MED"
    run_one "$stage" "$parts" "$mask" 1024 x8
    local t2="$MED"

    fit_one weight-only "$stage" "$parts" "$t1" "$t2" $((128 * B_WQ)) $((1024 * B_WQ))
    fit_one all-reads   "$stage" "$parts" "$t1" "$t2" $((128 * wr))   $((1024 * wr))
}

# stages: positional args select which to fit (default the three new ones); each
# gets parts 12 (mask 0x3) and 24 (mask 0xF), base + 8x. Pass 4 to also re-run
# the body-complete reference for the store-by-difference.
STAGES="${*:-5 6 7}"
for s in $STAGES; do
    case "$s" in
        4) fit_arm 4 12 0x3; fit_arm 4 24 0xF ;;
        5) fit_arm 5 12 0x3; fit_arm 5 24 0xF ;;
        6) fit_arm 6 12 0x3; fit_arm 6 24 0xF ;;
        7) fit_arm 7 12 0x3; fit_arm 7 24 0xF ;;
        9) fit_arm 9 12 0x3; fit_arm 9 24 0xF ;;
       10) fit_arm 10 12 0x3; fit_arm 10 24 0xF ;;
        *) echo "[h1033] unknown stage '$s'" | tee -a "$LOG" ;;
    esac
done

echo "== done ==" | tee -a "$LOG"
