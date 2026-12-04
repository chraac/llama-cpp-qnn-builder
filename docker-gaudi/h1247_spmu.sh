#!/bin/bash
# h1247 item 1 -- the SPMU fingerprint of the SHIPPED in-plane body beside the
# pre-fix body, one TPC, zero build. Clone of h1226_probe.sh (the stage-ladder
# sweep); the arms are replaced and the anchors run FIRST:
#
# SUPERSEDED by h1247_spmu2.sh (h1258). This driver passed the BARE
# GAUDI_SPMU_Q4X_KERNEL name; the fixture matches only the ggml_-prefixed KERNEL
# column, so the bare form ran a DIFFERENT body (h1247 item 2, bced337dc4).
# h1226's walls it anchored on (640.30 / 640.19 / 629.75) are INVALID. h1268:
# the 344.72 / 344.12 us prefixed walls are BODY-SPECIFIC to the retired plain
# `shuf` object and do NOT anchor the fixed bodies; this driver now runs the
# reader-only `_xr` (pre-fix control) and the shipped in-plane `_xp` arm, and
# gate (a) is the `_xr` body's own 1-TPC self-consistency (within 2 %), not a
# fixed wall. Kept for the record.
#
#   prefix  ./kernels                 the reader-only `_xr` body (h1253's
#                                    replacement for the retired plain shuf)
#                                    (one v_f32_ld_g of x_d per block)
#   stage4  kernels_h126/stage4       h1226's substitution anchor (renamed to
#                                    the `_xr` descriptor spelling)
#   ---- gate (a) on the `_xr` body's own repeat, else STOP ----
#   xp      kernels_h1247/xp          the SHIPPED in-plane `_xp` body + both LUT
#                                    blobs. TRAP: the fixture's packed plane
#                                    carries CODES in bytes 8..11, so this arm
#                                    broadcasts garbage f32 scales (well-formed:
#                                    no denormal); its output is void, its
#                                    counters are the datum.
#   const   kernels_h126/const        the const twin (no scale loads at all)
#   xr      kernels_h1247/xr          the reader-only `_xr` object itself
#   xp_b    kernels_h1247/xp          the xp repeat (within-session noise)
#
# Every arm: GAUDI_Q4X_NOSCHECK=1 (h1258 audit: NOT a stale reference -- the
# 8/8 FAIL was the bare-name misresolved body; the wrong-arithmetic arms still
# need NOSCHECK), K=14336 N=4096, 100 launches x 4 batches of 6 event ids.
# Wall = the sweep-0 batch's median launch us (h1226's convention); the four
# batch medians are printed beside it.
#
# Nothing is overwritten: an existing h1247_*.<tag>.<rev>.* file stops the run;
# H1247_TAG=<tag> makes a fresh, separately named set.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1247: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
TAG="${H1247_TAG:-}"
SUF="$REV"; [ -n "$TAG" ] && SUF="$TAG.$REV"
LOG="$OUT/h1247_summary.$SUF.log"
for f in "$OUT"/h1247_*."$SUF".*; do
    [ -e "$f" ] && { echo "h1247: $f exists -- nothing is overwritten; set H1247_TAG for a fresh set" >&2; exit 4; }
done
: > "$LOG"
SCRATCH=/mnt/build_gaudi/kernels_h1247
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|\[SPMU FAIL\]'
FAULTS=0
N=0
ARMS=""
declare -A WALL MEDS OBJM

echo "== h1247 item 1 -- SPMU sweep: shipped in-plane (xp) vs reader-only (_xr), one TPC, q4x stimulus, rev=$REV tag=${TAG:-none} ==" | tee -a "$LOG"
echo "h1268: the corrected 1-TPC walls 344.72 / 344.12 us (h1247 item 2 run 2, bced337dc4) are BODY-SPECIFIC to the retired plain shuf object and do NOT anchor _xr/_xp; h1226's 640.30 / 640.19 / 629.75 are INVALID (bare-name body). Gate (a) is now the _xr body's own repeat within 2 %." | tee -a "$LOG"
for d in ./kernels kernels_h126/stage4 kernels_h126/const "$SCRATCH"/xp "$SCRATCH"/xr; do
    # ./kernels holds every ELF of the tree: list only this rung's objects + LUTs there
    echo "  $d: $(ls "$d" | grep -E '^gemv_q4_0_blk128shuf_(xp|xr)_gaudi2\.o$|^tpc_func_lut.*\.bin$' | tr '\n' ' ')" | tee -a "$LOG"
done
./gaudi-bringup smoke > "$OUT/h1247_smoke.$SUF.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1247_smoke.$SUF.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1247_smoke.$SUF.log" | head -1))" | tee -a "$LOG"

# run <label> <kernel-name> <kernel-path-dir>
run() {
    local label=$1 kname=$2 path=$3
    local log="$OUT/h1247_spmu_${label}.$SUF.log"
    local tsv="$OUT/h1247_arm_${label}.$SUF.tsv"
    local objname="${kname#ggml_}_gaudi2.o"
    local obj="$path/$objname"
    local md5 luts
    md5=$(md5sum "$obj" 2>/dev/null | awk '{print $1}')
    luts=$(md5sum "$path/tpc_func_lut.bin" "$path/tpc_func_lut32.bin" 2>/dev/null | awk '{printf "%s ", substr($1, 1, 8)}')
    env GAUDI_Q4X_NOSCHECK=1 \
        GGML_GAUDI_KERNEL_PATH="$path" \
        GAUDI_SPMU_STIM=q4x GAUDI_SPMU_Q4X_KERNEL="$kname" \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 \
        GAUDI_SPMU_RUNS=100 GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_WARMUP=3 \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    ARMS="$ARMS $label"
    OBJM[$label]="${md5:-NA}"
    # event | delta/launch | delta/cycle | med_us  (h1226's extraction)
    awk -F'|' '/^\[SPMU\] sweep *[0-9]+ *\|/ {
        gsub(/ /, "", $1); sub(/^\[SPMU\]sweep/, "", $1);
        gsub(/ /, "", $5); gsub(/ /, "", $6); gsub(/ /, "", $7);
        print $1 "\t" $5 "\t" $6 "\t" $7
    }' "$log" > "$tsv"
    # the batch medians: sweep ids 0, 6, 12, 18 carry one each; sweep 0 is the wall
    MEDS[$label]=$(awk -F'|' '/^\[SPMU\] sweep *[0-9]+ *\|/ {
        gsub(/ /, "", $1); sub(/^\[SPMU\]sweep/, "", $1); gsub(/ /, "", $7);
        if (($1 % 6) == 0) printf "%s ", $7
    }' "$log")
    WALL[$label]="${MEDS[$label]%% *}"
    local spot card stim fault=""
    spot=$(grep -aoE '\[SPMU q4x [^]]+\] spot-check (PASS|FAIL)' "$log" | head -1 | awk '{print $5}')
    card=$(grep -aoE 'hlthunk launcher: card "[^"]*"' "$log" | head -1)
    stim=$(grep -aoE 'q4x stimulus: .*' "$log" | head -1)
    grep -Eq "$FAULT_RE" "$log" && { fault=FAULT; FAULTS=$((FAULTS + 1)); }
    grep -aq 'MOCK launcher' "$log" && { fault=MOCK; FAULTS=$((FAULTS + 1)); }
    [ ! -s "$tsv" ] && { fault=NOSWEEP; FAULTS=$((FAULTS + 1)); }
    [ "$(wc -l < "$tsv")" != 24 ] && { fault=ROWS; FAULTS=$((FAULTS + 1)); }
    case "$card" in *'card "HL2'*) ;; *) [ -n "$card" ] || { fault=NOCARD; FAULTS=$((FAULTS + 1)); } ;; esac
    printf "%-8s obj=%s(%s) luts=[%s] spot=%-4s wall_us=%-8s batches=[%s] rows=%s rc=%s %s\n" \
        "$label" "${md5:-NA}" "$objname" "$luts" "${spot:--}" "${WALL[$label]:--}" "${MEDS[$label]}" \
        "$(wc -l < "$tsv")" "$rc" "$fault" | tee -a "$LOG"
    echo "         $card | $stim" | tee -a "$LOG"
}

within() {  # <label> <value> <reference> <pct> -> "delta% PASS|FAIL"
    awk -v v="$2" -v r="$3" -v p="${4:-2}" 'BEGIN {
        d = (v / r - 1.0) * 100.0; if (d < 0) d = -d;
        printf "%+.2f%% (vs %s) %s", d, r, (d <= p) ? "PASS" : "FAIL"
    }'
}

# ---- the anchors first: the `_xr` body reproduces its OWN wall, else stop ----
run prefix   ggml_gemv_q4_0_blk128shuf_xr ./kernels
run prefix_b ggml_gemv_q4_0_blk128shuf_xr ./kernels
run stage4   ggml_gemv_q4_0_blk128shuf_xr kernels_h126/stage4
echo "-- gate (a): the _xr 1-TPC wall reproduces within 2 % (prefix_b vs prefix); (a2) stage4 within 5 % of it --" | tee -a "$LOG"
# the verdict is matched with `case`: POSIX [ ] compares "*PASS" literally
# (the first card run of this script stopped on two PASSing anchors, h1247 r1)
GA_OK=0; GB_OK=0
GA="$(within own "${WALL[prefix_b]}" "${WALL[prefix]}" 2)"; GB="$(within stage4 "${WALL[stage4]}" "${WALL[prefix]}" 5)"
case "$GA" in *PASS) GA_OK=1 ;; esac
case "$GB" in *PASS) GB_OK=1 ;; esac
echo "(a) own-repeat ${WALL[prefix_b]} us vs ${WALL[prefix]} us: $GA" | tee -a "$LOG"
echo "(a2) stage4 ${WALL[stage4]} us vs prefix: $GB" | tee -a "$LOG"
if [ "$GA_OK" != 1 ] || [ "$GB_OK" != 1 ]; then
    echo "[h1247] STOP: anchor gate (a)/(a2) failed -- this build did not reproduce its own _xr wall or the substitution did not take; no xp arm run" | tee -a "$LOG"
    exit 5
fi

# ---- the fingerprint arms ----
run xp    ggml_gemv_q4_0_blk128shuf_xp "$SCRATCH/xp"
run const ggml_gemv_q4_0_blk128shuf_xr kernels_h126/const
run xr    ggml_gemv_q4_0_blk128shuf_xr "$SCRATCH/xr"
run xp_b  ggml_gemv_q4_0_blk128shuf_xp "$SCRATCH/xp"

echo "-- gate (b): the xp arm's wall <= the _xr prefix wall (trap: above that band = void) --" | tee -a "$LOG"
echo "(b) xp ${WALL[xp]} us: $(awk -v v="${WALL[xp]}" -v p="${WALL[prefix]}" 'BEGIN { printf "%s", (v + 0 > 0 && p + 0 > 0 && v <= p) ? "PASS" : "FAIL" }'); xp_b ${WALL[xp_b]} us: $(awk -v v="${WALL[xp_b]}" -v p="${WALL[prefix]}" 'BEGIN { printf "%s", (v + 0 > 0 && p + 0 > 0 && v <= p) ? "PASS" : "FAIL" }')" | tee -a "$LOG"

# matrix 1: event id x arm, delta/launch (delta/cycle in parens) -- h1226's form
{
    printf "ev"; for l in $ARMS; do printf "\t%s" "$l"; done; printf "\n"
    for e in $(seq 0 23); do
        printf "%2d" "$e"
        for l in $ARMS; do
            v=$(awk -F'\t' -v e="$e" '$1==e {printf "%s (%s)", $2, $3}' "$OUT/h1247_arm_$l.$SUF.tsv")
            printf "\t%s" "${v:-NA}"
        done
        printf "\n"
    done
} | tee -a "$LOG"

# matrix 2: per cycle, xp / pre-fix / const / xr + the ratios against const
# (h1226's per-cycle values for its own arms are joined for the drift check)
cat >> "$LOG" <<'EOF'

-- per cycle: id | h1226.shipped | pre-fix | h1226.const | const | h1226.shipped/const | pre-fix/const | xp/const | xr/const | xp/pre-fix --
EOF
{
    printf "%s\n" "ev\th1226_shipped\tprefix\th1226_const\tconst\tprefix_over_const\txp_over_const\txr_over_const\txp_over_prefix"
    while read -r e hs hc; do
        p=$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1247_arm_prefix.$SUF.tsv")
        c=$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1247_arm_const.$SUF.tsv")
        x=$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1247_arm_xp.$SUF.tsv")
        r=$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1247_arm_xr.$SUF.tsv")
        awk -v e="$e" -v hs="$hs" -v hc="$hc" -v p="$p" -v c="$c" -v x="$x" -v r="$r" 'BEGIN {
            function q(a, b) { return (b + 0 > 0) ? sprintf("%.2f", a / b) : "inf" }
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", e, hs, p, hc, c, q(p, c), q(x, c), q(r, c), q(x, p)
        }'
    done <<'EOF'
0 0.1140 0.0061
1 0.0000 0.0000
2 0.0000 0.0000
3 0.0000 0.0000
4 0.0273 0.0016
5 0.0898 0.0028
6 0.0000 0.0000
7 3.4135 3.8502
8 0.0000 0.0000
9 0.0000 0.0000
10 0.0000 0.0000
11 0.0309 0.0099
12 0.0000 0.0000
13 0.0000 0.0000
14 0.0000 0.0000
15 0.0001 0.0001
16 0.0312 0.0101
17 0.0214 0.0000
18 0.0215 0.0000
19 0.0000 0.0000
20 0.0000 0.0000
21 0.0000 0.0000
22 3.4825 3.6947
23 0.8010 0.9153
EOF
} | tee -a "$LOG"

echo "[h1247] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
