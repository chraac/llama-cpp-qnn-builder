#!/bin/bash
# h1240 item 1 -- the LM-head const twin at 24 TPCs (card, 0 model loads, one
# container; plans/h1240-other-bodies-scale-stall-handover.md item 1).
#
# The pre-registered question: does the per-block x_d scalar load cost >= 5 %
# of the q6_K LM-head launch on the 27B (K=5120, N=248320 = 970 items, 24
# TPCs = 41 items per chunk; 1.9 ms/token of a 61 ms token)? Carrier = the SPMU
# q6k fixture (GAUDI_SPMU_STIM=q6k), widened past one TPC by GAUDI_Q6K_PARTS /
# GAUDI_Q6K_MASK (in the build named by REV). The twin = the swap object
#   kernels_h1240/const/gemv_q6_k_lanes_gaudi2.o
# = the shipped body with `xs := 1.0f` (built card-free with the tree's command
# line and file name: 167 words / 71 cw -- the c0 loop is IDENTICAL -- / 23 VRF
# / 0 VLM; the block loop's x_d ld_g 1 -> 0), loaded under the SHIPPED file
# name through GGML_GAUDI_KERNEL_PATH set INSIDE the in-container command, in a
# single-object dir with both tpc_func_lut*.bin. Its md5 is pinned below (the
# run refuses any other object). The twin's output is WRONG BY DESIGN (price
# probe only: inexact, never a model). This driver builds nothing.
#
#   lanes24   ./kernels             the tree's object = the shipped body
#   const24   kernels_h1240/const   the twin (md5 pinned)
#              -> INTERLEAVED lanes24 const24 lanes24 const24 ... (H1240_ROUNDS, default 3)
#   lanes1 / const1                 the same pair at GAUDI_Q6K_PARTS=1 mask 0x1: the
#              hidden-regime control (h1226 at 1 TPC: const -1.6 %, activity not cost);
#              interleaved too; NOT the verdict
#   geom24 / geom1                  2-launch trace arms (GGML_GAUDI_Q8_TRACE=1, no sweep):
#              the launcher's own `built N chunk(s)` line proves the 24 / 1 partitions
#              the labels claim (the fixture prints what it ASKED for)
#
# Every timed arm: GAUDI_SPMU_RUNS=20 GAUDI_SPMU_WARMUP=5 GAUDI_SPMU_SWEEP=24
# (4 batches of 6 event ids, each batch 5 warm + 20 timed launches; the wall =
# the sweep-0 batch's median launch us, h1226's convention, the four batch
# medians printed beside it). The 1-TPC pair runs all 970 items on one TPC
# (~45 ms/launch expected): ~5 s of device time per process; every process
# stages a 1.27 GB weight plane (~5 s host).
#
# Verdict (pre-registered; printed with the arithmetic, nothing else decides):
#   delta = (median_lanes24 - median_const24) / median_lanes24
#   delta >= 5 %  -> PROCEED (item 2: the C-form port)
#   delta <  5 %  -> CLOSE (not this body's mechanism)
# median = the median over the rounds of each process's sweep-0 median.
#
# Nothing is overwritten: an existing h1240_lmhead*.<rev>.* file stops the run;
# H1240_TAG=<tag> makes a fresh, separately named set.
#
# Usage (inside the device container):   bash h1240_lmhead.sh REV
#   REV            the prefix build_rev.txt must start with (the knobs must be in that build)
#   H1240_ROUNDS   rounds per pair (default 3)      H1240_TAG  a fresh log set
set -u
[ -d /mnt/build_gaudi ] || { echo "h1240_lmhead: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV_WANT="${1:-}"
[ -n "$REV_WANT" ] || {
    echo "usage: h1240_lmhead.sh REV   (build_rev.txt must start with REV; env: H1240_ROUNDS=3 H1240_TAG=)" >&2
    exit 1
}
case "$REV_WANT" in *[!0-9a-fA-F]*|'') echo "h1240_lmhead: REV must be a hex prefix (got '$REV_WANT')" >&2; exit 1 ;; esac
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$REV_WANT"*) ;;
    *) echo "h1240_lmhead: build_rev.txt is '$REV', not a '$REV_WANT' prefix -- refuse (the GAUDI_Q6K_PARTS/MASK knobs must be in this build)" >&2
       exit 1 ;;
esac
ROUNDS="${H1240_ROUNDS:-3}"
case "$ROUNDS" in *[!0-9]*|'') echo "h1240_lmhead: H1240_ROUNDS must be a positive integer (got '$ROUNDS')" >&2; exit 1 ;; esac
[ "$ROUNDS" -ge 1 ] || { echo "h1240_lmhead: H1240_ROUNDS must be >= 1" >&2; exit 1; }

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
TAG="${H1240_TAG:-}"
SUF="$REV"; [ -n "$TAG" ] && SUF="$TAG.$REV"
LOG="$OUT/h1240_lmhead_summary.$SUF.log"
for f in "$OUT"/h1240_lmhead_*."$SUF".*; do
    [ -e "$f" ] && { echo "h1240_lmhead: $f exists -- nothing is overwritten; set H1240_TAG for a fresh set" >&2; exit 4; }
done
: > "$LOG"

# ---- the swap object: pinned, present, beside both LUT blobs ----
CONST=/mnt/build_gaudi/kernels_h1240/const
CONST_MD5_PIN=cf97f23abd204c71130d856f3200ae21    # the twin, build_check/h1240/build_const.sh (tpc-clang 2.7.33, tree command line + file name)
TREE_MD5_SEEN=2b4ebe00438e212ee3d727c68bf23a32     # ./kernels' object at dev 68a99fab73 (logged, not gated: the tree's object IS the lanes arm)
OBJ=gemv_q6_k_lanes_gaudi2.o
[ -f "$CONST/$OBJ" ] || { echo "h1240_lmhead: staged twin missing: $CONST/$OBJ" >&2; exit 1; }
CM="$(md5sum "$CONST/$OBJ" | awk '{print $1}')"
[ "$CM" = "$CONST_MD5_PIN" ] || {
    echo "h1240_lmhead: staged twin md5 $CM != pinned $CONST_MD5_PIN -- refuse (re-stage kernels_h1240/const from build_check/h1240)" >&2
    exit 1
}
for l in tpc_func_lut.bin tpc_func_lut32.bin; do
    [ -f "$CONST/$l" ] || { echo "h1240_lmhead: $CONST/$l missing (the kernel loads its LUTs per file from GGML_GAUDI_KERNEL_PATH)" >&2; exit 1; }
done
[ -f "./kernels/$OBJ" ] || { echo "h1240_lmhead: ./kernels/$OBJ missing (the tree's object)" >&2; exit 1; }
TM="$(md5sum "./kernels/$OBJ" | awk '{print $1}')"
[ "$CM" != "$TM" ] || { echo "h1240_lmhead: the staged twin md5 equals the tree object's -- the swap would be vacuous; refuse" >&2; exit 1; }

FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|\[SPMU FAIL\]|kernel ELF not found|\] FAIL\]'
FAULTS=0
N=0
ARMS=""
declare -A WALL MEDS OBJM GEOM GEOMD
declare -a L24 C24 L1 C1   # the rounds' sweep-0 walls (indexed: one entry per round)

echo "== h1240 item 1 -- LM-head const twin vs the shipped q6_k body, K=5120 N=248320, 24 TPCs (lanes24 / const24) + the 1-TPC control, rev=$REV tag=${TAG:-none} rounds=$ROUNDS ==" | tee -a "$LOG"
echo "pre-registered: (median_lanes24 - median_const24) / median_lanes24 >= 5 % -> PROCEED (item 2); < 5 % -> CLOSE" | tee -a "$LOG"
echo "swap object: $CONST/$OBJ md5=$CM (pinned $CONST_MD5_PIN); tree object: ./kernels/$OBJ md5=$TM (seen $TREE_MD5_SEEN at 68a99fab73)" | tee -a "$LOG"
for d in ./kernels "$CONST"; do
    echo "  $d: $(ls "$d" | grep -E '^(gemv_q6_k_lanes_gaudi2\.o|tpc_func_lut.*\.bin)$' | tr '\n' ' ')" | tee -a "$LOG"
done
./gaudi-bringup smoke > "$OUT/h1240_lmhead_smoke.$SUF.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1240_lmhead_smoke.$SUF.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1240_lmhead_smoke.$SUF.log" | head -1))" | tee -a "$LOG"

# run <label> <kernel-path-dir> <parts> <mask> <runs> <warm> <sweep|empty> <trace|empty>
run() {
    local label=$1 path=$2 parts=$3 mask=$4 runs=$5 warm=$6 sweep=$7 trace=$8
    local log="$OUT/h1240_lmhead_${label}.$SUF.log"
    local tsv="$OUT/h1240_lmhead_arm_${label}.$SUF.tsv"
    local md5 luts rc sanity card stim reg built fault=""
    md5=$(md5sum "$path/$OBJ" 2>/dev/null | awk '{print $1}')
    luts=$(md5sum "$path/tpc_func_lut.bin" "$path/tpc_func_lut32.bin" 2>/dev/null | awk '{printf "%s ", substr($1, 1, 8)}')
    # the kernel path and every knob are set HERE, inside the in-container command
    env GAUDI_SPMU_STIM=q6k GAUDI_SPMU_Q6K_BODY=lanes \
        GAUDI_Q6K_K=5120 GAUDI_Q6K_N=248320 GAUDI_Q6K_PARTS="$parts" GAUDI_Q6K_MASK="$mask" \
        GAUDI_SPMU_RUNS="$runs" GAUDI_SPMU_WARMUP="$warm" GAUDI_SPMU_SWEEP="$sweep" \
        GGML_GAUDI_Q8_TRACE="$trace" \
        GGML_GAUDI_KERNEL_PATH="$path" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    rc=$?
    N=$((N + 1))
    ARMS="$ARMS $label"
    OBJM[$label]="${md5:-NA}"
    if [ -n "$sweep" ]; then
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
    else
        : > "$tsv"
        WALL[$label]=""
        MEDS[$label]=""
    fi
    sanity=$(grep -aoE '\[SPMU q6k (PASS|FAIL)\] sanity' "$log" | head -1 | awk '{print $3}' | tr -d ']')
    card=$(grep -aoE 'hlthunk launcher: card "[^"]*"' "$log" | head -1)
    stim=$(grep -aoE 'q6k stimulus: .*' "$log" | head -1)
    reg=$(grep -aoE '\[SPMU\] reg_idx .*' "$log" | head -1)
    built=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$log" | awk '{print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}')
    distinct=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$log" | awk '{print $2}' | sort -nu | tr '\n' ' ')
    GEOM[$label]="${built:-none}"
    GEOMD[$label]="${distinct:-none}"
    grep -Eq "$FAULT_RE" "$log" && { fault=FAULT; FAULTS=$((FAULTS + 1)); }
    grep -aq 'MOCK launcher' "$log" && { fault=MOCK; FAULTS=$((FAULTS + 1)); }
    [ "${sanity:-}" != PASS ] && { fault=SANITY; FAULTS=$((FAULTS + 1)); }
    if [ -n "$sweep" ]; then
        [ ! -s "$tsv" ] && { fault=NOSWEEP; FAULTS=$((FAULTS + 1)); }
        [ "$(wc -l < "$tsv")" != 24 ] && { fault=ROWS; FAULTS=$((FAULTS + 1)); }
    fi
    case "$card" in *'card "HL2'*) ;; *) [ -n "$card" ] || { fault=NOCARD; FAULTS=$((FAULTS + 1)); } ;; esac
    printf "%-10s obj=%s luts=[%s] sanity=%-4s wall_us=%-9s batches=[%s] rows=%s geom=%s rc=%s %s\n" \
        "$label" "${md5:-NA}" "$luts" "${sanity:--}" "${WALL[$label]:--}" "${MEDS[$label]}" \
        "$(wc -l < "$tsv")" "${GEOM[$label]}" "$rc" "$fault" | tee -a "$LOG"
    echo "           $card | $stim | $reg" | tee -a "$LOG"
}

median_of() {  # the median of the numeric args (empty / NA arguments are dropped)
    printf "%s\n" "$@" | awk 'NF && $1 != "NA"' | sort -g | awk '{ a[NR] = $1 } END {
        if (NR == 0) { print "NA"; exit }
        printf "%s", (NR % 2) ? a[(NR + 1) / 2] : sprintf("%.3f", (a[NR / 2] + a[NR / 2 + 1]) / 2.0) }'
}

# ---- geometry first: the launcher's own chunk count at each regime ----
echo "-- geometry: GGML_GAUDI_Q8_TRACE=1, 2 launches each (walls unused) --" | tee -a "$LOG"
run geom24 ./kernels          24 0xF 2 1 "" 1
run geom1  ./kernels           1 0x1 2 1 "" 1
GEOM_OK=0
[ "${GEOMD[geom24]}" = "24 " ] && GEOM_OK=$((GEOM_OK + 1))
[ "${GEOMD[geom1]}" = "1 " ] && GEOM_OK=$((GEOM_OK + 1))
echo "(g) geom24 built [${GEOM[geom24]:-none}] geom1 built [${GEOM[geom1]:-none}] -> the DISTINCT chunk count must be 24 / 1: $([ "$GEOM_OK" = 2 ] && echo PASS || echo "NOT PROVEN (no trace line on this submit path, or a count that differs)")" | tee -a "$LOG"
if [ "${GEOMD[geom24]}" != none ] && [ "$GEOM_OK" != 2 ]; then
    echo "[h1240_lmhead] STOP: the launcher did not build the partitions the arms claim -- the price would be mis-attributed" | tee -a "$LOG"
    exit 5
fi

# ---- the timed pairs, interleaved ----
for r in $(seq 1 "$ROUNDS"); do
    run "lanes24_r$r" ./kernels 24 0xF 20 5 24 ""
    run "const24_r$r" "$CONST"  24 0xF 20 5 24 ""
done
for r in $(seq 1 "$ROUNDS"); do
    run "lanes1_r$r" ./kernels 1 0x1 20 5 24 ""
    run "const1_r$r" "$CONST"  1 0x1 20 5 24 ""
done
L24=(); C24=(); L1=(); C1=()
for r in $(seq 1 "$ROUNDS"); do
    L24+=("${WALL[lanes24_r$r]}"); C24+=("${WALL[const24_r$r]}")
    L1+=("${WALL[lanes1_r$r]}");  C1+=("${WALL[const1_r$r]}")
done
ML="$(median_of "${L24[@]}")"; MC="$(median_of "${C24[@]}")"
ML1="$(median_of "${L1[@]}")";  MC1="$(median_of "${C1[@]}")"

# ---- the verdict (pre-registered) ----
echo "-- verdict: (median_lanes24 - median_const24) / median_lanes24, sweep-0 medians per round --" | tee -a "$LOG"
echo "lanes24 walls us: ${L24[*]} -> median $ML" | tee -a "$LOG"
echo "const24 walls us: ${C24[*]} -> median $MC" | tee -a "$LOG"
DELTA="$(awk -v l="$ML" -v c="$MC" 'BEGIN { if (l + 0 <= 0) { printf "NA"; exit } printf "%+.3f", (l - c) / l * 100.0 }')"
VERDICT="$(awk -v d="$DELTA" 'BEGIN { if (d == "NA") { print "NO DATA"; exit } print (d + 0 >= 5.0) ? "PROCEED (item 2)" : "CLOSE" }')"
echo "(v) 24 TPCs: ($ML - $MC) / $ML = $DELTA %  ->  >= 5 % PROCEED (item 2) | < 5 % CLOSE  ==> $VERDICT" | tee -a "$LOG"
DELTA1="$(awk -v l="$ML1" -v c="$MC1" 'BEGIN { if (l + 0 <= 0) { printf "NA"; exit } printf "%+.3f", (l - c) / l * 100.0 }')"
echo "(c) 1 TPC control (the hidden regime, h1226: const -1.6 %; NOT the verdict): lanes1 $ML1 us [${L1[*]}] const1 $MC1 us [${C1[*]}] -> $DELTA1 %" | tee -a "$LOG"
if [ "$FAULTS" != 0 ]; then
    echo "[h1240_lmhead] NOTE: $FAULTS faulted arm process(es) above -- read the verdict under that flag" | tee -a "$LOG"
fi

# ---- per cycle: event id x arm (the median over rounds of delta/cycle) ----
{
    printf "ev\tlanes24\tconst24\tlanes24/const24\tlanes1\tconst1\tlanes1/const1\n"
    for e in $(seq 0 23); do
        a=(); b=(); c=(); d=()
        for r in $(seq 1 "$ROUNDS"); do
            a+=("$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1240_lmhead_arm_lanes24_r$r.$SUF.tsv")")
            b+=("$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1240_lmhead_arm_const24_r$r.$SUF.tsv")")
            c+=("$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1240_lmhead_arm_lanes1_r$r.$SUF.tsv")")
            d+=("$(awk -F'\t' -v e="$e" '$1==e {print $3}' "$OUT/h1240_lmhead_arm_const1_r$r.$SUF.tsv")")
        done
        ma="$(median_of "${a[@]}")"; mb="$(median_of "${b[@]}")"
        mc="$(median_of "${c[@]}")"; md="$(median_of "${d[@]}")"
        # no awk function definition: mawk rejects one inside BEGIN (the builder image is mawk)
        awk -v e="$e" -v a="$ma" -v b="$mb" -v c="$mc" -v d="$md" 'BEGIN {
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", e, a, b,
                   (b + 0 > 0) ? sprintf("%.2f", a / b) : "inf", c, d,
                   (d + 0 > 0) ? sprintf("%.2f", c / d) : "inf" }'
    done
} | tee -a "$LOG"

echo "[h1240_lmhead] DONE arms=$N faults=$FAULTS verdict=$VERDICT (24 TPCs: $DELTA %)" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
