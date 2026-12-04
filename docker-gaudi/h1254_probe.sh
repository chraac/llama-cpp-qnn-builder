#!/bin/bash
# h1254 item 2 -- the reader-only Q6_K C body vs the shipped body, model-free,
# on the LM head's production shape (K=5120, N=248320 = 970 row blocks, 24 TPCs
# = 41 items per chunk). 0 model loads; the carrier is the SPMU q6k fixture
# (GAUDI_SPMU_STIM=q6k) widened past one TPC by GAUDI_Q6K_PARTS / _MASK.
#
# The C body is a REGISTERED ELF (gemv_q6_k_lanes_c) selected by the fixture's
# body alias, which is the PREFIXED kernel name on purpose (the pre-h1258 SPMU
# body-knob trap: a bare name silently launches a different body). The arm's
# launch-trace census prints what actually launched; a swap that falls back to
# the shipped body is an APPARATUS failure, not a close.
#
# Arms (interleaved, H1254_ROUNDS=3):
#   lanes24 / c24   24 TPCs (PARTS=24 MASK=0xF), RUNS=20 WARMUP=5 SWEEP=24
#   lanes1 / c1     1 TPC  (PARTS=1  MASK=0x1), the hidden-regime control
#   dump24 / dump1  shipped + C at both regimes with GAUDI_Q6K_DUMP: raw f32
#                   output files, `cmp`ed -> the bit-exact gate
#   census24 / census1  trace-only arms (GGML_GAUDI_Q8_TRACE=1) that name the
#                   launched kernel and the launcher's own chunk count
#
# Pre-registered verdict (nothing else decides):
#   delta = (median_lanes24 - median_c24) / median_lanes24
#   delta >= 4.5 % AND both dumps bit-exact AND every census names its body
#       -> SHIP (the C body replaces the q6_K launch, decode-only; the 27B A/B
#          is the NEXT round's slot-1 item, not run here)
#   otherwise -> CLOSE with the number.
#
# Usage (inside the device container):   bash h1254_probe.sh REV
#   REV            the prefix build_rev.txt must start with (the ELF must be in that build)
#   H1254_ROUNDS   timed rounds per pair (default 3)   H1254_TAG  a fresh log set
set -u
[ -d /mnt/build_gaudi ] || { echo "h1254_probe: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV_WANT="${1:-}"
[ -n "$REV_WANT" ] || {
    echo "usage: h1254_probe.sh REV   (build_rev.txt must start with REV; env: H1254_ROUNDS=3 H1254_TAG=)" >&2
    exit 1
}
case "$REV_WANT" in *[!0-9a-fA-F]*|'') echo "h1254_probe: REV must be a hex prefix (got '$REV_WANT')" >&2; exit 1 ;; esac
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$REV_WANT"*) ;;
    *) echo "h1254_probe: build_rev.txt is '$REV', not a '$REV_WANT' prefix -- refuse (the C ELF must be in this build)" >&2
       exit 1 ;;
esac
ROUNDS="${H1254_ROUNDS:-3}"
case "$ROUNDS" in *[!0-9]*|'') echo "h1254_probe: H1254_ROUNDS must be a positive integer (got '$ROUNDS')" >&2; exit 1 ;; esac
[ "$ROUNDS" -ge 1 ] || { echo "h1254_probe: H1254_ROUNDS must be >= 1" >&2; exit 1; }

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
TAG="${H1254_TAG:-}"
SUF="$REV"; [ -n "$TAG" ] && SUF="$TAG.$REV"
LOG="$OUT/h1254_probe_summary.$SUF.log"
for f in "$OUT"/h1254_probe_*."$SUF".*; do
    [ -e "$f" ] && { echo "h1254_probe: $f exists -- nothing is overwritten; set H1254_TAG for a fresh set" >&2; exit 4; }
done
: > "$LOG"

OBJ_S=gemv_q6_k_lanes_gaudi2.o
OBJ_C=gemv_q6_k_lanes_c_gaudi2.o
for o in "$OBJ_S" "$OBJ_C"; do
    [ -f "./kernels/$o" ] || { echo "h1254_probe: ./kernels/$o missing (the ELF must be built and staged)" >&2; exit 1; }
done
MD5_S="$(md5sum "./kernels/$OBJ_S" | awk '{print $1}')"
MD5_C="$(md5sum "./kernels/$OBJ_C" | awk '{print $1}')"
[ "$MD5_S" != "$MD5_C" ] || { echo "h1254_probe: the shipped and C object md5s are equal -- the swap would be vacuous; refuse" >&2; exit 1; }

ALIAS_S=lanes
ALIAS_C=ggml_gemv_q6_k_lanes_c
NAME_S=ggml_gemv_q6_k_lanes
NAME_C=ggml_gemv_q6_k_lanes_c

FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|\[SPMU FAIL\]|kernel ELF not found|\] FAIL\]'
FAULTS=0
N=0
ARMS=""
declare -A WALL MEDS OBJM GEOM GEOMD CENS
declare -a L24 C24 L1 C1

echo "== h1254 item 2 -- the reader-only q6_K C body vs the shipped body, K=5120 N=248320, 24 TPCs + the 1-TPC control, rev=$REV tag=${TAG:-none} rounds=$ROUNDS ==" | tee -a "$LOG"
echo "pre-registered: delta=(median_lanes24-median_c24)/median_lanes24 >= 4.5 % AND both dumps bit-exact AND the census names its body -> SHIP; else CLOSE" | tee -a "$LOG"
echo "shipped ./kernels/$OBJ_S md5=$MD5_S | C ./kernels/$OBJ_C md5=$MD5_C" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1254_probe_smoke.$SUF.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1254_probe_smoke.$SUF.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1254_probe_smoke.$SUF.log" | head -1))" | tee -a "$LOG"

# run <label> <body-alias> <parts> <mask> <runs> <warm> <sweep|empty> <trace|empty> <dump|empty>
run() {
    local label=$1 alias=$2 parts=$3 mask=$4 runs=$5 warm=$6 sweep=$7 trace=$8 dump=$9
    local log="$OUT/h1254_probe_${label}.$SUF.log"
    local tsv="$OUT/h1254_probe_arm_${label}.$SUF.tsv"
    local rc fault="" meds wall sanity card stim built distinct launched md5 luts
    local dump_args=()
    [ -n "$dump" ] && dump_args=(GAUDI_Q6K_DUMP="$dump")
    env GAUDI_SPMU_STIM=q6k GAUDI_SPMU_Q6K_BODY="$alias" \
        GAUDI_Q6K_K=5120 GAUDI_Q6K_N=248320 GAUDI_Q6K_PARTS="$parts" GAUDI_Q6K_MASK="$mask" \
        GAUDI_SPMU_RUNS="$runs" GAUDI_SPMU_WARMUP="$warm" GAUDI_SPMU_SWEEP="$sweep" \
        GGML_GAUDI_Q8_TRACE="$trace" "${dump_args[@]}" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    rc=$?
    N=$((N + 1))
    ARMS="$ARMS $label"
    if [ -n "$sweep" ]; then
        awk -F'|' '/^\[SPMU\] sweep *[0-9]+ *\|/ {
            gsub(/ /, "", $1); sub(/^\[SPMU\]sweep/, "", $1);
            gsub(/ /, "", $5); gsub(/ /, "", $6); gsub(/ /, "", $7);
            print $1 "\t" $5 "\t" $6 "\t" $7
        }' "$log" > "$tsv"
        meds=$(awk -F'|' '/^\[SPMU\] sweep *[0-9]+ *\|/ {
            gsub(/ /, "", $1); sub(/^\[SPMU\]sweep/, "", $1); gsub(/ /, "", $7);
            if (($1 % 6) == 0) printf "%s ", $7
        }' "$log")
        wall="${meds%% *}"
    else
        : > "$tsv"
        wall=""
        meds=""
    fi
    WALL[$label]="$wall"
    MEDS[$label]="$meds"
    sanity=$(grep -aoE '\[SPMU q6k (PASS|FAIL)\] sanity' "$log" | head -1 | awk '{print $3}' | tr -d ']')
    card=$(grep -aoE 'hlthunk launcher: card "[^"]*"' "$log" | head -1)
    stim=$(grep -aoE 'q6k stimulus: .*' "$log" | head -1)
    built=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$log" | awk '{print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}')
    distinct=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$log" | awk '{print $2}' | sort -nu | tr '\n' ' ')
    # the launched-kernel census: the loader's own trace line, not the request
    launched=$(grep -aoE 'launch trace: [A-Za-z0-9_]+ entry' "$log" | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')
    CENS[$label]="$launched"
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
    printf "%-11s alias=%-24s sanity=%-4s wall_us=%-9s batches=[%s] rows=%s geom=%s rc=%s %s\n" \
        "$label" "$alias" "${sanity:--}" "${WALL[$label]:--}" "${MEDS[$label]}" \
        "$(wc -l < "$tsv")" "${GEOM[$label]}" "$rc" "$fault" | tee -a "$LOG"
    echo "            $card | $stim" | tee -a "$LOG"
    echo "            launched: ${launched:-none}" | tee -a "$LOG"
}

median_of() {
    printf "%s\n" "$@" | awk 'NF && $1 != "NA"' | sort -g | awk '{ a[NR] = $1 } END {
        if (NR == 0) { print "NA"; exit }
        printf "%s", (NR % 2) ? a[(NR + 1) / 2] : sprintf("%.3f", (a[NR / 2] + a[NR / 2 + 1]) / 2.0) }'
}

# ---- geometry + census first: the launcher must build the partitions and the
#      loader must name the body the arm asked for ----
echo "-- geometry/census: GGML_GAUDI_Q8_TRACE=1, 2 launches each (walls unused) --" | tee -a "$LOG"
run census24_s "$ALIAS_S" 24 0xF 2 1 "" 1 ""
run census24_c "$ALIAS_C" 24 0xF 2 1 "" 1 ""
run census1_s  "$ALIAS_S" 1  0x1 2 1 "" 1 ""
run census1_c  "$ALIAS_C" 1  0x1 2 1 "" 1 ""
CENS_OK=0
CENS_WHY=""
check_cens() { # label expected-name
    local lab=$1 want=$2 got="${CENS[$1]:-}"
    if [ -z "$got" ]; then
        CENS_WHY="$CENS_WHY $lab=NO-TRACE-LINE"; return 1
    fi
    # exactly one kernel name and it is the expected one
    if echo "$got" | grep -q "$want" && ! echo "$got" | grep -qvE "^ *[0-9]+ $want( |\$)"; then
        return 0
    fi
    CENS_WHY="$CENS_WHY $lab=[$got] want=$want"; return 1
}
check_cens census24_s "$NAME_S" && CENS_OK=$((CENS_OK + 1))
check_cens census24_c "$NAME_C" && CENS_OK=$((CENS_OK + 1))
check_cens census1_s  "$NAME_S" && CENS_OK=$((CENS_OK + 1))
check_cens census1_c  "$NAME_C" && CENS_OK=$((CENS_OK + 1))
GEOM_OK=0
[ "${GEOMD[census24_s]}" = "24 " ] && GEOM_OK=$((GEOM_OK + 1))
[ "${GEOMD[census24_c]}" = "24 " ] && GEOM_OK=$((GEOM_OK + 1))
[ "${GEOMD[census1_s]}"  = "1 "  ] && GEOM_OK=$((GEOM_OK + 1))
[ "${GEOMD[census1_c]}"  = "1 "  ] && GEOM_OK=$((GEOM_OK + 1))
echo "(g) chunk counts: 24: s=[${GEOMD[census24_s]}] c=[${GEOMD[census24_c]}]  1: s=[${GEOMD[census1_s]}] c=[${GEOMD[census1_c]}] -> $GEOM_OK/4 exact" | tee -a "$LOG"
echo "(c) launched bodies: $CENS_OK/4 named as requested${CENS_WHY:+ -- MISMATCH:$CENS_WHY}" | tee -a "$LOG"
if [ "$GEOM_OK" != 4 ] || [ "$CENS_OK" != 4 ]; then
    echo "[h1254_probe] STOP: the launch census/geometry did not name the bodies the arms claim -- the price would be mis-attributed" | tee -a "$LOG"
    exit 5
fi

# ---- the bit-exact dump, both regimes ----
echo "-- dump: shipped vs C raw f32 output, 24 TPCs and 1 TPC --" | tee -a "$LOG"
DUMP24_S="$OUT/h1254_probe_dump24_s.$SUF.bin"
DUMP24_C="$OUT/h1254_probe_dump24_c.$SUF.bin"
DUMP1_S="$OUT/h1254_probe_dump1_s.$SUF.bin"
DUMP1_C="$OUT/h1254_probe_dump1_c.$SUF.bin"
run dump24_s "$ALIAS_S" 24 0xF 1 0 "" "" "$DUMP24_S"
run dump24_c "$ALIAS_C" 24 0xF 1 0 "" "" "$DUMP24_C"
run dump1_s  "$ALIAS_S" 1  0x1 1 0 "" "" "$DUMP1_S"
run dump1_c  "$ALIAS_C" 1  0x1 1 0 "" "" "$DUMP1_C"
DUMP_OK=0
dump_cmp() { # label a b
    local lab=$1 a=$2 b=$3
    if [ ! -s "$a" ] || [ ! -s "$b" ]; then
        echo "  $lab: MISSING dump ($a $( [ -e "$a" ] && echo size=$(wc -c < "$a") || echo absent ), $b $( [ -e "$b" ] && echo size=$(wc -c < "$b") || echo absent ))" | tee -a "$LOG"
        return 1
    fi
    local sa sb
    sa=$(wc -c < "$a"); sb=$(wc -c < "$b")
    if [ "$sa" != "$sb" ]; then
        echo "  $lab: SIZE MISMATCH ($sa vs $sb)" | tee -a "$LOG"; return 1
    fi
    if cmp -s "$a" "$b"; then
        echo "  $lab: BIT-EXACT ($sa B, $((sa / 4)) floats)" | tee -a "$LOG"; return 0
    fi
    echo "  $lab: DIFFER ($sa B) first: $(cmp "$a" "$b" 2>&1 | head -1)" | tee -a "$LOG"; return 1
}
dump_cmp dump24 "$DUMP24_S" "$DUMP24_C" && DUMP_OK=$((DUMP_OK + 1))
dump_cmp dump1  "$DUMP1_S"  "$DUMP1_C"  && DUMP_OK=$((DUMP_OK + 1))
echo "(d) dump: $DUMP_OK/2 bit-exact" | tee -a "$LOG"

# ---- the timed pairs, interleaved ----
for r in $(seq 1 "$ROUNDS"); do
    run "lanes24_r$r" "$ALIAS_S" 24 0xF 20 5 24 "" ""
    run "c24_r$r"     "$ALIAS_C" 24 0xF 20 5 24 "" ""
done
for r in $(seq 1 "$ROUNDS"); do
    run "lanes1_r$r" "$ALIAS_S" 1 0x1 20 5 24 "" ""
    run "c1_r$r"     "$ALIAS_C" 1 0x1 20 5 24 "" ""
done
L24=(); C24=(); L1=(); C1=()
for r in $(seq 1 "$ROUNDS"); do
    L24+=("${WALL[lanes24_r$r]}"); C24+=("${WALL[c24_r$r]}")
    L1+=("${WALL[lanes1_r$r]}");  C1+=("${WALL[c1_r$r]}")
done
ML="$(median_of "${L24[@]}")";  MC="$(median_of "${C24[@]}")"
ML1="$(median_of "${L1[@]}")";  MC1="$(median_of "${C1[@]}")"

echo "-- verdict: (median_lanes24 - median_c24) / median_lanes24, sweep-0 medians per round --" | tee -a "$LOG"
echo "lanes24 walls us: ${L24[*]} -> median $ML" | tee -a "$LOG"
echo "c24 walls us:     ${C24[*]} -> median $MC" | tee -a "$LOG"
DELTA="$(awk -v l="$ML" -v c="$MC" 'BEGIN { if (l + 0 <= 0) { printf "NA"; exit } printf "%+.3f", (l - c) / l * 100.0 }')"
ABS_US="$(awk -v l="$ML" -v c="$MC" 'BEGIN { if (l + 0 <= 0) { printf "NA"; exit } printf "%+.3f", l - c }')"
echo "(v) 24 TPCs: ($ML - $MC) / $ML = $DELTA % ($ABS_US us off $ML)  ->  >= 4.5 % (and dumps+census) SHIP | else CLOSE" | tee -a "$LOG"
DELTA1="$(awk -v l="$ML1" -v c="$MC1" 'BEGIN { if (l + 0 <= 0) { printf "NA"; exit } printf "%+.3f", (l - c) / l * 100.0 }')"
echo "(c) 1 TPC control: lanes1 $ML1 us [${L1[*]}] c1 $MC1 us [${C1[*]}] -> $DELTA1 %" | tee -a "$LOG"

VERDICT="$(awk -v d="$DELTA" 'BEGIN { if (d == "NA") { print "NO DATA"; exit } print (d + 0 >= 4.5) ? "SHIP" : "CLOSE" }')"
if [ "$VERDICT" = SHIP ] && { [ "$DUMP_OK" != 2 ] || [ "$GEOM_OK" != 4 ] || [ "$CENS_OK" != 4 ] || [ "$FAULTS" != 0 ]; }; then
    VERDICT="APPARATUS"
fi
if [ "$FAULTS" != 0 ]; then
    echo "[h1254_probe] NOTE: $FAULTS faulted arm process(es) above -- read the verdict under that flag" | tee -a "$LOG"
fi

echo "[h1254_probe] DONE arms=$N faults=$FAULTS dumps=$DUMP_OK/2 census=$CENS_OK/4 geom=$GEOM_OK/4 verdict=$VERDICT (24 TPCs: $DELTA %, $ABS_US us; 1 TPC: $DELTA1 %; md5 s=$MD5_S c=$MD5_C)" | tee -a "$LOG"
case "$VERDICT" in
    SHIP)  exit 0 ;;
    CLOSE) exit 3 ;;
    *)     exit 2 ;;
esac
