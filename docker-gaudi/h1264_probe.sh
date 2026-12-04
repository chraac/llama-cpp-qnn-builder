#!/bin/bash
# h1264 item 1 -- the q8_0 scale-load route, model-free: the shipped Q8_0 decode
# GEMV vs its const-x twin (xs = 1.0, no x_d load), at the gate/up pair's shape
# (K=2048, N=8192) widened to 16 partitions. 0 model loads; the carrier is the
# SPMU q8 fixture (GAUDI_SPMU_STIM=q8) widened by GAUDI_Q8_PARTS / _MASK
# (the h1240 q6_K form). GAUDI_Q8_CONST=1 selects the const body.
#
# The const body is a REGISTERED ELF (gemv_q8_0_lanes_const) selected by the
# fixture's own body alias (the PREFIXED kernel name), never by GAUDI_Q8_KERNEL
# (the fixture refuses that knob). The launch-trace census prints what actually
# launched; a swap that falls back to the shipped body is an APPARATUS failure,
# not a close.
#
# Arms (interleaved, H1264_ROUNDS=3):
#   shipped_rN / const_rN   PARTS=16 MASK=0xF, RUNS=20 WARMUP=5 (the pair)
#   census_s / census_c     trace-only arms (GGML_GAUDI_Q8_TRACE=1) that name
#                           the launched kernel and the launcher's chunk count
#
# Pre-registered verdict (nothing else decides):
#   recovery = (median_shipped - median_const) / median_shipped * 100
#   recovery >= 5.0 % AND every census names its body AND md5s differ
#       -> PASS (the C form is worth building; item 2 is the campaign's next step)
#   otherwise -> CLOSE with the number; no C form, no 1B A/B.
#
# Usage (inside the device container):   bash h1264_probe.sh REV
#   REV            the prefix build_rev.txt must start with (the const ELF must be in it)
#   H1264_ROUNDS   timed rounds per arm (default 3)   H1264_TAG  a fresh log set
set -u
[ -d /mnt/build_gaudi ] || { echo "h1264_probe: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV_WANT="${1:-}"
[ -n "$REV_WANT" ] || {
    echo "usage: h1264_probe.sh REV   (build_rev.txt must start with REV; env: H1264_ROUNDS=3 H1264_TAG=)" >&2
    exit 1
}
case "$REV_WANT" in *[!0-9a-fA-F]*|'') echo "h1264_probe: REV must be a hex prefix (got '$REV_WANT')" >&2; exit 1 ;; esac
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$REV_WANT"*) ;;
    *) echo "h1264_probe: build_rev.txt is '$REV', not a '$REV_WANT' prefix -- refuse (the const ELF must be in this build)" >&2
       exit 1 ;;
esac
ROUNDS="${H1264_ROUNDS:-3}"
case "$ROUNDS" in *[!0-9]*|'') echo "h1264_probe: H1264_ROUNDS must be a positive integer (got '$ROUNDS')" >&2; exit 1 ;; esac
[ "$ROUNDS" -ge 1 ] || { echo "h1264_probe: H1264_ROUNDS must be >= 1" >&2; exit 1; }

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
TAG="${H1264_TAG:-}"
SUF="$REV"; [ -n "$TAG" ] && SUF="$TAG.$REV"
LOG="$OUT/h1264_probe_summary.$SUF.log"
for f in "$OUT"/h1264_probe_*."$SUF".*; do
    [ -e "$f" ] && { echo "h1264_probe: $f exists -- nothing is overwritten; set H1264_TAG for a fresh set" >&2; exit 4; }
done
: > "$LOG"

OBJ_S=gemv_q8_0_lanes_gaudi2.o
OBJ_C=gemv_q8_0_lanes_const_gaudi2.o
for o in "$OBJ_S" "$OBJ_C"; do
    [ -f "./kernels/$o" ] || { echo "h1264_probe: ./kernels/$o missing (the ELF must be built and staged)" >&2; exit 1; }
done
MD5_S="$(md5sum "./kernels/$OBJ_S" | awk '{print $1}')"
MD5_C="$(md5sum "./kernels/$OBJ_C" | awk '{print $1}')"
[ "$MD5_S" != "$MD5_C" ] || { echo "h1264_probe: the shipped and const object md5s are equal -- the swap would be vacuous; refuse" >&2; exit 1; }

NAME_S=ggml_gemv_q8_0_lanes
NAME_C=ggml_gemv_q8_0_lanes_const
PARTS=16
MASK=0xF

FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|\[SPMU FAIL\]|kernel ELF not found|\] FAIL\]'
FAULTS=0
N=0
ARMS=""
declare -A USED MEDS CENS GEOM KNAME

echo "== h1264 item 1 -- q8_0 scale-load route, K=2048 N=8192, shipped vs const-x (xs=1), PARTS=$PARTS MASK=$MASK, rev=$REV tag=${TAG:-none} rounds=$ROUNDS ==" | tee -a "$LOG"
echo "pre-registered: recovery=(median_shipped-median_const)/median_shipped >= 5.0 % AND the census names its body AND md5 differ -> PASS; else CLOSE" | tee -a "$LOG"
echo "shipped ./kernels/$OBJ_S md5=$MD5_S | const ./kernels/$OBJ_C md5=$MD5_C" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1264_probe_smoke.$SUF.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1264_probe_smoke.$SUF.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1264_probe_smoke.$SUF.log" | head -1))" | tee -a "$LOG"

# run <label> <const:0|1> <runs> <warm> <trace|empty>
run() {
    local label=$1 is_const=$2 runs=$3 warm=$4 trace=$5
    local log="$OUT/h1264_probe_${label}.$SUF.log"
    local rc fault="" meds card stim built distinct launched kname sanity
    local const_env=()
    [ "$is_const" = 1 ] && const_env=(GAUDI_Q8_CONST=1)
    env GAUDI_SPMU_STIM=q8 "${const_env[@]}" \
        GAUDI_Q8_K=2048 GAUDI_Q8_N=8192 GAUDI_Q8_PARTS="$PARTS" GAUDI_Q8_MASK="$MASK" \
        GAUDI_SPMU_RUNS="$runs" GAUDI_SPMU_WARMUP="$warm" \
        GGML_GAUDI_Q8_TRACE="$trace" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    rc=$?
    N=$((N + 1))
    ARMS="$ARMS $label"
    meds=$(grep -aoE '\[SPMU q8\] [0-9.]+ GB/s at [0-9.]+ us/launch median' "$log" | head -1 \
           | sed -nE 's/.* at ([0-9.]+) us\/launch.*/\1/p')
    USED[$label]="$meds"
    MEDS[$label]="$meds"
    card=$(grep -aoE 'hlthunk launcher: card "[^"]*"' "$log" | head -1)
    stim=$(grep -aoE 'q8 stimulus: .*' "$log" | head -1)
    kname=$(printf '%s' "$stim" | sed -nE 's/.*kernel=([^ ]+).*/\1/p')
    KNAME[$label]="$kname"
    sanity=$(grep -aoE '\[SPMU q8 (PASS|FAIL)\] spot-check' "$log" | head -1 | awk '{print $3}' | tr -d ']')
    built=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$log" | awk '{print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}')
    distinct=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$log" | awk '{print $2}' | sort -nu | tr '\n' ' ')
    launched=$(grep -aoE 'launch trace: [A-Za-z0-9_]+ entry' "$log" | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')
    CENS[$label]="$launched"
    GEOM[$label]="${distinct:-none}"
    grep -Eq "$FAULT_RE" "$log" && { fault=FAULT; FAULTS=$((FAULTS + 1)); }
    grep -aq 'MOCK launcher' "$log" && { fault=MOCK; FAULTS=$((FAULTS + 1)); }
    [ "${sanity:-}" != PASS ] && { fault=SANITY; FAULTS=$((FAULTS + 1)); }
    case "$card" in *'card "HL2'*) ;; *) [ -n "$card" ] || { fault=NOCARD; FAULTS=$((FAULTS + 1)); } ;; esac
    printf "%-11s const=%s kernel=%-26s sanity=%-4s us=%-9s batches=[%s] geom=%s rc=%s %s\n" \
        "$label" "$is_const" "${kname:--}" "${sanity:--}" "${MEDS[$label]:--}" "${built:--}" \
        "${GEOM[$label]}" "$rc" "$fault" | tee -a "$LOG"
    echo "            $card | $stim" | tee -a "$LOG"
    echo "            launched: ${launched:-none}" | tee -a "$LOG"
}

median_of() {
    printf "%s\n" "$@" | awk 'NF && $1 != "NA" && $1 != ""' | sort -g | awk '{ a[NR] = $1 } END {
        if (NR == 0) { print "NA"; exit }
        printf "%s", (NR % 2) ? a[(NR + 1) / 2] : sprintf("%.3f", (a[NR / 2] + a[NR / 2 + 1]) / 2.0) }'
}

# ---- the census first: the loader must name the body each arm asked for ----
echo "-- census: GGML_GAUDI_Q8_TRACE=1, 2 launches each (walls unused) --" | tee -a "$LOG"
run census_s 0 2 1 1
run census_c 1 2 1 1
CENS_OK=0
CENS_WHY=""
check_cens() { # label expected-kernel
    local lab=$1 want=$2 got="${CENS[$1]:-}" kn="${KNAME[$1]:-}"
    if [ -z "$got" ]; then CENS_WHY="$CENS_WHY $lab=NO-TRACE-LINE"; return 1; fi
    if echo "$got" | grep -q "$want" && ! echo "$got" | grep -qvE "^ *[0-9]+ $want( |\$)"; then
        [ "$kn" = "$want" ] || { CENS_WHY="$CENS_WHY $lab=kernel-field[$kn]"; return 1; }
        return 0
    fi
    CENS_WHY="$CENS_WHY $lab=[$got] want=$want"; return 1
}
check_cens census_s "$NAME_S" && CENS_OK=$((CENS_OK + 1))
check_cens census_c "$NAME_C" && CENS_OK=$((CENS_OK + 1))
echo "(c) launched bodies: $CENS_OK/2 named as requested${CENS_WHY:+ -- MISMATCH:$CENS_WHY}" | tee -a "$LOG"
echo "(g) chunk counts: shipped=[${GEOM[census_s]}] const=[${GEOM[census_c]}]" | tee -a "$LOG"

# the secondary census tool: launch_census.py is Q4_0-blk128-specific, so on a q8
# trace it reports NOT PROVEN for q4 (informational, never a verdict here); the
# authoritative engagement proof is the `launch trace` line above.
CENSUS_TOOL=/mnt/build_gaudi/launch_census.py
if [ -f "$CENSUS_TOOL" ] && command -v python3 >/dev/null 2>&1; then
    python3 -I "$CENSUS_TOOL" "$OUT/h1264_probe_census_c.$SUF.log" > "$OUT/h1264_probe_launch_census.$SUF.log" 2>&1 || true
    echo "(x) launch_census.py (q4-only; informational): $(tail -1 "$OUT/h1264_probe_launch_census.$SUF.log")" | tee -a "$LOG"
fi

if [ "$CENS_OK" != 2 ]; then
    echo "[h1264_probe] STOP: the launch census did not name the bodies the arms claim -- the price would be mis-attributed" | tee -a "$LOG"
    exit 5
fi

# ---- the timed pairs, interleaved ----
for r in $(seq 1 "$ROUNDS"); do
    run "shipped_r$r" 0 20 5 ""
    run "const_r$r"   1 20 5 ""
done
declare -a S C
for r in $(seq 1 "$ROUNDS"); do
    S+=("${MEDS[shipped_r$r]}"); C+=("${MEDS[const_r$r]}")
done
MS="$(median_of "${S[@]}")"; MC="$(median_of "${C[@]}")"

echo "-- verdict: (median_shipped - median_const) / median_shipped --" | tee -a "$LOG"
echo "shipped walls us: ${S[*]} -> median $MS" | tee -a "$LOG"
echo "const walls us:   ${C[*]} -> median $MC" | tee -a "$LOG"
RECOV="$(awk -v s="$MS" -v c="$MC" 'BEGIN { if (s + 0 <= 0) { printf "NA"; exit } printf "%+.3f", (s - c) / s * 100.0 }')"
ABS_US="$(awk -v s="$MS" -v c="$MC" 'BEGIN { if (s + 0 <= 0) { printf "NA"; exit } printf "%+.3f", s - c }')"
echo "(v) recovery: ($MS - $MC) / $MS = $RECOV % ($ABS_US us off $MS)  ->  >= 5.0 % (and census+md5) PASS | else CLOSE" | tee -a "$LOG"
echo "(s) SPMU event table (the shipped arm's last log carries it):" | tee -a "$LOG"
grep -aE '^\[SPMU\] (event\[|overflow )|^\[SPMU q8\]' "$OUT/h1264_probe_shipped_r1.$SUF.log" | tail -8 | sed 's/^/    /' | tee -a "$LOG"

VERDICT="$(awk -v d="$RECOV" 'BEGIN { if (d == "NA") { print "NO DATA"; exit } print (d + 0 >= 5.0) ? "PASS" : "CLOSE" }')"
if [ "$VERDICT" = PASS ] && { [ "$CENS_OK" != 2 ] || [ "$FAULTS" != 0 ]; }; then
    VERDICT="APPARATUS"
fi
if [ "$FAULTS" != 0 ]; then
    echo "[h1264_probe] NOTE: $FAULTS faulted arm process(es) above -- read the verdict under that flag" | tee -a "$LOG"
fi

echo "[h1264_probe] DONE arms=$N faults=$FAULTS census=$CENS_OK/2 verdict=$VERDICT (recovery $RECOV %, $ABS_US us; md5 s=$MD5_S c=$MD5_C)" | tee -a "$LOG"
case "$VERDICT" in
    PASS)  exit 0 ;;
    CLOSE) exit 3 ;;
    *)     exit 2 ;;
esac
