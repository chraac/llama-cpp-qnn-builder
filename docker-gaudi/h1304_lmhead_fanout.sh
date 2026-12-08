#!/bin/bash
# h1304 Part B -- the model-free Q6_K LM-head fan-out sweep (the LM head's real
# shape: K=5120, N=248320 = 970 items of 256 rows). NO model load, NO build,
# NO sync. Binary of dev fa81c5bd9a (tree label d6895a1a22).
#
# One cell = (body, parts) in its own container invocation, so the driver is run
# once per arm:  h1304_lmhead_fanout.sh <rev> lanes8|lanes16|lanes24|c8|c16|c24
# Each cell does: the launch census (GGML_GAUDI_Q8_TRACE=1, 2 launches), 3 timed
# rounds (20 launches, 5 warm-up, SPMU sweep for the per-launch median), then a
# raw f32 output dump (GAUDI_Q6K_DUMP) for the bit-exact C-vs-shipped check.
#
# The mask is the launcher's 4-bit DCORE mask, 6 TPCs per bit
# (ggml/src/ggml-gaudi/tests/gaudi-bringup.cpp:10769-10796): 0xF = 24 TPCs.
# parts=8 -> MASK=0x3 (12 TPCs) | parts=16 -> MASK=0x7 (18) | parts=24 -> MASK=0xF (24).
# The chunk count per launch must equal ceil(970 / ceil(970/parts)) = parts.
#
# Gates (per cell, the plan's validity): the launch census names the arm's body,
# every `built N chunk(s)` equals parts, sanity PASS, a card attestation and no
# MOCK, 0 fault strings, a non-empty dump. The cross-cell decision rule is read
# by tools/h1304_fanout_summary.py from the fetched per-cell logs.
set -u
WANT_REV="${1:-}"; ARM="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> lanes8|lanes16|lanes24|c8|c16|c24" >&2; exit 1; }
case "$ARM" in
    lanes8)  ALIAS=lanes;                    NAME=ggml_gemv_q6_k_lanes;   PARTS=8;  MASK=0x3 ;;
    lanes16) ALIAS=lanes;                    NAME=ggml_gemv_q6_k_lanes;   PARTS=16; MASK=0x7 ;;
    lanes24) ALIAS=lanes;                    NAME=ggml_gemv_q6_k_lanes;   PARTS=24; MASK=0xF ;;
    c8)      ALIAS=ggml_gemv_q6_k_lanes_c;   NAME=ggml_gemv_q6_k_lanes_c; PARTS=8;  MASK=0x3 ;;
    c16)     ALIAS=ggml_gemv_q6_k_lanes_c;   NAME=ggml_gemv_q6_k_lanes_c; PARTS=16; MASK=0x7 ;;
    c24)     ALIAS=ggml_gemv_q6_k_lanes_c;   NAME=ggml_gemv_q6_k_lanes_c; PARTS=24; MASK=0xF ;;
    *) echo "bad arm '$ARM'" >&2; exit 2 ;;
esac
[ -d /mnt/build_gaudi ] || { echo "h1304: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n' || echo unknown)"
case "$REV" in "$WANT_REV"*) ;; *) echo "h1304: build_rev.txt='$REV' != '$WANT_REV*' -- refusing" >&2; exit 1 ;; esac
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1304_fanout_${ARM}.$REV.log"; : > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

OBJ_S=kernels/gemv_q6_k_lanes_gaudi2.o
OBJ_C=kernels/gemv_q6_k_lanes_c_gaudi2.o
for o in "$OBJ_S" "$OBJ_C"; do [ -f "$o" ] || { echo "h1304: $o missing" >&2; exit 1; }; done
MD5_S="$(md5sum "$OBJ_S" | awk '{print $1}')"
MD5_C="$(md5sum "$OBJ_C" | awk '{print $1}')"
[ "$MD5_S" != "$MD5_C" ] || { echo "h1304: shipped and C object md5s are equal -- vacuous swap; refuse" >&2; exit 1; }
[ -f kernels/tpc_func_lut.bin ] && [ -f kernels/tpc_func_lut32.bin ] || { echo "h1304: LUT arena incomplete" >&2; exit 1; }

FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|kernel ELF not found|\] FAIL\]|MOCK launcher'
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do UNSET_ARGS+=(-u "$_k"); done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_REQUIRE_DEVICE=1)
note() { echo "$@" | tee -a "$LOG"; }
run() { # <logfile> <extra env...> -- the common fixture env is composed here
    local log=$1; shift
    env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" \
        GAUDI_SPMU_STIM=q6k GAUDI_SPMU_Q6K_BODY="$ALIAS" \
        GAUDI_Q6K_K=5120 GAUDI_Q6K_N=248320 GAUDI_Q6K_PARTS="$PARTS" GAUDI_Q6K_MASK="$MASK" \
        "$@" ./gaudi-bringup spmu_probe > "$log" 2>&1
}

note "ARM $ARM body=$ALIAS kernel=$NAME parts=$PARTS mask=$MASK rev=$REV"
note "OBJ shipped=$MD5_S c=$MD5_C"
note "== h1304 Part B cell $ARM $(date -u +%FT%TZ) load=$(awk '{print $1}' /proc/loadavg)"

# card attestation (one smoke, cheap)
./gaudi-bringup smoke > "$OUT/h1304_fanout_smoke.$REV.log" 2>&1
grep -aqE 'card: HL[0-9]+' "$OUT/h1304_fanout_smoke.$REV.log" || { note "  !! smoke: no HL card"; exit 2; }
note "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1304_fanout_smoke.$REV.log" | head -1))"

# ---- census: the launched body + the chunk count per launch ----
CLOG="$OUT/h1304_fanout_${ARM}_census.$REV.log"
run "$CLOG" GGML_GAUDI_Q8_TRACE=1 GAUDI_SPMU_RUNS=2 GAUDI_SPMU_WARMUP=1
rc=$?
launched=$(grep -aoE 'launch trace: [A-Za-z0-9_]+ entry' "$CLOG" | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')
names=$(grep -aoE 'launch trace: [A-Za-z0-9_]+ entry' "$CLOG" | awk '{print $3}' | sort -u | tr '\n' ' ')
nlaunch=$(grep -acE 'launch trace: [A-Za-z0-9_]+ entry' "$CLOG")
chunks=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$CLOG" | awk '{print $2}' | sort -n | uniq -c | tr '\n' ' ')
distinct=$(grep -aoE 'built [0-9]+ chunk\(s\)' "$CLOG" | awk '{print $2}' | sort -nu | tr '\n' ' ')
sanity=$(grep -aoE '\[SPMU q6k (PASS|FAIL)\] sanity' "$CLOG" | head -1 | awk '{print $3}' | tr -d ']')
note "CENSUS rc=$rc launched=[$launched] chunks=[$chunks] distinct=[$distinct] sanity=${sanity:-MISSING}"
grep -aE 'q6k stimulus:' "$CLOG" | head -1 | sed 's/^/  /' | tee -a "$LOG"
CEN_OK=1
[ "$names" = "$NAME " ] || CEN_OK=0   # the census names exactly the arm's body
[ "$nlaunch" -ge 2 ] || CEN_OK=0      # sanity + warm-up + runs all traced
[ "$distinct" = "$PARTS " ] || CEN_OK=0
[ "$sanity" = PASS ] || CEN_OK=0
[ "$rc" -eq 0 ] || CEN_OK=0
note "CENSUS_OK=$CEN_OK"

# ---- the timed rounds (20 launches, 5 warm-up, SPMU sweep -> per-launch median) ----
for r in 1 2 3; do
    TLOG="$OUT/h1304_fanout_${ARM}_r${r}.$REV.log"
    run "$TLOG" GAUDI_SPMU_RUNS=20 GAUDI_SPMU_WARMUP=5 GAUDI_SPMU_SWEEP=24
    rc=$?
    meds=$(awk -F'|' '/^\[SPMU\] sweep *[0-9]+ *\|/ {
        gsub(/ /, "", $1); sub(/^\[SPMU\]sweep/, "", $1); gsub(/ /, "", $7);
        if (($1 % 6) == 0) printf "%s ", $7 }' "$TLOG")
    rmed=$(printf "%s\n" $meds | sort -g | awk '{a[NR]=$1} END { if (NR==0) {print "NA"; exit}
        printf "%s", (NR%2)?a[(NR+1)/2]:sprintf("%.3f",(a[NR/2]+a[NR/2+1])/2.0) }')
    if grep -aqE "$FAULT_RE" "$TLOG"; then note "  !! FAULT in r$r"; grep -aEm2 "$FAULT_RE" "$TLOG" | sed 's/^/    /' | tee -a "$LOG"; faults=$(( ${faults:-0} + 1 )); fi
    note "ROUND r=$r med_us=[$meds] round_med=$rmed rc=$rc"
done

# ---- the raw f32 dump (bit-exact C-vs-shipped; from the fixture-open launch) ----
DUMP="$OUT/h1304_fanout_dump_${ARM}.$REV.bin"
DLOG="$OUT/h1304_fanout_${ARM}_dump.$REV.log"
run "$DLOG" GAUDI_SPMU_RUNS=1 GAUDI_SPMU_WARMUP=0 GAUDI_SPMU_SWEEP=24 GAUDI_Q6K_DUMP="$DUMP"
rc=$?
if grep -aqE "$FAULT_RE" "$DLOG"; then note "  !! FAULT in dump"; faults=$(( ${faults:-0} + 1 )); fi
dsz=$([ -s "$DUMP" ] && stat -c %s "$DUMP" || echo 0)
note "DUMP $DUMP bytes=$dsz floats=$((dsz / 4)) rc=$rc"
[ "$dsz" -gt 0 ] || faults=$(( ${faults:-0} + 2 ))

card=$(grep -aoE 'hlthunk launcher: card "[^"]*"' "$CLOG" | head -1)
note "CARD ${card:-NONE}"
note "GATES census_ok=$CEN_OK faults=${faults:-0}"
note "[h1304_fanout $ARM] done"
if [ "$CEN_OK" != 1 ] || [ "${faults:-0}" != 0 ] || [ -z "$card" ]; then exit 2; fi
exit 0
