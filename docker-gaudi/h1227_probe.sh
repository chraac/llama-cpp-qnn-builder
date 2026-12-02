#!/bin/bash
# h1227 item 0 -- the stage ladder at 8/16/24 concurrent TPCs, one item per TPC.
#
# The drop to explain: per-TPC rate falls as concurrent TPCs rise (h1224). This grid runs
# stage3 (weights only), stage5 (+w_d loads off the chain), the shipped body and the const
# twin (no scale loads) at the same shape, so the per-TPC rate's slope with concurrency
# belongs to a stream. Predictions: A the scale chain, B the weight stream, C the epilogue
# pipeline, D the memory ceiling (see the plan).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1227: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1227_grid.$REV.log"; : > "$LOG"
CONSTDIR=/mnt/build_gaudi/kernels_h126/const
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0
N=0
K=17408
NB=$((K / 32))

echo "== h1227 -- ladder x concurrency grid (one item/TPC, k=$K, nb=$NB), rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1227_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1227_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1227_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "body      parts  median_us   GB/s_tot  GB/s/TPC  ns/block  rc" | tee -a "$LOG"

run() {
    local body=$1 parts=$2
    local log="$OUT/h1227_${body}_p${parts}.$REV.log"
    local path=./kernels stage="" bodyenv="" bodextra=""
    case "$body" in
        stage3) stage=3 ;;
        stage5) stage=5 ;;
        shipped) stage=4; bodyenv=shuf ;;
        const)   stage=4; bodyenv=shuf; path=$CONSTDIR ;;
    esac
    env GGML_GAUDI_MIN_ITEMS_PER_PART=1 GGML_GAUDI_KERNEL_PATH="$path" \
        GAUDI_STAGE="$stage" GAUDI_STAGE_BODY="$bodyenv" \
        GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$parts" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med gbps
    read -r med gbps < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min [0-9.]* max [0-9.]*) | \([0-9.]*\) GB\/s total.*/\1 \2/p' "$log" | head -1)
    local per="" nsb=""
    if [ -n "${med:-}" ]; then
        per=$(awk -v g="$gbps" -v p="$parts" 'BEGIN{printf "%.1f", g/p}')
        nsb=$(awk -v m="$med" -v p="$parts" -v nb="$NB" 'BEGIN{printf "%.1f", m*1000.0/(p*nb)}')
    fi
    local fault=""
    if grep -Eq "$FAULT_RE" "$log"; then fault="FAULT"; FAULTS=$((FAULTS + 1)); fi
    [ -z "${med:-}" ] && { fault="NOVAL"; FAULTS=$((FAULTS + 1)); }
    printf "%-9s %-5s %10s %10s %9s %9s  %s %s\n" \
        "$body" "$parts" "${med:-NOVAL}" "${gbps:--}" "${per:--}" "${nsb:--}" "$rc" "$fault" | tee -a "$LOG"
}

for p in 8 16 24; do
    for b in stage3 stage5 shipped const; do
        run "$b" "$p"
    done
done

echo "[h1227] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
