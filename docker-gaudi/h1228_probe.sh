#!/bin/bash
# h1228 -- the half-item body at 24 TPCs (the user's "2 lanes instead of 4" sketch).
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128half and the stage-probe
# GAUDI_STAGE_BODY=half arm were retired; the rung now REFUSES "half". Kept for
# the round's log only.
# The half body (256-row items) holds 2 row blocks instead of 4: 29 VRF vs 39, 10 free.
# On the SAME weight plane (items=12 groups = 6144 rows), compare shuf@12 (1 item/TPC)
# with half@24 (1 half-item/TPC) and half@12 (2/TPC). k=17408, mask 0xF, 1 item/TPC.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1228: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1228_half24.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0; N=0; K=17408; NB=$((K / 32))
echo "== h1228 -- half-item body at higher TPC counts (k=$K, same plane per group pair), rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1228_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1228_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1228_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "body   items  parts  median_us   GB/s_tot  GB/s/TPC  ns/block/TPC  rc" | tee -a "$LOG"
run() {
    local body=$1 items=$2 parts=$3
    local log="$OUT/h1228_${body}_i${items}_p${parts}.$REV.log"
    local witems=$items; [ "$body" = half ] && witems=$((items * 2))
    env GGML_GAUDI_MIN_ITEMS_PER_PART=1 GGML_GAUDI_KERNEL_PATH=./kernels \
        GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
        GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med gbps
    read -r med gbps < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min [0-9.]* max [0-9.]*) | \([0-9.]*\) GB\/s total.*/\1 \2/p' "$log" | head -1)
    local per="" nst=""
    if [ -n "${med:-}" ]; then
        per=$(awk -v g="$gbps" -v p="$parts" 'BEGIN{printf "%.1f", g/p}')
        nst=$(awk -v m="$med" -v nb="$NB" 'BEGIN{printf "%.1f", m*1000.0/nb}')
    fi
    local fault=""
    if grep -Eq "$FAULT_RE" "$log"; then fault="FAULT"; FAULTS=$((FAULTS + 1)); fi
    [ -z "${med:-}" ] && { fault="NOVAL"; FAULTS=$((FAULTS + 1)); }
    printf "%-5s %-6s %-5s %10s %10s %9s %12s  %s %s\n" \
        "$body" "$items" "$parts" "${med:-NOVAL}" "${gbps:--}" "${per:--}" "${nst:--}" "$rc" "$fault" | tee -a "$LOG"
}
# same plane (items=12 groups = 6144 rows): shuf@12 vs half@24 vs half@12
run shuf 12 12
run half 12 24
run half 12 12
# the production-size plane (items=10 groups) for the half body at 20 TPCs
run shuf 10 10
run half 10 20
echo "[h1228] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
