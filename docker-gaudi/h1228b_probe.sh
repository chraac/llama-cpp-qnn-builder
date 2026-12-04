#!/bin/bash
# h1228b -- the half body WITH the block-ahead scale prefetch (33 VRF/0 VLM) at 12/24 TPCs.
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128half and the stage-probe
# GAUDI_STAGE_BODY=half arm were retired; the rung now REFUSES "half". Kept for
# the round's log only.
# Same plane comparisons: shuf@12 vs half@24 vs half+pf@24. Bitwise check on the side.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1228b: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1228b_pf.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0; N=0; K=17408; NB=$((K / 32))
echo "== h1228b -- half body + block-ahead scale prefetch (k=$K), rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1228b_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1228b_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1228b_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "body    via   items  parts  median_us   GB/s_tot  GB/s/TPC  ns/block  rc" | tee -a "$LOG"
run() {
    local body=$1 via=$2 items=$3 parts=$4 dump=${5:-}
    local log="$OUT/h1228b_${body}_${via}_i${items}_p${parts}.$REV.log"
    local path=./kernels
    [ "$via" != base ] && path=/mnt/build_gaudi/kernels_h1228/$via
    env GGML_GAUDI_MIN_ITEMS_PER_PART=1 GGML_GAUDI_KERNEL_PATH="$path" \
        GAUDI_STAGE=4 GAUDI_STAGE_BODY="$body" \
        GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        GAUDI_STAGE_DUMPFILE="$dump" \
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
    printf "%-5s %-5s %-6s %-5s %10s %10s %9s %9s  %s %s\n" \
        "$body" "$via" "$items" "$parts" "${med:-NOVAL}" "${gbps:--}" "${per:--}" "${nst:--}" "$rc" "$fault" | tee -a "$LOG"
}
# same plane (12 groups = 6144 rows)
run shuf base 12 12
run half base 12 24
run half pf_a 12 24
run half pf_b 12 24
run half pf_a 12 12
run half pf_b 12 12
# production-size plane (10 groups = 5120 rows)
run shuf base 10 10
run half pf_a 10 20
run half pf_b 10 20
# bitwise gate: the prefetch is exact by construction - same loads, earlier
run half base 4 4 "$OUT/h1228b_dump_half.bin"
run half pf_a 4 4 "$OUT/h1228b_dump_pfa.bin"
if [ -s "$OUT/h1228b_dump_half.bin" ] && [ -s "$OUT/h1228b_dump_pfa.bin" ]; then
    if cmp -s "$OUT/h1228b_dump_half.bin" "$OUT/h1228b_dump_pfa.bin"; then
        echo "[D] dumps IDENTICAL (prefetch is exact)" | tee -a "$LOG"
    else
        echo "[D] dumps DIFFER -- prefetch changed the arithmetic" | tee -a "$LOG"; FAULTS=$((FAULTS + 1))
    fi
else
    echo "[D] dump missing" | tee -a "$LOG"; FAULTS=$((FAULTS + 1))
fi
echo "[h1228b] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
