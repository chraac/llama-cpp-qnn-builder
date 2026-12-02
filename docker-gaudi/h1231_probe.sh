#!/bin/bash
# h1231 -- the x_d scalar load read as a TENSOR (probe twin; values synthetic, timing valid).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1231: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1231_xst.$REV.log"; : > "$LOG"
XS=/mnt/build_gaudi/kernels_h1231/xs_tensor
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0; N=0; K=17408; NB=$((K / 32))
echo "== h1231 -- x_d as a tensor read vs the scalar load (k=$K), rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1231_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1231_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1231_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "via        items  parts  median_us   GB/s_tot  GB/s/TPC  rc" | tee -a "$LOG"
run() {
    local via=$1 items=$2 parts=$3
    local log="$OUT/h1231_${via}_i${items}_p${parts}.$REV.log"
    local path=./kernels
    [ "$via" = xs_tensor ] && path=$XS
    env GGML_GAUDI_MIN_ITEMS_PER_PART=1 GGML_GAUDI_KERNEL_PATH="$path" \
        GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf \
        GAUDI_STAGE_K="$K" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
        GAUDI_STAGE_DCORE_MASK=0xF GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med gbps
    read -r med gbps < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min [0-9.]* max [0-9.]*) | \([0-9.]*\) GB\/s total.*/\1 \2/p' "$log" | head -1)
    local per=""
    [ -n "${med:-}" ] && per=$(awk -v g="$gbps" -v p="$parts" 'BEGIN{printf "%.1f", g/p}')
    local fault=""
    grep -Eq "$FAULT_RE" "$log" && { fault="FAULT"; FAULTS=$((FAULTS + 1)); }
    [ -z "${med:-}" ] && { fault="NOVAL"; FAULTS=$((FAULTS + 1)); }
    printf "%-10s %-6s %-5s %10s %10s %9s  %s %s\n" \
        "$via" "$items" "$parts" "${med:-NOVAL}" "${gbps:--}" "${per:--}" "$rc" "$fault" | tee -a "$LOG"
}
run shuf      10 10
run xs_tensor 10 10
run shuf      24 24
run xs_tensor 24 24
echo "[h1231] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
