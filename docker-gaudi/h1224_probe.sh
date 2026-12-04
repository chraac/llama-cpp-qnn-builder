#!/bin/bash
# h1224 item 1 -- stride vs items-per-chunk for the blk128 epilogue, zero build.
#
# SUPERSEDED by h1265 (2026-12-04): the stage-probe staged ELFs (stage3_blk128,
# GAUDI_STAGE=3 with an empty body) were retired; the rung now REFUSES an empty
# body. Kept for the round's log only.
#
# Settles h1220's verification question: the gate/up class (~3 items/chunk) reads
# a HIGHER epilogue share (54 %) than the one-item-per-TPC production class
# (47 %) -- is it the w_d scale stream's STRIDE (w_d rows are w_pad*2 apart:
# 10 KiB at 10 items, 24 KiB at 24 items) or the ITEMS PER CHUNK?
#
# APPARATUS LIMIT (found before the run, not the plan's assumption): the launcher
# caps `parts` at sram_parts_ = the enabled-TPC count = 24
# (gaudi-launch-hlthunk.cpp:1133), then skips empty partitions (1497-1500). So
# the plan's items=30/parts=30 would run parts=24 -> rows_per=2 -> 15 active
# chunks, IDENTICAL to items=30/parts=15: that pair is degenerate on 24 TPCs.
# The max clean ONE-item-per-chunk point is items=24, parts=24 (24 KiB stride,
# 2.4x the control's 10 KiB). items=30 at 1/chunk is physically unreachable.
#
# Arms (k=17408 unless noted, mask 0xF, GGML_GAUDI_MIN_ITEMS_PER_PART=1):
#   A  i=10 p=10  1/chunk  10 KiB stride  (control; must reproduce h1220 P:
#                                          stage3 ~85.8 us, shuf ~127.9)
#   B  i=24 p=24  1/chunk  24 KiB stride  (isolates STRIDE at 1/chunk)
#   C  i=24 p=8   3/chunk  24 KiB stride  (items-per-chunk, 3)
#   D  i=24 p=12  2/chunk  24 KiB stride  (items-per-chunk, 2)
# Each arm at stage 3 (stage3_blk128) and shuf (the shipped ELF); A and B also at
# k=8704 for a two-point floor+slope fit (h1220's method). The const twin
# (h1067's constant-scale object under the shuf name via GGML_GAUDI_KERNEL_PATH)
# runs at stage 4 for A and C only.
#
# Pre-registered reading (h1220 verification): A vs B (both 1/chunk) differ by
# >10 % -> the stride is the mechanism; within ~3 % -> items-per-chunk is, and the
# "lone item" framing needs the other explanation. C vs B estimates the
# items-per-chunk gain at fixed stride.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1224: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1224_stride_vs_items.$REV.log"; : > "$LOG"
CONSTDIR=/mnt/build_gaudi/kernels_h1224const
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0
N=0

echo "== h1224 item1 -- stride vs items-per-chunk (blk128 epilogue perf probe; synthetic planes; constvia = the const object under the shuf name), rev=$REV ==" | tee -a "$LOG"
ls -la "$CONSTDIR" 2>&1 | sed 's/^/  /' | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1224_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1224_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1224_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "arm  body      k      i    p   minitems  median_us   min_us   max_us  GB/s_tot  GB/s/TPC  rc" | tee -a "$LOG"

# run <arm> <3|shuf|constvia> <k> <items> <parts> <mask> <min_items_per_part>
run() {
    local arm=$1 body=$2 k=$3 items=$4 parts=$5 mask=$6 mip=$7
    local path="./kernels"
    [ "$body" = constvia ] && path=$CONSTDIR
    local log="$OUT/h1224_${arm}_${body}_k${k}_i${items}_p${parts}_x${mip}.$REV.log"
    local stage_env="GAUDI_STAGE=$body"
    case "$body" in
        shuf|constvia) stage_env="GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf" ;;
    esac
    # shellcheck disable=SC2086
    env GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART="$mip" \
        $stage_env GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" GAUDI_STAGE_RUNS=20 \
        GAUDI_STAGE_WARMUP=5 ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med min max tot tpc
    read -r med min max tot tpc < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total, \([0-9.]*\) GB\/s\/TPC.*/\1 \2 \3 \4 \5/p' "$log" | head -1)
    local fault=""
    if grep -Eq "$FAULT_RE" "$log"; then fault="FAULT"; FAULTS=$((FAULTS + 1)); fi
    printf "%-4s %-9s %-6s %-4s %-3s %-9s %10s %9s %9s %9s %9s  %s %s\n" \
        "$arm" "$body" "$k" "$items" "$parts" "$mip" "${med:-NOVAL}" "${min:--}" "${max:--}" "${tot:--}" "${tpc:--}" "$rc" "$fault" | tee -a "$LOG"
    # quote the [STAGE] header (the requested parts + kernel as printed)
    sed -n 's/^\(\[STAGE\] body=.*\)$/  HEADER \1/p' "$log" | head -1 | tee -a "$LOG"
}

M=0xF; MIP=1
# A -- control: 1/chunk, 10 KiB stride (h1220 P)
for k in 17408 8704; do
    run A 3    "$k" 10 10 $M $MIP
    run A shuf "$k" 10 10 $M $MIP
done
run Aconst constvia 17408 10 10 $M $MIP
# B -- stride: 1/chunk, 24 KiB stride (the max clean point on 24 TPCs)
for k in 17408 8704; do
    run B 3    "$k" 24 24 $M $MIP
    run B shuf "$k" 24 24 $M $MIP
done
# C -- 3/chunk, 24 KiB stride
run C 3    17408 24 8  $M $MIP
run C shuf 17408 24 8  $M $MIP
run Cconst constvia 17408 24 8 $M $MIP
# D -- 2/chunk, 24 KiB stride
run D 3    17408 24 12 $M $MIP
run D shuf 17408 24 12 $M $MIP

echo "[h1224] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
