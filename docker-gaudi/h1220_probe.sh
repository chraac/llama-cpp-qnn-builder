#!/bin/bash
# h1220 -- the blk128 epilogue at the PRODUCTION operating point: one 512-row item
# per TPC. Model-free perf probe on synthetic planes (outputs are NOT compared).
#
# Why this driver exists: the stage probe's kernel names lack the ggml_gemv prefix,
# so the launcher's S13 min-items rule collapses every items<96 arm to
# max(1, items/8) TPCs while the [STAGE] header still prints the REQUESTED parts
# (decode-optimizations.md §2.2, correction of 2026-12-01). This driver exports
# GGML_GAUDI_MIN_ITEMS_PER_PART=1 for the "production point" arms so `parts` means
# what it says, and leaves the knob unset for the collapse control.
#
#   C  control, knob off  : k=17408 i=10 p=10 -> ONE TPC (must reproduce ~400/502 us)
#   S  knob on, p=1       : the same one TPC, explicit
#   P  knob on, p=10      : 10 TPCs x 1 item (the 5120 x 17408 op's real partitioning)
#   G  knob on, i=33 p=16 : k=5120, the gate/up half's ~3 items per chunk
#
# Stage meanings: 3 = no epilogue; 5 = + w_d loads consumed off the FMA chain;
# 6 = + fold/convert; 9 = + the f16->f32 scale convert; 7 = + mul+mac (loads
# present); 4 = the body (+ store); shuf = the shipped ELF.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1220: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1220_ladder.$REV.log"; : > "$LOG"
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0
N=0

echo "== h1220 -- the epilogue at one item per TPC (perf probe, synthetic planes), rev=$REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1220_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1220_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1220_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "grp  body  k      i   p   minitems  median_us   min_us   max_us  GB/s_total  rc" | tee -a "$LOG"

# run <group> <stage|shuf> <k> <items> <parts> <mask> <min_items_per_part|off>
run() {
    local grp=$1 body=$2 k=$3 items=$4 parts=$5 mask=$6 mip=$7
    local mipenv=""
    [ "$mip" != off ] && mipenv=$mip
    local log="$OUT/h1220_${grp}_${body}_k${k}_i${items}_p${parts}_x${mip}.$REV.log"
    if [ "$body" = shuf ]; then
        env GGML_GAUDI_MIN_ITEMS_PER_PART="$mipenv" GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf \
            GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
            GAUDI_STAGE_DCORE_MASK="$mask" GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
            ./gaudi-bringup stage_probe > "$log" 2>&1
    else
        env GGML_GAUDI_MIN_ITEMS_PER_PART="$mipenv" GAUDI_STAGE="$body" \
            GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" GAUDI_STAGE_PARTS="$parts" \
            GAUDI_STAGE_DCORE_MASK="$mask" GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
            ./gaudi-bringup stage_probe > "$log" 2>&1
    fi
    local rc=$?
    N=$((N + 1))
    local med min max gbps
    read -r med min max gbps < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total.*/\1 \2 \3 \4/p' "$log" | head -1)
    local fault=""
    if grep -Eq "$FAULT_RE" "$log"; then fault="FAULT"; FAULTS=$((FAULTS + 1)); fi
    printf "%-4s %-5s %-6s %-3s %-3s %-9s %10s %9s %9s %10s  %s %s\n" \
        "$grp" "$body" "$k" "$items" "$parts" "$mip" "${med:-NOVAL}" "${min:--}" "${max:--}" "${gbps:--}" "$rc" "$fault" | tee -a "$LOG"
}

K1=17408; K2=8704; K3=5120; K4=2560

# C -- collapse control (knob unset -> the S13 rule -> ONE TPC)
for b in 0 3 4 7 9 shuf; do run C "$b" $K1 10 10 0xF off; done
# S -- knob on, parts=1: the same one TPC, explicit
for b in 0 3 4; do run S "$b" $K1 10 1 0xF 1; done
# P -- the production point: 10 TPCs x 1 item, two k for the floor/slope split
for k in $K1 $K2; do
    for b in 0 1 2 3 5 6 9 7 4 shuf; do run P "$b" "$k" 10 10 0xF 1; done
done
# G -- the gate/up class: 33 items -> 12 chunks of ~3, two k
for k in $K3 $K4; do
    for b in 0 3 4 shuf; do run G "$b" "$k" 33 16 0xF 1; done
done

echo "[h1220] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
