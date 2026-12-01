#!/bin/bash
# h1220b -- the CONST twin of the blk128 body at the production operating point, zero build.
#
# The const twin (h1067's epilogue discriminator: the shipped body with its epilogue
# scale operands -- the per-row f16 w_d load and the x_d activation scale -- replaced
# by register constants 1.0; 4 mul.f32 + 4 mac.f32 kept, ld_tnsr 22 -> 18, 39 VRF) was
# never committed. Its compiled object survived in the built tree
# (kernels/gemv_q4_0_blk128const_gaudi2.o, 2026-11-28), and the kernel loader is a
# plain filename lookup (<GGML_GAUDI_KERNEL_PATH>/<name>_gaudi2.o, ggml_ prefix
# stripped), so this driver runs it by pointing GGML_GAUDI_KERNEL_PATH at a scratch
# dir that holds THAT object under the shuf name. The [STAGE] header therefore prints
# kernel=gemv_q4_0_blk128shuf for these arms; the log name says `constvia`.
#
# Validity (pre-registered):
#   V  1 TPC (knob off, i=10):        constvia = 487.6 us  (h1067's const arm)
#   T  saturated (i=128, p=12, 0x3):  shuf = 820.1, constvia = 538.5 (h1067)
#   D  output dumps at the production point: constvia != shuf, and constvia's values
#      are integral floats (scales 1.0 -> the raw int sums)
# If V or T misses by > 3 %, or the dumps match, the substitution did not take: stop.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1220b: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1220b_const.$REV.log"; : > "$LOG"
CONSTDIR=/mnt/build_gaudi/kernels_h1220const
FAULT_RE='spills to VLM|tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache'
FAULTS=0
N=0

echo "== h1220b -- the const twin at the production point (perf probe; constvia = the const object under the shuf name), rev=$REV ==" | tee -a "$LOG"
ls -la "$CONSTDIR" 2>&1 | sed 's/^/  /' | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1220b_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1220b_smoke.$REV.log" || { echo "  !! smoke (no HL2 card)" | tee -a "$LOG"; exit 2; }
echo "  smoke OK ($(grep -aoE 'card: HL[0-9]+' "$OUT/h1220b_smoke.$REV.log" | head -1))" | tee -a "$LOG"
echo "grp  via       k      i    p   minitems  median_us   min_us   max_us  GB/s_total  rc" | tee -a "$LOG"

# run <group> <shuf|constvia> <k> <items> <parts> <mask> <min_items_per_part|off> [dumpfile]
run() {
    local grp=$1 via=$2 k=$3 items=$4 parts=$5 mask=$6 mip=$7 dump=${8:-}
    local mipenv="" path="./kernels"
    [ "$mip" != off ] && mipenv=$mip
    [ "$via" = constvia ] && path=$CONSTDIR
    local log="$OUT/h1220b_${grp}_${via}_k${k}_i${items}_p${parts}_x${mip}.$REV.log"
    env GGML_GAUDI_KERNEL_PATH="$path" GGML_GAUDI_MIN_ITEMS_PER_PART="$mipenv" \
        GAUDI_STAGE=4 GAUDI_STAGE_BODY=shuf GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_PARTS="$parts" GAUDI_STAGE_DCORE_MASK="$mask" GAUDI_STAGE_RUNS=20 \
        GAUDI_STAGE_WARMUP=5 GAUDI_STAGE_DUMPFILE="$dump" \
        ./gaudi-bringup stage_probe > "$log" 2>&1
    local rc=$?
    N=$((N + 1))
    local med min max gbps
    read -r med min max gbps < <(sed -n 's/^\[STAGE\] median \([0-9.]*\) us\/run (min \([0-9.]*\) max \([0-9.]*\)) | \([0-9.]*\) GB\/s total.*/\1 \2 \3 \4/p' "$log" | head -1)
    local fault=""
    if grep -Eq "$FAULT_RE" "$log"; then fault="FAULT"; FAULTS=$((FAULTS + 1)); fi
    printf "%-4s %-9s %-6s %-4s %-3s %-9s %10s %9s %9s %10s  %s %s\n" \
        "$grp" "$via" "$k" "$items" "$parts" "$mip" "${med:-NOVAL}" "${min:--}" "${max:--}" "${gbps:--}" "$rc" "$fault" | tee -a "$LOG"
}

# V -- validity at one TPC (h1067's const arm read 487.6 us)
run V constvia 17408 10 10 0xF off
# T -- validity at saturation (h1067: shuf 820.1, const 538.5; its mask was 0x3)
run T shuf     17408 128 12 0x3 off
run T constvia 17408 128 12 0x3 off
# P -- the production point, two k for the floor/slope split
for k in 17408 8704; do run P constvia "$k" 10 10 0xF 1; done
# G -- the gate/up class
for k in 5120 2560; do run G constvia "$k" 33 16 0xF 1; done
# D -- output dumps at the production point (small k: 20 KB of output)
run D shuf     8704 10 10 0xF 1 "$OUT/h1220b_dump_shuf_k8704.bin"
run D constvia 8704 10 10 0xF 1 "$OUT/h1220b_dump_const_k8704.bin"

if [ -s "$OUT/h1220b_dump_shuf_k8704.bin" ] && [ -s "$OUT/h1220b_dump_const_k8704.bin" ]; then
    if cmp -s "$OUT/h1220b_dump_shuf_k8704.bin" "$OUT/h1220b_dump_const_k8704.bin"; then
        echo "[D] dumps IDENTICAL -- the substitution did NOT take" | tee -a "$LOG"; FAULTS=$((FAULTS + 1))
    else
        echo "[D] dumps differ ($(stat -c %s "$OUT/h1220b_dump_shuf_k8704.bin") B vs $(stat -c %s "$OUT/h1220b_dump_const_k8704.bin") B) -- a different kernel ran" | tee -a "$LOG"
    fi
else
    echo "[D] dump missing" | tee -a "$LOG"; FAULTS=$((FAULTS + 1))
fi
echo "[h1220b] DONE arms=$N faults=$FAULTS" | tee -a "$LOG"
[ "$FAULTS" = 0 ] || exit 3
exit 0
