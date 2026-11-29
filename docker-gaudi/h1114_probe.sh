#!/bin/bash
# h1114 -- the closing gate of the h1110-h1119 round (a copy of h1083_probe.sh: battery + the
# 27B -nkvo 1 ladder -d 0,4096,16384 in ONE load + the 1B pair), re-pinning the depth baseline.
#
# battery, then the 27B -nkvo 1 ladder -d 0,4096,16384 (ONE load, three cells),
# the 27B -nkvo 0 arm (knobs unset), then the 1B pair (Q8 + Q4) with a host
# stamp beside each cell. No perf default moved this round (h1079/h1084 are
# framework knobs, h1077 shipped nothing), so the gate is the closing-rev
# attribution. A downward band exit is a named flip; a move under load is drift.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1114: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1114.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }

echo "== h1114 closing gate + depth ladder rev=$REV ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1114_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1114_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

# battery
./test-backend-ops test -b GAUDI0 > "$OUT/h1114_battery.$REV.log" 2>&1
echo "  battery rc=$? FAIL=$(grep -ac FAIL "$OUT/h1114_battery.$REV.log" || true)" | tee -a "$LOG"
grep -aE 'tests passed|backends passed' "$OUT/h1114_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"

# 27B -nkvo 1 three-point ladder (one load)
L1="$OUT/h1114_27b_nk1_ladder.$REV.log"; E1="$OUT/h1114_27b_nk1.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
    -d 0,4096,16384 > "$L1" 2> "$E1"
echo "[27b nk1 -d 0,4096,16384] rc=$?  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$E1" && echo "  !! FAULT 27b nk1" | tee -a "$LOG"
grep -aE 'tg128 @|tg128 \|' "$L1" | tee -a "$LOG"

# 27B -nkvo 0 arm (short cell; knobs unset)
L0="$OUT/h1114_27b_nk0.$REV.log"; E0="$OUT/h1114_27b_nk0.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio -d 0 \
    > "$L0" 2> "$E0"
echo "[27b nk0 d0] rc=$?  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$E0" && echo "  !! FAULT 27b nk0" | tee -a "$LOG"
grep -aE 'tg128' "$L0" | tee -a "$LOG"

# 1B pair, host stamp beside each
for tag in q8 q4; do
    if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
    LB="$OUT/h1114_1b_${tag}.$REV.log"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d 0 \
        > "$LB" 2>&1
    echo "[1b $tag d0] rc=$?  $(stamp)" | tee -a "$LOG"
    grep -aE 'tg128' "$LB" | tee -a "$LOG"
done

echo "== h1114 done ==" | tee -a "$LOG"
