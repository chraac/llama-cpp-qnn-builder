#!/bin/bash
# h1129 -- the closing gate of the h1120-h1129 round (a copy of h1114_probe.sh with
# the 1B d0/d512 cells moved to the FRONT and the gate's 1B pair carried by them),
# re-pinning the depth baseline and settling the 1B d512 knee.
#
# ORDER MATTERS: every 1B row is measured FIRST, while the host is idle. The 27B
# ladder drives host load to ~5 and poisons a 1B cell, so the 1B Q8/Q4 d0 pair (the
# gate's 1B row) and the 1B Q8/Q4 d512 cells (h1081's 73.81 knee vs h1094's 67.5
# under load) are timed before any 27B load. h1126's falsifier needs these at
# load(1m) < 1.0; the pre/post host stamp beside each cell records the achieved load.
#
# Then the gate: battery, the 27B -nkvo 1 ladder -d 0,4096,16384 (ONE load), and the
# 27B -nkvo 0 arm (knobs unset). A downward band exit is a named flip; a move under
# load is drift (h1114's rule). No perf default moved this round, so the gate is the
# closing-rev attribution.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1129: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1129.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }

echo "== h1129 closing gate + 1B d0/d512 (h1126 cell) rev=$REV ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"

# ---- PART A: 1B cells first (host idle) ---------------------------------------
# 4 cells: q4 @ d0, q4 @ d512, q8 @ d0, q8 @ d512. q8/q4 d0 is the gate's 1B row and
# h1126's ratio; d512 settles the knee. A per-cell pre/post load stamp is emitted.
L0=$(load1)
CLEAN=0; awk "BEGIN{exit !($L0 < 1.0)}" && CLEAN=1
echo "[1b] pre-run load=$L0 clean=$CLEAN (h1126 falsifier needs load<1.0)" | tee -a "$LOG"

for cell in q4:0 q4:512 q8:0 q8:512; do
    tag=${cell%%:*}; d=${cell##*:}
    if [ "$tag" = q8 ]; then M="$M1Q8"; else M="$M1Q4"; fi
    LB="$OUT/h1129_1b_${tag}_d${d}.$REV.log"
    echo "  [1b $tag d$d] pre  $(stamp)" | tee -a "$LOG"
    env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M" -p 0 -n 128 -r 5 -ngl 99 -nkvo 1 -lm dio -d "$d" \
        > "$LB" 2>&1
    rc=$?
    echo "[1b $tag d$d] rc=$rc  post $(stamp)" | tee -a "$LOG"
    grep -aE 'tg128' "$LB" | tee -a "$LOG"
done

# ---- PART B: the gate (smoke, battery, 27B ladder, 27B nkvo0) -----------------
./gaudi-bringup smoke > "$OUT/h1129_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1129_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke OK  $(stamp)" | tee -a "$LOG"

# battery
./test-backend-ops test -b GAUDI0 > "$OUT/h1129_battery.$REV.log" 2>&1
echo "  battery rc=$? FAIL=$(grep -ac FAIL "$OUT/h1129_battery.$REV.log" || true)  $(stamp)" | tee -a "$LOG"
grep -aE 'tests passed|backends passed' "$OUT/h1129_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"

# 27B -nkvo 1 three-point ladder (one load)
L1="$OUT/h1129_27b_nk1_ladder.$REV.log"; E1="$OUT/h1129_27b_nk1.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
    -d 0,4096,16384 > "$L1" 2> "$E1"
echo "[27b nk1 -d 0,4096,16384] rc=$?  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$E1" && echo "  !! FAULT 27b nk1" | tee -a "$LOG"
grep -aE 'tg128 @|tg128 \|' "$L1" | tee -a "$LOG"

# 27B -nkvo 0 arm (short cell; knobs unset)
L0B="$OUT/h1129_27b_nk0.$REV.log"; E0="$OUT/h1129_27b_nk0.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 0 -lm dio -d 0 \
    > "$L0B" 2> "$E0"
echo "[27b nk0 d0] rc=$?  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$E0" && echo "  !! FAULT 27b nk0" | tee -a "$LOG"
grep -aE 'tg128' "$L0B" | tee -a "$LOG"

echo "== h1129 done ==" | tee -a "$LOG"
