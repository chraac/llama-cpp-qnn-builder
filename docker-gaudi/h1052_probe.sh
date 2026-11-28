#!/bin/bash
# h1052 -- the shipped-defaults gate after the h1022-h1033 round.
#
# h989_probe.sh's cell() is PREFILL-only (-p 32). h1052's reference cells are
# tg128 (27B 12.89, 1B 109.16 / 106.28 at 370f87fb7), so this driver runs the
# DECODE arms. Battery first, then the 27B pair (-nkvo 1 / 0) and the 1B pair,
# all in one container, every knob unset (the policy arm).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1052: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1052.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1052 shipped-defaults gate rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1052_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1052_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1052_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

cell() { # tag model nkvo
    local tag=$1 m=$2 n=$3
    local log="$OUT/h1052_${tag}.$REV.log" err="$OUT/h1052_${tag}.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$m" -p 0 -n 128 -r 3 -ngl 99 -nkvo "$n" -lm dio \
        > "$log" 2> "$err"
    local rc=$?
    echo "[$tag nkvo=$n] rc=$rc" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT in $tag" | tee -a "$LOG"
    grep -aE '^\| *tg128' "$log" | tee -a "$LOG"
    grep -a 'L10 census' "$err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
    grep -a 'L10 pass cache' "$err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
}

case "${1:-all}" in
battery)
    ./test-backend-ops test -b GAUDI0 > "$OUT/h1052_battery.$REV.log" 2>&1
    echo "  battery rc=$?" | tee -a "$LOG"
    grep -aE 'tests passed|backends passed' "$OUT/h1052_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    echo "   FAIL lines: $(grep -ac 'FAIL' "$OUT/h1052_battery.$REV.log" || true)" | tee -a "$LOG"
    ;;
pair27)
    cell 27b_nk1 "$M27" 1 || exit 1
    cell 27b_nk0 "$M27" 0 || exit 1
    ;;
pair1b)
    cell 1b_q8 "$M1Q8" 1 || exit 1
    cell 1b_q4 "$M1Q4" 1 || exit 1
    ;;
all)
    ./test-backend-ops test -b GAUDI0 > "$OUT/h1052_battery.$REV.log" 2>&1
    echo "  battery rc=$?  FAIL=$(grep -ac 'FAIL' "$OUT/h1052_battery.$REV.log" || true)" | tee -a "$LOG"
    grep -aE 'tests passed|backends passed' "$OUT/h1052_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    cell 27b_nk1 "$M27" 1 || exit 1
    cell 27b_nk0 "$M27" 0 || exit 1
    cell 1b_q8 "$M1Q8" 1 || exit 1
    cell 1b_q4 "$M1Q4" 1 || exit 1
    ;;
*) echo "usage: h1052_probe.sh [battery|pair27|pair1b|all]" >&2; exit 2 ;;
esac
echo "== h1052 done ==" | tee -a "$LOG"
