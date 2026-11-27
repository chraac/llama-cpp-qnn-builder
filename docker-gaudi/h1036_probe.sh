#!/bin/bash
# h1036 -- the drift instrument: an A/A/A of the same cell in one container, so
# "within spread" has a number. h1030 read the 1B cells 2.0-4.8 % BELOW their
# 370f87fb7 references with nothing shipped and with Q8_0 now below Q4_K_M.
#
# Three independent llama-bench invocations of the same cell give the
# same-container run-to-run spread; h1030's cells (another container, same rev
# d55455319) are the cross-container arm and need no second run of their own.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1036: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1036.$REV.log"; : > "$LOG"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1036 A/A drift rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1036_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1036_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1036_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

run() { # tag model nkvo n
    local tag=$1 m=$2 nk=$3 n=$4
    local log="$OUT/h1036_${tag}.$REV.log" err="$OUT/h1036_${tag}.$REV.err"
    env GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$m" -p 0 -n "$n" -r 3 -ngl 99 -nkvo "$nk" -lm dio \
        > "$log" 2> "$err"
    local rc=$?
    local cell
    cell=$(grep -a 'tg'"$n" "$log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)
    echo "[$tag] rc=$rc  tg$n = $cell" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$err" && echo "  !! FAULT in $tag" | tee -a "$LOG"
    grep -a 'L10 census' "$err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
}

# three independent invocations of the SAME cell: the A/A spread
for i in 1 2 3; do run 1b_q8_r$i "$M1Q8" 1 128; done
# the 27B twice (the host budget: ~2 loads per container)
for i in 1 2; do run 27b_nk1_r$i "$M27" 1 64; done

echo "== h1036 done ==" | tee -a "$LOG"
