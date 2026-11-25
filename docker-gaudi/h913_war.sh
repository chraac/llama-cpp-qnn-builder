#!/bin/bash
# h913: the WAR census on the shipped defaults, and BATCH_WAR=0 as the contrast.
# delta(edges) between the two arms is the population the knob's input-recording
# adds; the b5 bucket must agree with it (the plan's 5 % gate).
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
LOG="$OUT/h913_war.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
run() {
  local tag="$1"; shift
  env GGML_GAUDI_LAUNCH_TIMING=1 "$@" ./llama-bench -m "$M" -p 0 -n 8 -ngl 99 -nkvo 1 -r 1 > /dev/null 2> "$OUT/h913_${tag}.$REV.err"
  echo "   $tag deps: $(grep -a 'deps:' "$OUT/h913_${tag}.$REV.err" | tail -1 | sed 's/.*deps: //')" | tee -a "$LOG"
  echo "   $tag WAR:  $(grep -a 'WAR:' "$OUT/h913_${tag}.$REV.err" | tail -1 | sed 's/.*--- WAR: //')" | tee -a "$LOG"
}
echo "  rev $REV  27B tg8, the WAR census (b5 = consumer writes + producer read + arena)" | tee -a "$LOG"
run default
run war0 GGML_GAUDI_BATCH_WAR=0
run default2
echo "[h913] done" | tee -a "$LOG"
