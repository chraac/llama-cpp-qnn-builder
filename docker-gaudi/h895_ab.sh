#!/bin/bash
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
LOG="$OUT/h895_ab.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
echo "  rev $REV  8 / 12 alternating, tg128" | tee -a "$LOG"
for p in 8 12 8 12; do
  f="$OUT/h895_ab_p${p}_$(date +%s%N).log"
  GGML_GAUDI_DECODE_PARTS=$p ./llama-bench -m "$M" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 > "$f" 2>/dev/null
  echo "   parts=$p : $(grep -a tg128 "$f" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$LOG"
done
