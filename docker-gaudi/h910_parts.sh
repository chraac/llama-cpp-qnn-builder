#!/bin/bash
# h910: re-derive decode_parts at the tip. One regime per invocation.
#   nk1 = 27B -nkvo 1, nk0 = 27B -nkvo 0, 1b = 1B Q4_K_M + Q8_0
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
REG="${1:-nk1}"
LOG="$OUT/h910_${REG}.$REV.log"; : > "$LOG"
one() { # tag parts model nkvo
  local f="$OUT/h910_${1}_p${2}_nk${4}.$REV.log"
  GGML_GAUDI_DECODE_PARTS="$2" ./llama-bench -m "$3" -p 0 -n 128 -ngl 99 -nkvo "$4" -r 1 > "$f" 2>/dev/null
  echo "   $1 p$2 nk$4: $(grep -a tg128 "$f" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$LOG"
}
echo "  rev $REV  regime $REG" | tee -a "$LOG"
case "$REG" in
  nk1) for p in 8 10 12 14 8; do one 27b "$p" models/Qwen3.8-27B-q4.gguf 1; done ;;
  hi)  for p in 16 18 20 12; do one 27b "$p" models/Qwen3.8-27B-q4.gguf 1; done ;;
  nk0) for p in 8 12 14 16 18 8; do one 27b "$p" models/Qwen3.8-27B-q4.gguf 0; done ;;
  1b)  for p in 8 12 8; do one 1b_q4km "$p" models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf 1; done
       for p in 8 12 8; do one 1b_q8 "$p" models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf 1; done ;;
esac
echo "[h910_$REG] done" | tee -a "$LOG"
