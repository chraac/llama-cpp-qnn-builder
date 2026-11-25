#!/bin/bash
# h912: price the shipped GEMV_BIAS hold. The op census is the population count.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
LOG="$OUT/h912_bias.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
run() {
  local tag="$1"; shift
  env "$@" ./llama-bench -m "$M" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 \
    > "$OUT/h912_${tag}.$REV.log" 2> "$OUT/h912_${tag}.$REV.err"
  local ts=$(grep -a tg128 "$OUT/h912_${tag}.$REV.log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)
  local ln=$(grep -a 'L10 census' "$OUT/h912_${tag}.$REV.err" | head -1 | sed 's/.*submitted //')
  echo "   $tag: $ts | $ln" | tee -a "$LOG"
}
echo "  rev $REV  27B tg128, GEMV_BIAS on/off alternating (env_on: the off arm is EMPTY)" | tee -a "$LOG"
run on1  GGML_GAUDI_GEMV_BIAS=1
run off1 GGML_GAUDI_GEMV_BIAS=
run off2 GGML_GAUDI_GEMV_BIAS=
run on2  GGML_GAUDI_GEMV_BIAS=1
echo "[h912] done" | tee -a "$LOG"
