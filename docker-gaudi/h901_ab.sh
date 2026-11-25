#!/bin/bash
# h901: the 1B's L10 bill, measured at the shipped defaults (L8 on), alternating.
# h894's arms ran with L8 OFF and stored nothing (128/128 mid-graph refusals),
# so the shipped arm's L10 price was never measured.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
LOG="$OUT/h901_ab.$REV.log"; : > "$LOG"
M=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
run() { # $1 tag, rest = env
  local tag="$1"; shift
  env "$@" ./llama-bench -m "$M" -p 0 -n 64 -ngl 99 -nkvo 1 -r 2 \
      > "$OUT/h901_${tag}.$REV.log" 2> "$OUT/h901_${tag}.$REV.err"
  echo "   $tag: $(grep -a tg64 "$OUT/h901_${tag}.$REV.log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1) | $(grep -a 'L10 pass cache FINAL' "$OUT/h901_${tag}.$REV.err" | sed 's/.*FINAL: //' | head -1) | census: $(grep -a 'L10 census' "$OUT/h901_${tag}.$REV.err" | sed 's/.*refused: //' | head -1)" | tee -a "$LOG"
}
echo "== 1B Q8_0 tg64, shipped defaults (L8 on), L10 on/off alternating ==" | tee -a "$LOG"
run on1
run off1  GGML_GAUDI_PASS_CACHE=0
run off2  GGML_GAUDI_PASS_CACHE=0
run on2
echo "[h901_ab] done" | tee -a "$LOG"
