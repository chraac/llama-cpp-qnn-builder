#!/bin/bash
# h922: the divisor predicate vs its own 8-arm, four cells (two containers).
#   arg nk13 = 27B nk1 pred/p8/p8/pred + 27B nk0 pred/p8
#   arg 1b   = 1B Q8_0 pred/p8/p8/pred + 1B Q4_K_M pred/p8
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
LOG="$OUT/h922_${1:-nk13}.$REV.log"; : > "$LOG"
one() { # tag model nkvo ntok parts(empty=predicate)
  local tag=$1 m=$2 nk=$3 nt=$4 parts=$5
  if [ -n "$parts" ]; then export GGML_GAUDI_DECODE_PARTS="$parts"; else unset GGML_GAUDI_DECODE_PARTS; fi
  local f="$OUT/h922_${tag}.$REV.log"
  ./llama-bench -m "$m" -p 0 -n "$nt" -ngl 99 -nkvo "$nk" -r 1 > "$f" 2>/dev/null
  local t=$(grep -a "tg$nt" "$f" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)
  echo "   $tag parts=${parts:-pred}: $t" | tee -a "$LOG"
}
echo "  rev $REV  predicate vs 8, in-container pairs" | tee -a "$LOG"
case "${1:-nk13}" in
nk13)
  echo "== 27B nk1 ==" | tee -a "$LOG"
  one 27b_nk1_pred  "$M27" 1 128 "";  one 27b_nk1_p8  "$M27" 1 128 8
  one 27b_nk1_p8b   "$M27" 1 128 8;   one 27b_nk1_pred2 "$M27" 1 128 ""
  echo "== 27B nk0 ==" | tee -a "$LOG"
  one 27b_nk0_pred  "$M27" 0 128 "";  one 27b_nk0_p8  "$M27" 0 128 8
  ;;
1b)
  echo "== 1B Q8_0 ==" | tee -a "$LOG"
  one 1b_q8_pred  "$M1"  1 64 "";  one 1b_q8_p8  "$M1"  1 64 8
  one 1b_q8_p8b   "$M1"  1 64 8;   one 1b_q8_pred2 "$M1" 1 64 ""
  echo "== 1B Q4_K_M ==" | tee -a "$LOG"
  one 1b_q4km_pred "$M1K" 1 64 ""; one 1b_q4km_p8 "$M1K" 1 64 8
  ;;
esac
echo "[h922_$1] done" | tee -a "$LOG"
