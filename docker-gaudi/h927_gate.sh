#!/bin/bash
# h927: the shipped-defaults gate -- battery + the four cells at the shipped rev.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
L="$OUT/h927_gate.$REV.log"; : > "$L"
echo "  rev $REV  battery then cells" | tee -a "$L"
./test-backend-ops test -b GAUDI0 > "$OUT/h927_battery.$REV.log" 2>&1; rc=$?
echo "battery rc=$rc: $(grep -a 'tests passed' "$OUT/h927_battery.$REV.log" | tail -1)" | tee -a "$L"
one() { # tag model nkvo ntok
  local f="$OUT/h927_${1}.$REV.log"
  ./llama-bench -m "$2" -p 0 -n "$4" -ngl 99 -nkvo "$3" -r 1 > "$f" 2>/dev/null
  echo "   $1: $(grep -a "tg$4" "$f" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$L"
}
one 27b_nk1 models/Qwen3.8-27B-q4.gguf 1 128
one 27b_nk0 models/Qwen3.8-27B-q4.gguf 0 128
one 1b_q8   models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf 1 64
one 1b_q4km models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf 1 64
echo "[h927] done" | tee -a "$L"
