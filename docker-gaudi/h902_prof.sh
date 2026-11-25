#!/bin/bash
# h902: the host bill after both flips -- the five buckets, 27B tg64, CSV.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
CSV="$OUT/h902_profile.$REV.csv"
LOG="$OUT/h902.$REV.log"; : > "$LOG"
GGML_GAUDI_PROFILE="$CSV" ./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 0 -n 64 -ngl 99 -nkvo 1 -r 1 \
    > "$OUT/h902_bench.$REV.log" 2> "$OUT/h902.err.$REV.log"
echo "  rev $REV  27B tg64, GGML_GAUDI_PROFILE csv" | tee -a "$LOG"
echo "  tg64:  $(grep -a tg64 "$OUT/h902_bench.$REV.log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$LOG"
echo "  csv rows: $(wc -l < "$CSV" 2>/dev/null || echo 0)" | tee -a "$LOG"
echo "  L10:   $(grep -a 'L10 pass cache FINAL' "$OUT/h902.err.$REV.log" | sed 's/.*FINAL: //')" | tee -a "$LOG"
