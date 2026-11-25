#!/bin/bash
# h908: price the per-pass key fold -- the one hash L10 pays even on a replay.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
LOG="$OUT/h908_fold.$REV.log"; : > "$LOG"
GGML_GAUDI_FOLD_TIME=1 ./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 \
    > "$OUT/h908_bench.$REV.log" 2> "$OUT/h908_fold.$REV.err"
echo "  rev $REV  27B tg128, FOLD_TIME on" | tee -a "$LOG"
echo "  fold:  $(grep -a 'gaudi-fold' "$OUT/h908_fold.$REV.err")" | tee -a "$LOG"
echo "  tg128: $(grep -a tg128 "$OUT/h908_bench.$REV.log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$LOG"
echo "  L10:   $(grep -a 'L10 pass cache FINAL' "$OUT/h908_fold.$REV.err" | sed 's/.*FINAL: //')" | tee -a "$LOG"
