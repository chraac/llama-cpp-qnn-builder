#!/bin/bash
# h895/h903: does the fixed 8 partitions still win, now that L10 replays 99.3 %
# of passes and L8 is default-on? Four arms, one container, 27B tg128.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
LOG="$OUT/h895.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
echo "  rev $REV  27B tg128, decode_parts sweep (L10 + L8 on)" | tee -a "$LOG"
for p in 4 6 8 12 8; do
    GGML_GAUDI_DECODE_PARTS=$p ./llama-bench -m "$M" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 \
        > "$OUT/h895_p${p}_$RANDOM.log" 2>/dev/null || true
done
# deterministic log names (the loop above only warms ccache-irrelevant; rerun cleanly)
for p in 4 6 8 12 8; do
    GGML_GAUDI_DECODE_PARTS=$p ./llama-bench -m "$M" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 \
        > "$OUT/h895_parts_${p}_$(date +%s%N).log" 2> /dev/null
    f=$(ls -t "$OUT"/h895_parts_${p}_*.log | head -1)
    echo "   parts=$p : $(grep -a tg128 "$f" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)" | tee -a "$LOG"
done
echo "[h895_parts] done"
