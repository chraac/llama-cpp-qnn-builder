#!/bin/bash
# L10 diagnosis: (a) does the ON arm hang? (b) does the census print at all?
# Every arm is under `timeout`, so a hang costs 4 minutes, not a card.
set -u
cd /mnt/build_gaudi || { echo "not in container" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l10_diag.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
echo "  rev $REV" | tee -a "$LOG"
for arm in off on; do
    log="$OUT/l10_diag_${arm}.$REV.log"
    echo "-- arm $arm" | tee -a "$LOG"
    if [ "$arm" = on ]; then
        timeout 240 env GGML_GAUDI_PASS_CACHE=1 ./llama-cli -m "$M27" -c 512 \
            -p "The capital of France is" -n 8 --ignore-eos -ngl 99 -nkvo --temp 0 \
            > "$log" 2> "$log.err"
    else
        timeout 240 env GGML_GAUDI_PASS_CACHE= ./llama-cli -m "$M27" -c 512 \
            -p "The capital of France is" -n 8 --ignore-eos -ngl 99 -nkvo --temp 0 \
            > "$log" 2> "$log.err"
    fi
    rc=$?
    echo "   rc=$rc (124 = timeout/hang)" | tee -a "$LOG"
    echo "   text: $(tr -d '\r' < "$log" | sed -n '/^> The capital/,$p' | grep -v '^\[ Prompt' | tr -s '[:space:]' ' ' | cut -c1-100)" | tee -a "$LOG"
    echo "   census: $(grep -a 'L10 census' "$log.err" | tail -1)" | tee -a "$LOG"
    echo "   err tail: $(tail -2 "$log.err" | tr '\n' ' ' | cut -c1-160)" | tee -a "$LOG"
done
echo "[l10_diag] done"
