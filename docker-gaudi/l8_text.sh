#!/bin/bash
# L8: is the fused rms_norm x scale bit-identical on the model that matters?
# Two arms, 27B, greedy, stdin from /dev/null (the conversation prompt otherwise
# waits for input and looks like a hang), everything under timeout.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l8_text.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
echo "  rev $REV" | tee -a "$LOG"
arm() { # $1 tag, $2 on|off
    local tag="$1" mode="$2" out="$OUT/l8t_${1}.$REV.log" err="$OUT/l8t_${1}.$REV.err"
    if [ "$mode" = on ]; then
        timeout 300 env GGML_GAUDI_RMS_NORM_SCALE=1 ./llama-cli -m "$M27" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 -nkvo --temp 0 \
            < /dev/null > "$out" 2> "$err"
    else
        timeout 300 env -u GGML_GAUDI_RMS_NORM_SCALE ./llama-cli -m "$M27" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 -nkvo --temp 0 \
            < /dev/null > "$out" 2> "$err"
    fi
    local rc=$?
    echo "-- $tag rc=$rc out=$(wc -c < "$out")B err=$(wc -c < "$err")B" | tee -a "$LOG"
    echo "   err1: $(head -1 "$err" | cut -c1-100)" | tee -a "$LOG"
    echo "   text: $(tr -d '\r' < "$out" | sed -n '/^> /,$p' | grep -v '^\[ Prompt' | tr -s '[:space:]' ' ' | cut -c1-120)" | tee -a "$LOG"
    echo "   fused: $(grep -ac 'rms_norm_scale' "$err") line(s)" | tee -a "$LOG"
}
arm off off
arm on  on
a="$(tr -d '\r' < "$OUT/l8t_off.$REV.log" | sed -n '/^> /,$p' | grep -v '^\[ Prompt' | tr -s '[:space:]' ' ')"
b="$(tr -d '\r' < "$OUT/l8t_on.$REV.log"  | sed -n '/^> /,$p' | grep -v '^\[ Prompt' | tr -s '[:space:]' ' ')"
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "TEXT IDENTICAL" | tee -a "$LOG"; else echo "TEXT DIFFERS" | tee -a "$LOG"; fi
echo "[l8_text] done"
