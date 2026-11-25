#!/bin/bash
# L8 second-model gate: 1B greedy text, knob off vs on. Cheap, and it is the
# check that would expose the fusion's one unguarded assumption (the norm output
# has exactly one consumer) on a graph other than qwen3.5.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l8_1b.$REV.log"; : > "$LOG"
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
echo "  rev $REV" | tee -a "$LOG"

arm() { # $1 tag, $2 on|off
    local tag="$1" mode="$2" out="$OUT/l8_1b_$1.$REV.log" err="$OUT/l8_1b_$1.$REV.err"
    if [ "$mode" = on ]; then
        timeout 240 env GGML_GAUDI_RMS_NORM_SCALE=1 ./llama-cli -m "$MQ0" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 --temp 0 \
            < /dev/null > "$out" 2> "$err"
    else
        timeout 240 env -u GGML_GAUDI_RMS_NORM_SCALE ./llama-cli -m "$MQ0" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 --temp 0 \
            < /dev/null > "$out" 2> "$err"
    fi
    local rc=$?
    echo "-- $tag rc=$rc out=$(wc -c < "$out")B err=$(wc -c < "$err")B" | tee -a "$LOG"
    echo "   err1: $(head -2 "$err" | tr '\n' ' ' | cut -c1-120)" | tee -a "$LOG"
    echo "   text: $(tr -d '\r' < "$out" | sed -n '/^> /,$p' | tr -s '[:space:]' ' ' | cut -c1-110)" | tee -a "$LOG"
}
arm off_a off
arm off_b off
arm on   on
a="$(tr -d '\r' < "$OUT/l8_1b_off.$REV.log" | sed -n '/^> /,$p' | tr -s '[:space:]' ' ')"
b="$(tr -d '\r' < "$OUT/l8_1b_on.$REV.log"  | sed -n '/^> /,$p' | tr -s '[:space:]' ' ')"
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "1B TEXT IDENTICAL" | tee -a "$LOG"; else echo "1B TEXT DIFFERS" | tee -a "$LOG"; fi
echo "[l8_1b] done"
