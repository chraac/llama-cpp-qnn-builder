#!/bin/bash
# L8 exactness, done properly: 27B greedy text, off / off / on.
# off-vs-off is the determinism control. If it differs, the text comparison
# cannot discriminate and the fusion's exactness rests on the argument alone.
# If it is identical and off-vs-on is identical, the fusion is exact on this model.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l8_exact.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
echo "  rev $REV" | tee -a "$LOG"

arm() { # $1 tag, $2 on|off
    local tag="$1" mode="$2" out="$OUT/l8x_$1.$REV.log" err="$OUT/l8x_$1.$REV.err"
    if [ "$mode" = on ]; then
        timeout 300 env GGML_GAUDI_RMS_NORM_SCALE=1 ./llama-cli -m "$M27" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 -nkvo --temp 0 \
            < /dev/null > "$out" 2> "$err"
    else
        timeout 300 env -u GGML_GAUDI_RMS_NORM_SCALE ./llama-cli -m "$M27" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 -nkvo --temp 0 \
            < /dev/null > "$out" 2> "$err"
    fi
    echo "   $tag rc=$? out=$(wc -c < "$out")B" | tee -a "$LOG"
}

arm off_a off
arm off_b off
arm on    on

norm() { tr -d '\r' < "$1" | sed -n '/^> /,$p' | tr -s '[:space:]' ' '; }
A="$(norm "$OUT/l8x_off_a.$REV.log")"
B="$(norm "$OUT/l8x_off_b.$REV.log")"
C="$(norm "$OUT/l8x_on.$REV.log")"
if [ -n "$A" ] && [ "$A" = "$B" ]; then echo "off vs off : IDENTICAL (deterministic)" | tee -a "$LOG";
else echo "off vs off : DIFFERS (nondeterministic -- text cannot discriminate)" | tee -a "$LOG"; fi
if [ -n "$A" ] && [ "$A" = "$C" ]; then echo "off vs on  : IDENTICAL" | tee -a "$LOG";
else echo "off vs on  : DIFFERS" | tee -a "$LOG"; fi
echo "[l8_exact] done"
