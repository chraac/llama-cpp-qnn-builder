#!/bin/bash
# L10 gate, part 2: does the model still produce the same greedy text?
set -u
[ -d /mnt/build_gaudi ] || { echo "l10t: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l10_text.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT incomplete" >&2; exit 1; }
done
echo "  rev $REV" | tee -a "$LOG"
run_arm() { # $1 tag, $2 on|off
    local tag="$1" mode="$2" log="$OUT/l10_text_${1}.$REV.log"
    echo "-- $tag (PASS_CACHE=$mode)" | tee -a "$LOG"
    if [ "$mode" = on ]; then
        GGML_GAUDI_PASS_CACHE=1 ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
            -n 32 --ignore-eos -ngl 99 -nkvo --temp 0 > "$log" 2>&1
    else
        GGML_GAUDI_PASS_CACHE= ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
            -n 32 --ignore-eos -ngl 99 -nkvo --temp 0 > "$log" 2>&1
    fi
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$log" || { echo "  !! no attestation" >&2; return 1; }
    if grep -Eq "$FAULT_RE" "$log"; then echo "  !! FAULT" >&2; grep -Em2 "$FAULT_RE" "$log" >&2; return 1; fi
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r' | sed -n 's/^.*Generation: //p' | tail -1 | tee -a "$LOG"
}
run_arm off off || exit 1
run_arm on  on  || exit 1
a="$(sed -E 's/\x1b\[[0-9;]*m//g' "$OUT/l10_text_off.$REV.log" | tr -d '\r' | sed -n 's/^.*Generation: //p' | tail -1 | tr -s '[:space:]' ' ')"
b="$(sed -E 's/\x1b\[[0-9;]*m//g' "$OUT/l10_text_on.$REV.log"  | tr -d '\r' | sed -n 's/^.*Generation: //p' | tail -1 | tr -s '[:space:]' ' ')"
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "TEXT IDENTICAL" | tee -a "$LOG"; else echo "TEXT DIFFERS" | tee -a "$LOG"; fi
echo "[l10_text] done"
