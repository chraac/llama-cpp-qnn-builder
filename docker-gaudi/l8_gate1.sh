#!/bin/bash
# L8 gate part 1: correctness of the fused rms_norm x scale.
# battery with the knob ON, then 1B text (cheap) and 27B text off/on.
# stdin from /dev/null: llama-cli's conversation prompt otherwise waits for input
# and looks like a hang (both arms rc=124 under timeout -- measured; -no-cnv is
# rejected by this CLI build as an invalid argument).
set -u
cd /mnt/build_gaudi || { echo "not in container" >&2; exit 1; }
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l8_gate1.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT incomplete" >&2; exit 1; }
done
echo "  rev $REV" | tee -a "$LOG"
gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then echo "  !! MOCK ($1)" >&2; return 1; fi
    if grep -Eq "$FAULT_RE" "$1"; then echo "  !! FAULT ($1)" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; fi
    return 0
}
norm() { tr -d '\r' < "$1" | sed -n '/^> /,$p' | grep -v '^\[ Prompt' | tr -s '[:space:]' ' '; }

echo "== battery, RMS_NORM_SCALE=1 ==" | tee -a "$LOG"
timeout 600 env GGML_GAUDI_RMS_NORM_SCALE=1 ./test-backend-ops -b GAUDI0 -o MUL_MAT \
    > "$OUT/l8_tbops.$REV.log" 2>&1
echo "   rc=$?" | tee -a "$LOG"
gate "$OUT/l8_tbops.$REV.log" || exit 1
grep -E 'tests passed|tests failed' "$OUT/l8_tbops.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"

text_arm() { # $1 tag, $2 on|off, $3 model
    local tag="$1" mode="$2" m="$3" log="$OUT/l8_text_${1}.$REV.log"
    if [ "$mode" = on ]; then
        timeout 300 env GGML_GAUDI_RMS_NORM_SCALE=1 ./llama-cli -m "$m" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 -nkvo --temp 0 -no-cnv \
            < /dev/null > "$log" 2> "$log.err"
    else
        timeout 300 env GGML_GAUDI_RMS_NORM_SCALE= ./llama-cli -m "$m" -c 512 \
            -p "The capital of France is" -n 24 --ignore-eos -ngl 99 -nkvo --temp 0 -no-cnv \
            < /dev/null > "$log" 2> "$log.err"
    fi
    echo "   $tag rc=$? text: $(norm "$log" | cut -c1-110)" | tee -a "$LOG"
    gate "$log.err" || return 1
    grep -aE 'fusion|fused|rms_norm_scale' "$log.err" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    return 0
}
echo "== 1B text off/on ==" | tee -a "$LOG"
text_arm 1b_off off "$MQ0" || exit 1
text_arm 1b_on  on  "$MQ0" || exit 1
a="$(norm "$OUT/l8_text_1b_off.$REV.log")"; b="$(norm "$OUT/l8_text_1b_on.$REV.log")"
[ -n "$a" ] && [ "$a" = "$b" ] && echo "1B TEXT IDENTICAL" | tee -a "$LOG" || echo "1B TEXT DIFFERS" | tee -a "$LOG"

echo "== 27B text off/on ==" | tee -a "$LOG"
text_arm 27b_off off "$M27" || exit 1
text_arm 27b_on  on  "$M27" || exit 1
a="$(norm "$OUT/l8_text_27b_off.$REV.log")"; b="$(norm "$OUT/l8_text_27b_on.$REV.log")"
[ -n "$a" ] && [ "$a" = "$b" ] && echo "27B TEXT IDENTICAL" | tee -a "$LOG" || echo "27B TEXT DIFFERS" | tee -a "$LOG"
echo "[l8_gate1] done"
