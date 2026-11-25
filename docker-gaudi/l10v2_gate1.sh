#!/bin/bash
# L10 v2 gate, part 1: correctness under the cache.
#   battery with the cache ON (532/532 is the bar), then 27B greedy text off/on.
# Two 27B loads is the per-invocation budget on the 14 GB host.
set -u
[ -d /mnt/build_gaudi ] || { echo "l10v2: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/l10v2_gate1.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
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
echo "== battery, PASS_CACHE=1 ==" | tee -a "$LOG"
GGML_GAUDI_PASS_CACHE=1 ./test-backend-ops -b GAUDI0 -o MUL_MAT > "$OUT/l10v2_tbops.$REV.log" 2>&1
gate "$OUT/l10v2_tbops.$REV.log" || exit 1
grep -E 'tests passed|tests failed' "$OUT/l10v2_tbops.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
    grep -aE 'L10 census|gaudi-pass-cache' "$log.err" | tail -3 | sed 's/^/   /' | tee -a "$LOG"

norm() { # $1 = stdout log -> the generated text only
    # Spinner and the '[ Prompt: ... ]' timing line are BOTH on stdout; the
    # spinner precedes the prompt, so slice from the prompt and drop the rest.
    tr -d '\r' < "$1" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n '/^> The capital of France is/,$p' \
        | grep -v '^\[ Prompt:' | grep -v '^> *$' | grep -v '^Exiting' \
        | tr -s '[:space:]' ' '
}
text_arm() { # $1 tag, $2 on|off
    local tag="$1" mode="$2" log="$OUT/l10v2_text_${1}.$REV.log"
    if [ "$mode" = on ]; then
        GGML_GAUDI_PASS_CACHE=1 ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
            -n 32 --ignore-eos -ngl 99 -nkvo --temp 0 > "$log" 2> "$log.err"
    else
        GGML_GAUDI_PASS_CACHE= ./llama-cli -m "$M27" -c 512 -p "The capital of France is" \
            -n 32 --ignore-eos -ngl 99 -nkvo --temp 0 > "$log" 2> "$log.err"
    fi
    gate "$log.err" || return 1
    echo "   text: $(norm "$log" | cut -c1-160)" | tee -a "$LOG"
    grep -aE 'L10 census|gaudi-pass-cache' "$log.err" | tail -3 | sed 's/^/   /' | tee -a "$LOG"
}
echo "== 27B text, off then on ==" | tee -a "$LOG"
text_arm off off || exit 1
text_arm on  on  || exit 1
a="$(norm "$OUT/l10v2_text_off.$REV.log")"
b="$(norm "$OUT/l10v2_text_on.$REV.log")"
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "TEXT IDENTICAL" | tee -a "$LOG"; else echo "TEXT DIFFERS" | tee -a "$LOG"; fi
echo "[l10v2_gate1] done"
