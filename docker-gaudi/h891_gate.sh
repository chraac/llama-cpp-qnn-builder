#!/bin/bash
# h891 — verify the SHIPPED default of the prepared pass.
#
# The compose resolves an unset GGML_GAUDI_PASS_CACHE to "1" (${VAR-1}), so the
# lever ships without a predicate change. What is still owed is the gate the
# plan asked for: the default vs the opt-out, in one container, with the
# battery on the same binary.
#
#   arm 1  no env prefix      -> the container inherits compose's value (1)
#          (do NOT use `env -u`: that strips compose's value and measures the
#           wrong arm -- the first version of this script did exactly that)
#   arm 2  GGML_GAUDI_PASS_CACHE=0 -> the literal "0" the predicate reads as off
#   arm 3  no env at all      -> arm 1 again, to catch an ordering artifact
#
# Three sequential 27B loads; each frees before the next.
set -u
[ -d /mnt/build_gaudi ] || { echo "h891: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h891.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT incomplete" >&2; exit 1; }
done
echo "  rev $REV  h891 default-vs-opt-out" | tee -a "$LOG"

gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK ($1)" >&2; return 1; }
    grep -Eq "$FAULT_RE" "$1" && { echo "  !! FAULT ($1)" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; }
    return 0
}

echo "== battery, default env (no PASS_CACHE set) ==" | tee -a "$LOG"
./test-backend-ops -b GAUDI0 -o MUL_MAT \
    > "$OUT/h891_tbops.$REV.log" 2>&1
gate "$OUT/h891_tbops.$REV.log" || exit 1
grep -aE 'tests passed|tests failed' "$OUT/h891_tbops.$REV.log" | tail -1 | sed 's/^/   /' | tee -a "$LOG"

i=0
for mode in default off default; do
    i=$((i + 1))
    log="$OUT/h891_arm${i}_${mode}.$REV.log"
    err="$OUT/h891_arm${i}_${mode}.$REV.err"
    case "$mode" in
        default) ./llama-bench -m "$M27" -p 0 -n 128 \
                     -ngl 99 -nkvo 1 -r 1 > "$log" 2> "$err" ;;
        off)     GGML_GAUDI_PASS_CACHE=0 ./llama-bench -m "$M27" -p 0 -n 128 \
                     -ngl 99 -nkvo 1 -r 1 > "$log" 2> "$err" ;;
    esac
    gate "$err" || exit 1
    ts=$(grep -a "tg128" "$log" | grep -oE '[0-9]+\.[0-9]+ ±' | head -1)
    line=$(grep -a "L10 pass cache FINAL" "$err" | tail -1)
    if [ -n "$line" ]; then cache="ENGAGED  $line"; else cache="absent (cache off)"; fi
    echo "   arm $i $mode: ${ts:-no t/s}  | $cache" | tee -a "$LOG"
done
echo "[h891_gate] done"
