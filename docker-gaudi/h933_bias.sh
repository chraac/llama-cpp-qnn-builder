#!/bin/bash
# h933: price the repaired bias hold -- the reshape pairing (bias_pairs accepts
# the RESHAPE between the GEMV and its ADD) plus the graph-end backstop.
#
# Knob arm: gemv_bias_on() uses env_on(), which is TRUE for any non-empty value
# (including the literal "0") and FALSE only for unset/empty. So:
#   ON  arm = GGML_GAUDI_GEMV_BIAS=0   (any non-empty value works)
#   OFF arm = GGML_GAUDI_GEMV_BIAS=    (empty assignment -- what compose forwards for unset)
# The engagement proof is the L10 census in each arm's .err: ops must fall by
# ~48/token and "holds refused" must go 6,192 -> 0.
set -u
[ -d /mnt/build_gaudi ] || { echo "h933: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h933_bias.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }

# --- canary: card alive before any 27B load ---
./gaudi-bringup smoke > "$OUT/h933_smoke.$REV.log" 2>&1
if ! grep -aqE 'gaudi-bringup: smoke OK|card: HL2' "$OUT/h933_smoke.$REV.log" || grep -aq 'MOCK' "$OUT/h933_smoke.$REV.log"; then
    echo "  !! smoke: no card attestation -- aborting" | tee -a "$LOG"; exit 2
fi
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h933_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

bench() { # tag, knob value
    local tag="$1" val="$2"
    env GGML_GAUDI_GEMV_BIAS="$val" ./llama-bench -m "$M" -p 0 -n 128 -ngl 99 -nkvo 1 -r 1 \
        > "$OUT/h933_${tag}.$REV.log" 2> "$OUT/h933_${tag}.$REV.err"
    local ts census ops holds att
    ts=$(grep -a tg128 "$OUT/h933_${tag}.$REV.log" | grep -oE '[0-9]+\.[0-9]+ ± [0-9.]+' | head -1)
    census=$(grep -a 'L10 census' "$OUT/h933_${tag}.$REV.err" | head -1)
    ops=$(printf '%s' "$census" | grep -oE '[0-9]+ ops' | head -1)
    holds=$(printf '%s' "$census" | grep -oE 'refused: [0-9]+ holds' | head -1)
    if realdev "$OUT/h933_${tag}.$REV.err"; then att=REAL; else att=MOCK/none; fi
    echo "   $tag (BIAS='$val'): tg128 ${ts:-<none>} | ${ops:-<none>} | ${holds:-<none>} | $att" | tee -a "$LOG"
}

echo "  rev $REV  27B tg128, GEMV_BIAS on('0')/off('') alternating, same binary" | tee -a "$LOG"
bench on1  0
bench off1 ""
bench off2 ""
bench on2  0

# --- exactness: the fused epilogue vs the two-launch chain, bitwise (model-free) ---
echo "== gemv_bias_perf exactness (K=5120 N=48) ==" | tee -a "$LOG"
./gaudi-bringup gemv_bias_perf > "$OUT/h933_exact.$REV.log" 2>&1
grep -aE "GEMV BIAS PERF (EXACT|arm)" "$OUT/h933_exact.$REV.log" | sed 's/^/   /' | tee -a "$LOG"

# --- battery on the ON arm ---
echo "== battery test-backend-ops test -b GAUDI0, GEMV_BIAS=0 ==" | tee -a "$LOG"
env GGML_GAUDI_GEMV_BIAS=0 ./test-backend-ops test -b GAUDI0 > "$OUT/h933_battery.$REV.log" 2>&1
nok=$(grep -ac '\[ *OK *\]' "$OUT/h933_battery.$REV.log")
nfail=$(grep -ac '\[ *FAILED *\]' "$OUT/h933_battery.$REV.log")
nsum=$(grep -aE 'tests passed|tests failed|Backend GAUDI0:' "$OUT/h933_battery.$REV.log" | tail -1)
echo "   battery: OK=$nok FAILED=$nfail | ${nsum:-<no summary>}" | tee -a "$LOG"
echo "[h933_bias] done" | tee -a "$LOG"
