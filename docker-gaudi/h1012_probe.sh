#!/bin/bash
# h1012 -- the exact rung's discriminator: three columns plus a plant.
#
#   anchor  : sweep=1 (the h971 anchor; the plane's own 48 words)
#   bar     : sweep=4096 (the old 1e-6 bar's regime)
#   plant   : sweep=1 + GEMV_BIAS_PERTURB=0:0:4 -- a 4-ulp plant at ONE word.
#             The planted arm MUST show max_ulp_ref >= 4; an arm that reads ~0
#             has not perturbed the pinned quantity.
#
# Each arm is record-then-verify in one process pair, so the reference is the
# CPU two-launch chain on the same operands -- not a double-precision model.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1012: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1012.$REV.log"; : > "$LOG"

./gaudi-bringup smoke > "$OUT/h1012_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1012_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }

arm() { # tag sweep perturb
    local tag="$1" n="$2" pert="${3:-}"
    local d="$OUT/h1012_${tag}.dump"
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP="$n" \
        ./test-gaudi-exact-device --gtest_filter='GaudiExactDevice.BiasSoftplusScale' \
        > "$OUT/h1012_${tag}_rec.$REV.log" 2>&1
    echo "  [$tag] record rc=$?" | tee -a "$LOG"
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=verify GGML_GAUDI_GEMV_SP=1 \
        GGML_GAUDI_GEMV_BIAS_PERTURB="$pert" GAUDI_EXACT_SWEEP="$n" \
        ./test-gaudi-exact-device --gtest_filter='GaudiExactDevice.BiasSoftplusScale' \
        > "$OUT/h1012_${tag}_ver.$REV.log" 2>&1
    echo "  [$tag] verify rc=$?" | tee -a "$LOG"
    grep -aE '\[exact\] bias-softplus-scale (sweep|plant)' "$OUT/h1012_${tag}_ver.$REV.log" | sed 's/^/   /' | tee -a "$LOG"
}

echo "== h1012 at $REV ==" | tee -a "$LOG"
arm anchor 1
arm bar 4096
arm plant 1 0:0:4
echo "== done ==" | tee -a "$LOG"
