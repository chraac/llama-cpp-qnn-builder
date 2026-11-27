#!/bin/bash
# h1025 -- the exact rung, made to fail in the dimension it pins.
#
# Three arms, each a record then a verify process (the knob predicates are
# process-lifetime statics):
#   anchor : sweep=1, unperturbed        -> max_ulp_ref 0, max_abs 0
#   bar    : sweep=4096, unperturbed     -> max_abs 2^-19, finite max_ulp_ref < 16, floor + excl printed
#   plant  : sweep=1 + GAUDI_EXACT_PLANT_ULPS=4 -> the pinned column moves by EXACTLY 4 ulp
#
# The plant is the in-test one (the plan's sanctioned fallback): GEMV_BIAS_PERTURB
# cannot reach the pinned word -- it bumps the BIAS while the rung pins an OUTPUT
# word, so y = softplus(gemv+bias)*scale moves sub-1:1.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1025: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1025.$REV.log"; : > "$LOG"
BIN=./test-gaudi-exact-device
[ -x "$BIN" ] || { echo "  !! $BIN missing" | tee -a "$LOG"; exit 1; }
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'

attest() { # file
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" | tee -a "$LOG"; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK ($1)" | tee -a "$LOG"; return 1; }
    return 0
}

arm() { # tag sweep [extra env...]
    local tag="$1" n="$2"; shift 2
    local d="$OUT/h1025_$tag.dump"
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP="$n" \
        "$BIN" --gtest_filter='GaudiExactDevice.BiasSoftplusScale' \
        > "$OUT/h1025_${tag}_rec.log" 2>&1
    echo "[$tag] record rc=$?" | tee -a "$LOG"
    env GAUDI_EXACT_DUMP="$d" GAUDI_EXACT_PHASE=verify GGML_GAUDI_GEMV_SP=1 GAUDI_EXACT_SWEEP="$n" "$@" \
        "$BIN" --gtest_filter='GaudiExactDevice.BiasSoftplusScale' \
        > "$OUT/h1025_${tag}_ver.log" 2>&1
    local rc=$?
    echo "[$tag] verify rc=$rc" | tee -a "$LOG"
    grep -Eq "$FAULT_RE" "$OUT/h1025_${tag}_ver.log" && echo "  !! FAULT in $tag" | tee -a "$LOG"
    grep -aE '\[exact\] (plant|bias-softplus-scale)' "$OUT/h1025_${tag}_ver.log" | sed 's/^/   /' | tee -a "$LOG"
    return $rc
}

arm anchor 1
arm bar 4096
arm plant 1 GAUDI_EXACT_PLANT_ULPS=4
echo "== h1025 done ==" | tee -a "$LOG"
