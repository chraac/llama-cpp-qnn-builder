#!/bin/bash
# h890 items 1-2 on the card: the numeric exactness rung.
#
# One process per arm, because the knob predicates are process-lifetime statics.
#   fused  : record with GGML_GAUDI_RMS_NORM_SCALE absent (the two-launch chain),
#            verify with it set (the fused hold).
#   replay : record with the pass cache OFF, verify with it ON and the same graph
#            computed 8x, so the compared run is a replay.
# A dump that is missing, mis-shaped or constant is a REFUSAL, never a PASS.
set -u
[ -d /mnt/build_gaudi ] || { echo "h890: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h890.$REV.log"; : > "$LOG"
BIN=./test-gaudi-exact-device
[ -x "$BIN" ] || { echo "  !! $BIN missing (builder registration?)" >&2; exit 1; }
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'

gate() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || { echo "  !! no attestation ($1)" >&2; return 1; }
    grep -q '\[gaudi-device\] MOCK launcher' "$1" && { echo "  !! MOCK ($1)" >&2; return 1; }
    grep -Eq "$FAULT_RE" "$1" && { echo "  !! FAULT ($1)" >&2; grep -Em2 "$FAULT_RE" "$1" >&2; return 1; }
    return 0
}

arm() { # $1 tag, $2 phase, $3 filter, $4.. env assignments
    local tag="$1"
    local phase="$2"
    local filt="$3"
    shift 3
    local log="$OUT/h890_${tag}.$REV.log"
    local err="$OUT/h890_${tag}.$REV.err"
    echo "== $tag ($phase) ==" | tee -a "$LOG"
    env "$@" GAUDI_EXACT_DUMP="$OUT/h890_dump.bin" GAUDI_EXACT_PHASE="$phase" \
        "$BIN" --gtest_filter="$filt" > "$log" 2> "$err"
    gate "$err" || return 1
    grep -aE "^\[ *RUN|^\[ *OK|^\[ *SKIPPED|^\[ *FAILED|^\[exact\]" "$log" | sed 's/^/   /' | tee -a "$LOG"
    grep -aE "L10 pass cache FINAL|chunks: [0-9]+ total|launcher: [0-9]+ launches" "$err" | tail -2 \
        | sed 's/^/   /' | tee -a "$LOG"
}

arm fused_record  record 'GaudiExactDevice.FusedNormScale' GGML_GAUDI_LAUNCH_TIMING=1
arm fused_verify  verify 'GaudiExactDevice.FusedNormScale' GGML_GAUDI_RMS_NORM_SCALE=1 GGML_GAUDI_LAUNCH_TIMING=1
arm replay_record record 'GaudiExactDevice.PreparedPassReplay' GGML_GAUDI_PASS_CACHE=
arm replay_verify verify 'GaudiExactDevice.PreparedPassReplay'
echo "[h890_exact] done" | tee -a "$LOG"
