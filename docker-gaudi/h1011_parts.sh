#!/bin/bash
# h1011 item 1 -- the per-shape parts sweep on the 27B (fills the missing
# @16/@24 columns; the record has @1/@8/@12 only).
#
#   parts <p> [p]   one llama-bench run per GGML_GAUDI_TPC_PARTS, 2 tokens,
#                   BATCH=0 + PERF_LOGGER so the per-op spans carry shape.
#   H3-dead: the 24-item shape (12288) at parts=24 beats @8 by >= 1.4x.
#   Falsifier: flat across the arms -> the cap is per-launch/shared and no
#   parts policy can recover it.
# NOTE: <= 2 x 27B per invocation (the card host has 14 GB RAM).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1011parts: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1011parts.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

realdev() { grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }
gate() {
    realdev "$1" || { echo "  !! no card attestation ($1)" | tee -a "$LOG"; return 1; }
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT ($1)" | tee -a "$LOG"
        grep -Em2 "$FAULT_RE" "$1" | tee -a "$LOG"; return 1
    fi
    return 0
}

cell() { # parts
    local p="$1"
    local log="$OUT/h1011parts_p${p}.$REV.log" err="$OUT/h1011parts_p${p}.$REV.err"
    env GGML_GAUDI_TPC_PARTS="$p" GGML_GAUDI_BATCH=0 GGML_GAUDI_PERF_LOGGER=1 \
        ./llama-bench -m "$M" -p 16 -n 2 -r 1 -lm dio -ngl 99 -nkvo 1 > "$log" 2> "$err"
    echo "  [h1011 parts=$p] rc=$?" | tee -a "$LOG"
    gate "$err" || return 1
    grep -aE '\| *(pp16|tg2) *\|' "$log" | sed 's/^/   /' | tee -a "$LOG"
}

[ -d /mnt/build_gaudi ] || exit 1
./gaudi-bringup smoke > "$OUT/h1011parts_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h1011parts_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }
echo "== h1011 parts sweep at $REV ==" | tee -a "$LOG"
for p in "$@"; do cell "$p" || exit 1; done
echo "== done ==" | tee -a "$LOG"
