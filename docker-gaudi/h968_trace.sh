#!/bin/bash
# h968 / h961 -- the copy-name census on the shipped 27B (one load, no build).
#
# Runs one short llama-cli decode with GGML_GAUDI_Q8_TRACE=1 (names every
# get_tensor, now with its device VA) and GGML_GAUDI_LAUNCH_TIMING=1 (the
# [gaudi-copy] gap lines), then reports the copy/gap line counts and any fault.
# Offline: `python -I tools/copy_census.py <the fetched log>` finds the
# 337-copy / 6,549,504 B steady window.
set -u
[ -d /mnt/build_gaudi ] || { echo "h968: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
M=models/Qwen3.8-27B-q4.gguf

./gaudi-bringup smoke > "$OUT/h968_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h968_smoke.$REV.log" || { echo "  !! smoke: no card attestation" >&2; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h968_smoke.$REV.log" | head -1) OK"

LOG="$OUT/h968_trace.$REV.log"
# `-v` is REQUIRED: the get_tensor lines are GGML_LOG_INFO and this build
# suppresses INFO without it (h759/h589's traces all pass -v).
env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-cli -m "$M" -c 512 \
    -p "Once upon a time there was a machine that could" -n 16 \
    -ngl 99 -nkvo --ignore-eos --temp 0 -st -v \
    > "$LOG" 2>&1 </dev/null
rc=$?
echo "  trace rc=$rc  log=$LOG  lines=$(wc -l < "$LOG")"
echo "  get_tensor lines: $(grep -ac 'ggml-gaudi: get_tensor:' "$LOG")"
echo "  gap lines:        $(grep -ac '\[gaudi-copy\] gap' "$LOG")"
echo "  MOCK lines:       $(grep -ac 'MOCK launcher' "$LOG")"
grep -aE 'repack: reading the weight back failed|tpc_hbw_rresp_err|not completed|no usable device' "$LOG" | head -3
exit 0
