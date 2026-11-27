#!/bin/bash
# h1038 -- the host block, re-censused at the closing rev.
#
# GGML_GAUDI_LAUNCH_TIMING=1 prints per-launch buckets (build, stage, compute,
# host_map, unmap, submit, wait, unmap_*), in us/launch, from gaudi-timing.h.
# This needs NO profiling build -- the buckets live in the launcher. The block
# prints twice (the first is a zeroed launcher): take the LAST block.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1038: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1038.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1038 host block rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1038_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1038_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1038_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

LOG2="$OUT/h1038_bench.$REV.log"; ERR="$OUT/h1038_bench.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M" -p 0 -n 64 -r 1 -ngl 99 -nkvo 1 -lm dio \
    > "$LOG2" 2> "$ERR"
echo "  bench rc=$?" | tee -a "$LOG"
grep -aE '^\| *tg64' "$LOG2" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$ERR" && echo "  !! FAULT" | tee -a "$LOG"

# the LAST launch block (the first is a zeroed one)
awk '/--- .*: [0-9]+ launches ---/{blk=""; n=0} {blk=blk $0 "\n"; n++} END{printf "%s", blk}' "$ERR" \
    | grep -aE '^\[gaudi-timing\]' | tee -a "$LOG"
echo "  ---" | tee -a "$LOG"
grep -a 'L10 census' "$ERR" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
grep -a 'copy bytes' "$ERR" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
echo "== h1038 done ==" | tee -a "$LOG"
