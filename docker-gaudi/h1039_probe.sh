#!/bin/bash
# h1039 -- the -nkvo 0 regime's own census, for the regime table.
#
# Policy arm (every knob unset), 27B, -nkvo 0: one trace run so copy_census.py
# can name the regime's copies. The regime table itself comes from h1028
# (the fusion's two prices) and h1030 (both regimes at the closing rev).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1039: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1039.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'

echo "== h1039 -nkvo 0 regime census rev=$REV ==" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1039_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1039_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke: $(grep -aoE 'card: HL[0-9]+' "$OUT/h1039_smoke.$REV.log" | head -1) OK" | tee -a "$LOG"

log="$OUT/h1039_nk0.$REV.log"
env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-cli -m "$M" -c 512 \
    -p "Once upon a time there was a machine that could" -n 24 \
    -ngl 99 -nkvo 0 -st --ignore-eos --temp 0 -v \
    > "$log" 2>&1 </dev/null
echo "  nk0 rc=$?" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$log" && echo "  !! FAULT" | tee -a "$LOG"
echo "  get_tensor=$(grep -ac 'ggml-gaudi: get_tensor:' "$log")  gap=$(grep -ac '\[gaudi-copy\] gap' "$log")  MOCK=$(grep -ac 'MOCK launcher' "$log")" | tee -a "$LOG"
grep -aE 'eval time' "$log" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
grep -a 'L10 census' "$log" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
echo "== h1039 done ==" | tee -a "$LOG"
