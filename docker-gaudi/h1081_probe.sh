#!/bin/bash
# h1081 -- the 1B depth knee: fine ladder, single-token vs 128-token, Q8 + Q4.
#
# One Q8 load crosses -n {1,128} x -d {0,128,256,512,1024,2048,4096}; the -n 1
# arm is the single-token decode latency at each depth, the -n 128 arm is the
# rate. The filled KV excludes itself from tg (the fill is the prompt phase),
# so if -n 1 already leaves the 0.70 % band at d512 the drop is per-token
# attention; if only -n 128 drops it, the knee is generation-internal.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1081: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1081.$REV.log"; : > "$LOG"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }

echo "== h1081 1B depth knee rev=$REV ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1081_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1081_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke OK (card attested)" | tee -a "$LOG"

LOG1="$OUT/h1081_q8_ladder.$REV.log"; ERR1="$OUT/h1081_q8_ladder.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M1Q8" -p 0 -n 1,128 -r 20 -ngl 99 -nkvo 1 -lm dio \
    -d 0,128,256,512,1024,2048,4096 > "$LOG1" 2> "$ERR1"
rc1=$?
echo "[q8 ladder -n 1,128 -d 0..4096] rc=$rc1  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$ERR1" && echo "  !! FAULT in q8 ladder" | tee -a "$LOG"
grep -aE '\|\s+(tg|pp)[0-9]+ @ d' "$LOG1" | tee -a "$LOG"

LOG2="$OUT/h1081_q4_knee.$REV.log"; ERR2="$OUT/h1081_q4_knee.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M1Q4" -p 0 -n 1,128 -r 10 -ngl 99 -nkvo 1 -lm dio \
    -d 128,512,2048 > "$LOG2" 2> "$ERR2"
rc2=$?
echo "[q4 knee -n 1,128 -d 128,512,2048] rc=$rc2  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$ERR2" && echo "  !! FAULT in q4 knee" | tee -a "$LOG"
grep -aE '\|\s+(tg|pp)[0-9]+ @ d' "$LOG2" | tee -a "$LOG"

echo "== h1081 done ==" | tee -a "$LOG"
