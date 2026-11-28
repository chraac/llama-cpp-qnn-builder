#!/bin/bash
# h1071 -- the 1B depth curve. Does the small model also collapse at depth?
#
# Same -d instrument as h1059 (this build has no -c). One load for the curve
# (-d list), then two short census arms at the ends. Host stamp on every cell.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1071: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1071.$REV.log"; : > "$LOG"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1Q4=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }

echo "== h1071 1B depth curve rev=$REV ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"

./gaudi-bringup smoke > "$OUT/h1071_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1071_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

LOG2="$OUT/h1071_curve.$REV.log"; ERR2="$OUT/h1071_curve.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M1Q8" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio -d 512,4096,16384,32768 \
    > "$LOG2" 2> "$ERR2"
echo "[curve q8 -d 512,4096,16384,32768] rc=$?" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$ERR2" && echo "  !! FAULT in curve" | tee -a "$LOG"
grep -aE 'tg128 @' "$LOG2" | tee -a "$LOG"

# Q4 non-regression arm at the shipped depth
LOG3="$OUT/h1071_q4.$REV.log"
env GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m "$M1Q4" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio \
    > "$LOG3" 2>&1
echo "[q4 short] rc=$?  $(stamp)" | tee -a "$LOG"
grep -aE '\|\s+tg128' "$LOG3" | tee -a "$LOG"

# census at the two ends (one load each, -r 1)
for d in 512 32768; do
    env GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M1Q8" -p 0 -n 128 -r 1 -ngl 99 -nkvo 1 -lm dio -d "$d" \
        > "$OUT/h1071_cen${d}.$REV.log" 2> "$OUT/h1071_cen${d}.$REV.err"
    echo "[census d=$d] rc=$?" | tee -a "$LOG"
    grep -aE 'tg128 @' "$OUT/h1071_cen${d}.$REV.log" | tee -a "$LOG"
    grep -a 'L10 census' "$OUT/h1071_cen${d}.$REV.err" | tail -1 | sed 's/^/  /' | tee -a "$LOG"
done

echo "== h1071 done ==" | tee -a "$LOG"
