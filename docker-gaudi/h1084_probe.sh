#!/bin/bash
# h1084 -- the depth batch/turn question: pp16384 and its -b/-ub sensitivity.
#
# Every depth cell this round is -p 0 (decode). A 16K chat turn is one fill
# (pp16384) + the generated tokens. This measures the fill and whether the
# prefill batch size moves it, then composes the turn share with h1059's
# 3.28 t/s decode at d16384.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1084: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1084.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM|no usable device|segmentation'
stamp() { echo "host: load $(awk '{print $1}' /proc/loadavg)  $(grep MemAvailable /proc/meminfo)"; }

echo "== h1084 16K fill rev=$REV ==" | tee -a "$LOG"
echo "  $(stamp)" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h1084_smoke.$REV.log" 2>&1
grep -aq 'card: HL' "$OUT/h1084_smoke.$REV.log" || { echo "  !! smoke: no attestation" | tee -a "$LOG"; exit 2; }
echo "  smoke OK" | tee -a "$LOG"

# policy arm: knobs UNSET (defaults 2048/512), fill only
LP="$OUT/h1084_pp_policy.$REV.log"; EP="$OUT/h1084_pp_policy.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio \
    > "$LP" 2> "$EP"
rcp=$?
echo "[pp16384 policy(unset)] rc=$rcp  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$EP" && echo "  !! FAULT policy" | tee -a "$LOG"
grep -aE '\|\s+pp16384' "$LP" | tee -a "$LOG"

# larger batch arm
LB="$OUT/h1084_pp_big.$REV.log"; EB="$OUT/h1084_pp_big.$REV.err"
env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 16384 -n 0 -r 1 -ngl 99 -nkvo 1 -lm dio \
    -b 4096 -ub 1024 > "$LB" 2> "$EB"
rcb=$?
echo "[pp16384 -b4096 -ub1024] rc=$rcb  $(stamp)" | tee -a "$LOG"
grep -Eq "$FAULT_RE" "$EB" && echo "  !! FAULT big" | tee -a "$LOG"
grep -aE '\|\s+pp16384' "$LB" | tee -a "$LOG"

echo "== h1084 done ==" | tee -a "$LOG"
