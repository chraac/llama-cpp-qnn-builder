#!/bin/bash
# h997 -- the 1B launch/token census at the tip: one 1B Q4_K_M decode trace.
#
#   trace : one 1B decode (-n 32, BATCH=1, -nkvo 1) with the op / q8 /
#           launch-timing traces on.
set -u
[ -d /mnt/build_gaudi ] || { echo "h997: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h997.$REV.log"; : > "$LOG"
M=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

echo "== h997 1B launch census trace at $REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h997_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h997_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }

log="$OUT/h997_trace.$REV.log"; err="$OUT/h997_trace.$REV.err"
env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-cli -m "$M" -c 512 -p "The capital of France is" -n 32 --ignore-eos \
    -ngl 99 -nkvo --temp 0 -st -v > "$log" 2> "$err" < /dev/null
echo "  rc=$?" | tee -a "$LOG"
grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; exit 1; }
if grep -Eq "$FAULT_RE" "$err"; then echo "  !! FAULT" | tee -a "$LOG"; grep -Em2 "$FAULT_RE" "$err" | tee -a "$LOG"; exit 1; fi

echo "  graph_compute node lines: $(grep -ac 'graph_compute: node' "$err" || true)" | tee -a "$LOG"
echo "  [gaudi-d6] lines:         $(grep -ac 'gaudi-d6' "$err" || true)" | tee -a "$LOG"
echo "  get_tensor lines:         $(grep -ac 'get_tensor:' "$err" || true)" | tee -a "$LOG"
grep -a '\[gaudi-timing\]' "$err" | sed 's/^/   /' | tee -a "$LOG"
echo "== h997 done ==" | tee -a "$LOG"
