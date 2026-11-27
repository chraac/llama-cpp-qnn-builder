#!/bin/bash
# h991 -- the per-pass launch census at the tip: one 27B decode trace.
#
#   trace : one 27B Q4_0 decode (-n 32, BATCH=1, -nkvo 1) with the op / q8 /
#           launch-timing traces on; the log is the census input.
#
# Readout: graph_compute count, [gaudi-d6] lines, and the [gaudi-timing] deps /
# WAR / chunks rows. No profiler CSV (that needs -DGGML_GAUDI_PROFILING=on).
set -u
[ -d /mnt/build_gaudi ] || { echo "h991: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h991.$REV.log"; : > "$LOG"
M=models/Qwen3.8-27B-q4.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

echo "== h991 launch census trace at $REV ==" | tee -a "$LOG"
./gaudi-bringup smoke > "$OUT/h991_smoke.$REV.log" 2>&1
grep -aqE 'card: HL2' "$OUT/h991_smoke.$REV.log" || { echo "  !! smoke" | tee -a "$LOG"; exit 2; }

log="$OUT/h991_trace.$REV.log"; err="$OUT/h991_trace.$REV.err"
TRACE_ENV=(GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1)
if [ "${1:-}" = "lt" ]; then
    # control: LAUNCH_TIMING only, to test whether the trace knobs change the
    # batching carrier (S20/L10 must be > 0 for the census to be the shipped path)
    log="$OUT/h991_lt.$REV.log"; err="$OUT/h991_lt.$REV.err"
    TRACE_ENV=(GGML_GAUDI_LAUNCH_TIMING=1)
fi
if [ "${1:-}" = "op" ]; then
    # isolate: OP_TRACE only (no Q8_TRACE), to see whether the per-pass table
    # can coexist with the batching telemetry
    log="$OUT/h991_op.$REV.log"; err="$OUT/h991_op.$REV.err"
    TRACE_ENV=(GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1)
fi
env "${TRACE_ENV[@]}" \
    ./llama-cli -m "$M" -c 512 -p "The capital of France is" -n 32 --ignore-eos \
    -ngl 99 -nkvo --temp 0 -st -v > "$log" 2> "$err" < /dev/null
echo "  rc=$?" | tee -a "$LOG"
grep -aq '\[gaudi-device\] hlthunk launcher: card' "$err" || { echo "  !! no attestation" | tee -a "$LOG"; exit 1; }
if grep -Eq "$FAULT_RE" "$err"; then echo "  !! FAULT" | tee -a "$LOG"; grep -Em2 "$FAULT_RE" "$err" | tee -a "$LOG"; exit 1; fi

echo "  graph_compute lines: $(grep -ac 'graph_compute: node' "$err" || true)" | tee -a "$LOG"
echo "  [gaudi-d6] lines:   $(grep -ac 'gaudi-d6' "$err" || true)" | tee -a "$LOG"
echo "  get_tensor lines:   $(grep -ac 'get_tensor:' "$err" || true)" | tee -a "$LOG"
echo "  [gaudi-op] lines:   $(grep -ac 'gaudi-op' "$err" || true)" | tee -a "$LOG"
grep -a '\[gaudi-timing\]' "$err" | sed 's/^/   /' | tee -a "$LOG"
echo "== h991 done ==" | tee -a "$LOG"
