#!/bin/bash
# h134 arms — the GDN flushless measurement arm, 27B pp32.
#
# The variant tree (build_gaudi_flushless_h134) is the same source as the
# control at rev 82bebac85 except the two cache calls in GDN_TOKEN. The
# variant's output is WRONG by construction — this arm prices the stalls, it
# never ships. One 27B load per container (the host budget is ~2 per process;
# each invocation is a fresh process).
#
# Engagement: the claim trace dumps one block per GDN dispatch; the 27B has 48
# delta layers, so a real pp32 graph execution names ggml_gated_delta_net_f32
# 48 times. Without the claims the tower runs on the CPU and the A/B is vacuous.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
M=models/Qwen3.8-27B-q4.gguf
BENCH() {
  env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_TRACE=1 \
    ./llama-bench -m "$M" -p 32 -n 0 -ngl 99 -nkvo 0 -r 3 -lm dio -v
}
arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h134_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}
case "${1:-}" in
  control) arm control BENCH ;;
  variant) export GGML_SCHED_DEBUG=2; arm variant BENCH ;;
  *) echo "usage: h134_probe.sh control|variant"; exit 1 ;;
esac
