#!/bin/bash
# h136 arms: the one-context pp512 anchor, the two-context control, and a
# default-off canary for h133's opt-in flip. Two 27B loads in one container is
# the host budget; each arm is a fresh process.
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT"
arm() {
  name=$1
  shift
  echo "=== arm $name ==="
  "$@" 2>&1 | tee "$OUT/h136_${name}.${REV}.log"
  st=${PIPESTATUS[0]}
  echo "=== arm $name exit $st ==="
  return 0
}
M=models/Qwen3.8-27B-q4.gguf
arm default_off ./llama-bench -m models/1B-F16.gguf -p 512 -n 0 -ngl 99 -nkvo 1 -r 1 -lm dio -v
arm one env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_Q8_TRACE=1   ./llama-bench -m "$M" -p 512 -n 0 -ngl 99 -nkvo 1 -r 1 -lm dio -v
arm two env GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_Q8_TRACE=1   ./llama-bench -m "$M" -p 32,512 -n 0 -ngl 99 -nkvo 1 -r 1 -lm dio -v
echo "=== h136 done ==="
