#!/bin/bash
# h53 · 27B decode-parts A/B at -nkvo 0 (2026-11-04). h54's -nkvo 0 config
# (CLAIM_EXTRA + CLAIM_DELTA) held constant across arms.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1
M=models/Qwen3.8-27B-q4.gguf
echo "ATTEST rev=$(cat build_rev.txt)"
for p in 12 16 24; do
  export GGML_GAUDI_DECODE_PARTS=$p
  echo "=== 27B Q4_0 -nkvo 0 parts=$p"
  ./llama-bench -m $M -p 32 -n 16 -ngl 99 -nkvo 0 -r 1 2>&1 | tail -8
done
echo "E2E27B0 DONE"
