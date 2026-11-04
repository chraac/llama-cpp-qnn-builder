#!/bin/bash
# h53 · 27B decode-parts A/B (2026-11-04). All arms carry one equal-length
# env assignment, so the T15 process-layout effect cannot masquerade as a result.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M=models/Qwen3.8-27B-q4.gguf
echo "ATTEST rev=$(cat build_rev.txt)"
for p in 12 16 24; do
  export GGML_GAUDI_DECODE_PARTS=$p
  echo "=== 27B Q4_0 -nkvo 1 parts=$p"
  ./llama-bench -m $M -p 8 -n 8 -ngl 99 -nkvo 1 -r 1 2>&1 | tail -10
done
echo "E2E27 DONE"
