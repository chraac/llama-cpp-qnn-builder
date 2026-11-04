#!/bin/bash
# h53 · decode-parts e2e A/B on the 1B (2026-11-04). Raw output, no grep.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
echo "ATTEST rev=$(cat build_rev.txt)"
for p in 12 16 24; do
  export GGML_GAUDI_DECODE_PARTS=$p
  echo "=== 1B Q8_0 -nkvo 0 parts=$p"
  ./llama-bench -m $M -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 2>&1 | tail -14
done
echo "E2E DONE"
