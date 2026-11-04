#!/bin/bash
# h53 · 1B decode-parts below the item count (2026-11-04): is an idle partition
# free, or does per-op part sizing pay? -nkvo 0, so the T15 layout regime does
# not apply.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
echo "ATTEST rev=$(cat build_rev.txt)"
for p in 4 8 12; do
  export GGML_GAUDI_DECODE_PARTS=$p
  echo "=== 1B Q8_0 -nkvo 0 parts=$p"
  ./llama-bench -m $M -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 2>&1 | grep -E "pp32|tg16"
done
echo "LOWPARTS DONE"
