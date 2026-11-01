#!/bin/bash
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
echo "=== card smoke ==="
./llama-bench -m models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf -p 8 -n 8 -ngl 99 -nkvo 0 -r 1 | grep -E "pp8|tg8|error|failed"
