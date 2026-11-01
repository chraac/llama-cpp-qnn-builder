#!/bin/bash
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
echo "=== 27B decode CROSS_GRAPH=1 ==="
GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 1 2>&1 | grep -E "S20|tg16|pp16"
echo "=== 27B decode CROSS_GRAPH=0 ==="
GGML_GAUDI_CROSS_GRAPH=0 GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 1 2>&1 | grep -E "S20|tg16|pp16"
