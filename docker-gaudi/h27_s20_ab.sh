#!/bin/bash
# h27 item 2: S20 cross-graph pass overlap, same-binary A/B.
# GGML_GAUDI_CROSS_GRAPH=0 is the pre-S20 contract (drain at every graph).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
M27Q=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_0.gguf

echo "=== card MUL_MAT op gate (S20 on) ==="
./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1 | tail -3

echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0): CROSS_GRAPH=0 ==="
GGML_GAUDI_CROSS_GRAPH=0 ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3
echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0): CROSS_GRAPH=1 (shipped) ==="
./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3

echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1): CROSS_GRAPH=0 ==="
GGML_GAUDI_CROSS_GRAPH=0 ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3
echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1): CROSS_GRAPH=1 (shipped) ==="
./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3

echo "=== 27B Q4_0 pp8/tg8/pp32/tg16 (-nkvo 1): CROSS_GRAPH=0 ==="
GGML_GAUDI_CROSS_GRAPH=0 ./llama-bench -m $M27Q -p 8,32 -n 8,16 -ngl 99 -nkvo 1 -r 3
echo "=== 27B Q4_0 pp8/tg8/pp32/tg16 (-nkvo 1): CROSS_GRAPH=1 (shipped) ==="
./llama-bench -m $M27Q -p 8,32 -n 8,16 -ngl 99 -nkvo 1 -r 3
