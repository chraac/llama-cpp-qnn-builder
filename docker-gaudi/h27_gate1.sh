#!/bin/bash
# h27 gate, part 1: op gate, the S20 A/B on both models, and the 1B
# determinism arm. The 27B determinism arm is a separate run (it wedges the
# 14 GB card host when it is stacked behind six 16.68 GiB loads).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== card MUL_MAT op gate ==="
./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1 | tail -3

echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0): CROSS_GRAPH=0 ==="
GGML_GAUDI_CROSS_GRAPH=0 ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 | grep -E "pp32|tg16"
echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0): CROSS_GRAPH=1 (shipped) ==="
./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 | grep -E "pp32|tg16"
echo "=== 1B Q4_K_M pp32/tg16 (-nkvo 0), control ==="
./llama-bench -m $M1K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 | grep -E "pp32|tg16"

echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1): CROSS_GRAPH=0 ==="
GGML_GAUDI_CROSS_GRAPH=0 ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3 | grep -E "pp32|tg16"
echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1): CROSS_GRAPH=1 (shipped) ==="
./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3 | grep -E "pp32|tg16"

echo "=== 1B Q8_0 determinism, 8 runs ==="
P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
