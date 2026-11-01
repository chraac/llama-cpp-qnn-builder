#!/bin/bash
# h27: in-kernel wait (GGML_GAUDI_WAIT_KERNEL), chunk publish, arena on.
# Removes every wait_idx chunk; the consumer kernel spins on dep_idx instead.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== 1B baseline ===";  ./llama-bench -m $M1 -p 16 -n 16 -ngl 99 -nkvo 0 -r 3 | grep -E "pp16|tg16"
echo "=== 1B WAIT_KERNEL=1 ==="; GGML_GAUDI_WAIT_KERNEL=1 ./llama-bench -m $M1 -p 16 -n 16 -ngl 99 -nkvo 0 -r 3 | grep -E "pp16|tg16"
echo "=== 1B determinism, WAIT_KERNEL=1, 4 runs ==="
GGML_GAUDI_WAIT_KERNEL=1 P1_RUNS=4 P1_TOK=32 ./p1_race.sh
echo "=== 27B baseline ==="; ./llama-bench -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 3 | grep -E "pp16|tg16"
echo "=== 27B WAIT_KERNEL=1 ==="; GGML_GAUDI_WAIT_KERNEL=1 ./llama-bench -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 3 | grep -E "pp16|tg16"
