#!/bin/bash
# h26 gates: determinism with the durable arena, and the same-binary control.
# The 27B needs llama-cli's bare -nkvo plus a small context/batch to fit the
# 14 GB card host (h26 step 0: 3/3 with -c 512 -b 64 -ub 64).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== 1B Q8_0 determinism, arena ON (default)"
P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
echo "=== 1B Q8_0 determinism, arena OFF (control)"
GGML_GAUDI_IMG_ARENA=0 P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
echo "=== 27B Q4_K_P determinism, arena ON, -c 512 -b 64 -ub 64 -nkvo"
P1_MODEL=$M27 P1_RUNS=8 P1_TOK=16 ./p1_race.sh -nkvo -c 512 -b 64 -ub 64
