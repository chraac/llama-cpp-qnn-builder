#!/bin/bash
# h27 profile: where the 27B's decode token actually goes (GGML_GAUDI_PROFILE).
# Needs the GGML_GAUDI_PROFILING=on build.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

echo "=== 27B decode profile (S20 on) ==="
GGML_GAUDI_PROFILE=/mnt/run_logs/gaudi/prof_27b_s20.csv \
    ./llama-bench -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 1 2>&1 | grep -E "tg16|pp16"
echo "=== 27B decode profile (S20 off) ==="
GGML_GAUDI_CROSS_GRAPH=0 GGML_GAUDI_PROFILE=/mnt/run_logs/gaudi/prof_27b_s20off.csv \
    ./llama-bench -m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 1 2>&1 | grep -E "tg16|pp16"
echo "=== 1B decode profile (S20 on) ==="
GGML_GAUDI_PROFILE=/mnt/run_logs/gaudi/prof_1b_s20.csv \
    ./llama-bench -m $M1 -p 16 -n 16 -ngl 99 -nkvo 0 -r 1 2>&1 | grep -E "tg16|pp16"
