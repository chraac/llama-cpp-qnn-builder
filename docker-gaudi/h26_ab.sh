#!/bin/bash
# h26 S13-B: same-binary A/B — durable CB arena (default) vs the per-pass image.
#   GGML_GAUDI_IMG_ARENA=1 (default): ring-free sequence mailbox + SRAM arena,
#                                     a pass stages only bytes it never built.
#   GGML_GAUDI_IMG_ARENA=0          : the pre-S13-B per-pass image.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0): arena OFF (per-pass image)"
GGML_GAUDI_IMG_ARENA=0 ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3
echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0): arena ON (shipped candidate)"
./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3

echo "=== 1B Q4_K_M pp32/pp512/tg16 (-nkvo 0): arena OFF"
GGML_GAUDI_IMG_ARENA=0 ./llama-bench -m $M1K -p 32,512 -n 16 -ngl 99 -nkvo 0 -r 3
echo "=== 1B Q4_K_M pp32/pp512/tg16 (-nkvo 0): arena ON"
./llama-bench -m $M1K -p 32,512 -n 16 -ngl 99 -nkvo 0 -r 3

echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1): arena OFF"
GGML_GAUDI_IMG_ARENA=0 ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3
echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1): arena ON"
./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3

echo "=== 1B Q8_0 tg16: arena ON with IMG_HASH + timing (bytes/pass, stage bucket)"
GGML_GAUDI_IMG_HASH=/mnt/run_logs/gaudi/img_1b_arena.csv GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 1
echo "=== 27B Q4_K_P: arena ON with IMG_HASH + timing"
GGML_GAUDI_IMG_HASH=/mnt/run_logs/gaudi/img_27b_arena.csv GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1
