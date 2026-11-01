#!/bin/bash
# h26 S13-B: the BEFORE state — pass-image bytes and the stage bucket on the
# 1B (Q8_0, -nkvo 0) and the 27B Q4_K_P (-nkvo 1). GGML_GAUDI_IMG_HASH writes
# "pass,bytes,hash" per flush; GGML_GAUDI_LAUNCH_TIMING reports the stage
# bucket at teardown (stage us / launches = us per pass).
# Run with: run_device.sh --host <card> -- ./h26_image.sh
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== 1B Q8_0 p32 n16 (-nkvo 0): image bytes/pass + stage bucket"
GGML_GAUDI_IMG_HASH=/mnt/run_logs/gaudi/img_1b_before.csv \
GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 1

echo "=== 27B Q4_K_P p32 n16 (-nkvo 1): image bytes/pass + stage bucket"
GGML_GAUDI_IMG_HASH=/mnt/run_logs/gaudi/img_27b_before.csv \
GGML_GAUDI_LAUNCH_TIMING=1 \
    ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1
