#!/bin/bash
# h26 probe 0: is the pass-image staging on the critical path?
# GGML_GAUDI_IMG_SLOT inflates every chunk slot (64 B -> 16 KiB = 256x the
# image bytes). If the token time is flat, the staging DMA is hidden behind
# the device and S13-B's e2e win is a host-bucket win only; if it slows down,
# the bytes are exposed and the arena has headroom.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0), IMG_SLOT 64 (shipped)"
./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3
echo "=== 1B Q8_0 pp32/tg16 (-nkvo 0), IMG_SLOT 0x4000 (256x the bytes)"
GGML_GAUDI_IMG_SLOT=0x4000 ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3

echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1), IMG_SLOT 64 (shipped)"
./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2
echo "=== 27B Q4_K_P pp32/tg16 (-nkvo 1), IMG_SLOT 0x4000 (256x the bytes)"
GGML_GAUDI_IMG_SLOT=0x4000 ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2
