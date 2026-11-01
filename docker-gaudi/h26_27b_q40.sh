#!/bin/bash
# h26: the arena A/B on the other 27B — Q4_0 (Qwen3.8-27B-q4.gguf), `-nkvo 1`.
# llama-bench shapes carry the historical rung (pp8/tg8, h22/h24) and the
# session shape (pp32/tg16), both with the arena flipped in one binary.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27Q4=models/Qwen3.8-27B-q4.gguf

echo "=== 27B Q4_0 pp8/tg8 (-nkvo 1): arena OFF"
GGML_GAUDI_IMG_ARENA=0 ./llama-bench -m $M27Q4 -p 8 -n 8 -ngl 99 -nkvo 1 -r 3
echo "=== 27B Q4_0 pp8/tg8 (-nkvo 1): arena ON (shipped)"
./llama-bench -m $M27Q4 -p 8 -n 8 -ngl 99 -nkvo 1 -r 3

echo "=== 27B Q4_0 pp32/tg16 (-nkvo 1): arena OFF"
GGML_GAUDI_IMG_ARENA=0 ./llama-bench -m $M27Q4 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3
echo "=== 27B Q4_0 pp32/tg16 (-nkvo 1): arena ON (shipped)"
./llama-bench -m $M27Q4 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3
