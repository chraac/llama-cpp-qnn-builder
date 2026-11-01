#!/bin/bash
# h27: price the in-kernel ordering halves. The carrier emits a signal chunk
# per partition and a wait_idx chunk per queue, and removing all of them is
# worth +41 % decode -- so which half costs what?
#   a  IMG_ARENA=0 baseline (per-pass image, chunk carrier)
#   b  IMG_ARENA=0 SYNC=kernel            -- both halves in the kernel (h4: racy)
#   c  IMG_ARENA=0 SYNC=kernel PUB_CHUNK  -- in-kernel wait + chunk publish
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
A="-m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 3"

echo "=== a: arena off, chunk carrier ==="; GGML_GAUDI_IMG_ARENA=0 ./llama-bench $A | grep -E "pp16|tg16"
echo "=== b: arena off, kernel wait+kernel pub ==="; GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_BATCH_SYNC=kernel ./llama-bench $A | grep -E "pp16|tg16"
echo "=== c: arena off, kernel wait + chunk pub ==="; GGML_GAUDI_IMG_ARENA=0 GGML_GAUDI_BATCH_SYNC=kernel GGML_GAUDI_BATCH_PUB_CHUNK=1 ./llama-bench $A | grep -E "pp16|tg16"
