#!/bin/bash
# h28 probe 1: split the ordering carrier's cost -- dispatch or serialization?
#
#   shipped          every publish/wait chunk, real dependency
#   ORDER_NOSPIN     every chunk, same order, wait target = a word reading 0
#                    (dispatch cost WITHOUT the dependency -- incoherent)
#   BATCH_NOORDER    no ordering chunks at all (the h27 ceiling)
#
# If NOSPIN ~= NOORDER the token is the dependency graph (fusion, not the
# carrier). If NOSPIN ~= shipped the token is the chunks themselves.
#
# h27's GGML_GAUDI_ORDER_NOSPIN seam was REVERTED (dev 5a96ab8eb): the target-0
# form wedged the device on the 1B's first decode pass. The knob is gone, so
# this script now measures shipped vs NOORDER only; h28 re-implements NOSPIN as
# a dedicated no-op wait kernel before using this again.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
A1="-m $M1 -p 16 -n 16 -ngl 99 -nkvo 0 -r 3"
A27="-m $M27 -p 16 -n 16 -ngl 99 -nkvo 1 -r 3"

echo "=== 1B shipped ===";      ./llama-bench $A1 | grep -E "pp16|tg16"
echo "=== 1B NOSPIN ===";       GGML_GAUDI_ORDER_NOSPIN=1 ./llama-bench $A1 | grep -E "pp16|tg16"
echo "=== 1B NOORDER ===";      GGML_GAUDI_BATCH_NOORDER=1 ./llama-bench $A1 | grep -E "pp16|tg16"
echo "=== 27B shipped ===";     ./llama-bench $A27 | grep -E "pp16|tg16"
echo "=== 27B NOSPIN ===";      GGML_GAUDI_ORDER_NOSPIN=1 ./llama-bench $A27 | grep -E "pp16|tg16"
echo "=== 27B NOORDER ===";     GGML_GAUDI_BATCH_NOORDER=1 ./llama-bench $A27 | grep -E "pp16|tg16"
