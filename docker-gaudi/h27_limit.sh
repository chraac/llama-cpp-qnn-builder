#!/bin/bash
# h27: is the 27B's decode token limited by the device or by the host?
# NOORDER removes every ordering chunk (incoherent by design -- a ceiling probe
# for the device side); BATCH=0 restores the per-op CS path (a floor probe).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
A="-m $M27 -p 16 -n 16 -ngl 99 -nkvo 1"

echo "=== A: shipped (S20 on) ===";              ./llama-bench $A -r 3 | grep -E "pp16|tg16"
echo "=== B: NOORDER (no ordering chunks) ==="; GGML_GAUDI_BATCH_NOORDER=1 ./llama-bench $A -r 3 | grep -E "pp16|tg16"
echo "=== C: BATCH=0 (per-op CS) ===";          GGML_GAUDI_BATCH=0 ./llama-bench $A -r 3 | grep -E "pp16|tg16"
echo "=== D: BATCH_PIPE=0 (no pass overlap) ==="; GGML_GAUDI_BATCH_PIPE=0 ./llama-bench $A -r 3 | grep -E "pp16|tg16"
echo "=== E: 8 host threads ===";               ./llama-bench $A -r 3 -t 8 | grep -E "pp16|tg16"
echo "=== F: 1 host thread ===";                ./llama-bench $A -r 3 -t 1 | grep -E "pp16|tg16"
