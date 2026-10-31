#!/bin/bash
# h25: Q5_K / IQ4_XS e2e on the 27B Q4_K_P (the model that actually carries
# them: Q5_K 325 / IQ4_XS 65 tensors) with a same-binary claim A/B.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
B27="./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3"
M1Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M1K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf

echo "=== 27B Q4_K_P: claims ON (Q5_K + IQ4_XS default)"
$B27
echo "=== 27B Q4_K_P: Q5_K claim OFF"
GGML_GAUDI_Q5_K=0 $B27
echo "=== 27B Q4_K_P: IQ4_XS claim OFF"
GGML_GAUDI_IQ4_XS=0 $B27
echo "=== 27B Q4_K_P: both claims OFF (pre-session behaviour)"
GGML_GAUDI_Q5_K=0 GGML_GAUDI_IQ4_XS=0 $B27

echo "=== 1B Q8_0 control (-nkvo 0)"
./llama-bench -m $M1Q8 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3
echo "=== 1B Q4_K_M control (-nkvo 0, pp32/pp512)"
./llama-bench -m $M1K -p 32,512 -n 16 -ngl 99 -nkvo 0 -r 3

echo "=== determinism: 27B Q4_K_P, 8 runs"
P1_MODEL=$M27 P1_RUNS=8 P1_TOK=32 ./p1_race.sh
echo "=== determinism: 1B Q8_0, 8 runs"
P1_MODEL=$M1Q8 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
