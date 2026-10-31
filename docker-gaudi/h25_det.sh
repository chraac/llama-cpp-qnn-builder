#!/bin/bash
# h25 determinism gate: 27B Q4_K_P (needs the bare -nkvo flag: llama-cli's
# -nkvo is boolean, and without it the recurrent cache lands on the device
# where the delta-net tower's SCALE is unclaimed) plus the 1B canaries.
# Run with: run_device.sh --host <card> -- ./h25_det.sh
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

echo "=== 27B Q4_K_P determinism, -nkvo (host KV)"
P1_MODEL=$M27 P1_RUNS=${P1_RUNS:-8} P1_TOK=32 ./p1_race.sh -nkvo
echo "=== 1B Q8_0 determinism, default (device KV + device attention)"
P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
echo "=== 1B Q8_0 determinism, CPU-tower attention (canary)"
GGML_GAUDI_ATTN=0 P1_MODEL=$M1 P1_RUNS=2 P1_TOK=64 ./p1_race.sh
