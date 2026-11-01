#!/bin/bash
# h27 item 1: re-test h21's delta-net claim set on the S13-B/S21 build.
#
# h21 measured the set at 4.71 tg8 against a 6.10 baseline, and isolated the
# cost as pure launch overhead. That measurement predates the durable image
# (S13-B/S21): a claimed op's CB is now built once and reused, and a pass
# stages ~0 bytes, so the set's price may have changed. Falsifier: any config
# beats the shipped 7.86 tg16 on 27B Q4_K_P (-nkvo 1).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf
ARGS="-m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 3"

echo "=== A: baseline (shipped default) ==="
./llama-bench $ARGS

echo "=== B: CLAIM_DELTA=1 (CPY + GATED_DELTA_NET) ==="
GGML_GAUDI_CLAIM_DELTA=1 ./llama-bench $ARGS

echo "=== C: CLAIM_EXTRA=1 (SCALE/UNARY/SILU/SIGMOID/SOFTPLUS) ==="
GGML_GAUDI_CLAIM_EXTRA=1 ./llama-bench $ARGS

echo "=== D: CLAIM_DELTA=1 + CLAIM_EXTRA=1 (the full h21 set) ==="
GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_CLAIM_EXTRA=1 ./llama-bench $ARGS
