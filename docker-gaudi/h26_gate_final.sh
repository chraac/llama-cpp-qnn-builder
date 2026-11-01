#!/bin/bash
# h26 final determinism gate on the rev-attributed build.
# The 1B arm is 8/8 (as always). The 27B arm is 4 runs on purpose: 8 runs in a
# row of repeated 16.68 GiB llama-cli loads is what wedges the 14 GB card host
# (h26: SSH died around run 7), and 6/6 had already passed pre-commit on this
# same source, so 4 more is the confirmation, not the first evidence.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== 1B Q8_0 determinism, arena ON (default)"
P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64 ./p1_race.sh
echo "=== 27B Q4_K_P determinism, arena ON, 4 runs, -c 512 -b 64 -ub 64 -nkvo"
P1_MODEL=$M27 P1_RUNS=4 P1_TOK=16 ./p1_race.sh -nkvo -c 512 -b 64 -ub 64
