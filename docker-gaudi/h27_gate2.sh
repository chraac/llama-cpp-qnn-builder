#!/bin/bash
# h27 gate, part 2: the card op gate with its count line, and the 27B
# determinism arm (8 runs of the small -c 512 -b 64 -ub 64 config; the 14 GB
# card host wedges if this is stacked behind other 27B loads, so it runs alone).
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== card MUL_MAT op gate (full) ==="
./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1 | grep -E "Backend |tests passed|backends passed|Skipping" | head -8

echo "=== 27B Q4_K_P determinism, 8 runs, -c 512 -b 64 -ub 64 -nkvo ==="
P1_MODEL=$M27 P1_RUNS=8 P1_TOK=16 ./p1_race.sh -nkvo -c 512 -b 64 -ub 64
