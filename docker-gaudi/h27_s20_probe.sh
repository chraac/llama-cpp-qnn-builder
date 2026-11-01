#!/bin/bash
# h27 S20 probe: what the 27B's decode actually pays per graph.
# Answers (a) how many graph_compute calls a token holds, (b) how many of them
# are Gaudi, (c) how many carry split inputs (i.e. hit the scheduler's
# synchronize-before-copy path), and (d) the host buckets.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
M27=models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf

echo "=== sched structure (GGML_SCHED_DEBUG=2), decode only ==="
GGML_SCHED_DEBUG=2 ./llama-bench -m $M27 -p 8 -n 8 -ngl 99 -nkvo 1 -r 1 > /tmp/sched.txt 2>&1
echo "exit $?"
grep -c "splits" /tmp/sched.txt
grep -m 40 "splits" /tmp/sched.txt
echo "--- per-split lines (first 40) ---"
grep -m 40 "split" /tmp/sched.txt | head -40

echo "=== gaudi graph/pass profile ==="
GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_PROFILE=1 ./llama-bench -m $M27 -p 8 -n 8 -ngl 99 -nkvo 1 -r 1 > /tmp/prof.txt 2>&1
echo "exit $?"
grep -E "graph|hlthunk launcher" /tmp/prof.txt | head -40
