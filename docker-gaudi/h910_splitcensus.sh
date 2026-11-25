#!/bin/bash
# Close gaudi-graph-splits.md open item 1: the split count at the tip, with both
# defaults on. GGML_SCHED_DEBUG=2 gives the dump; -v gives the reserve line.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
GGML_SCHED_DEBUG=2 ./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 32 -n 1 -ngl 99 -nkvo 1 -r 1 -v \
    > "$OUT/h910_sched.$REV.log" 2>&1
echo "reserve lines:"
grep -aE "sched_reserve: graph" "$OUT/h910_sched.$REV.log" | head -4 | sed 's/^/   /'
echo "split headers by backend:"
grep -aE "^## SPLIT #[0-9]+:" "$OUT/h910_sched.$REV.log" | sed -E 's/^## SPLIT #[0-9]+: ([A-Za-z0-9]+).*/\1/' | sort | uniq -c | sed 's/^/   /'
echo "total split headers: $(grep -acE '^## SPLIT #' "$OUT/h910_sched.$REV.log")"
echo "node rows: $(grep -acE '^\s+node #' "$OUT/h910_sched.$REV.log")"
