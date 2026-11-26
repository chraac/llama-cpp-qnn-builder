#!/bin/bash
# h923: the CPU-island makers. llama-bench suppresses the sched dump, so this
# uses llama-cli with -v (the tool's documented form: GGML_SCHED_DEBUG=2 + -v).
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
GGML_SCHED_DEBUG=2 ./llama-cli -m models/Qwen3.8-27B-q4.gguf -c 512 -p France -n 8 \
    -ngl 99 -nkvo -v > /dev/null 2> "$OUT/h923_sched.$REV.log"
echo "  rev $REV  sched lines: $(grep -ac 'sched' "$OUT/h923_sched.$REV.log")  bytes: $(wc -c < "$OUT/h923_sched.$REV.log")"
