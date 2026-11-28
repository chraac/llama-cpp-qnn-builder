#!/bin/bash
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT"; LOG="$OUT/h1074.$REV.log"; : > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
echo "== h1074 gate+depth rev=$REV ==" | tee -a "$LOG"
echo "  host: load $(awk '{print $1}' /proc/loadavg) $(grep MemAvailable /proc/meminfo)" | tee -a "$LOG"
./test-backend-ops test -b GAUDI0 > "$OUT/h1074_battery.$REV.log" 2>&1
echo "  battery rc=$? FAIL=$(grep -ac FAIL "$OUT/h1074_battery.$REV.log" || true)" | tee -a "$LOG"
grep -aE 'tests passed|backends passed' "$OUT/h1074_battery.$REV.log" | tail -2 | sed 's/^/   /' | tee -a "$LOG"
env GGML_GAUDI_LAUNCH_TIMING=1 ./llama-bench -m "$M27" -p 0 -n 128 -r 3 -ngl 99 -nkvo 1 -lm dio -d 0,4096 \
    > "$OUT/h1074_27b_d0_d4096.$REV.log" 2> "$OUT/h1074_27b.$REV.err"
echo "  [27b nk1 -d 0,4096] rc=$?" | tee -a "$LOG"
grep -aE 'tg128 @' "$OUT/h1074_27b_d0_d4096.$REV.log" | tee -a "$LOG"
echo "== h1074 done ==" | tee -a "$LOG"
