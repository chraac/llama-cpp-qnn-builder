#!/bin/bash
# L8: did the fused rms_norm x scale kernel actually launch?
# One 27B arm per mode with the launch trace on. -v is required: the trace is
# GGML_LOG_INFO and is suppressed without it (an earlier attempt read zero rows
# for EVERY kernel, which is a blind check, not an absent fusion).
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
M27=models/Qwen3.8-27B-q4.gguf

for mode in off on; do
    log="$OUT/l8eng_$mode.$REV.err"
    if [ "$mode" = on ]; then
        timeout 300 env GGML_GAUDI_RMS_NORM_SCALE=1 GGML_GAUDI_Q8_TRACE=1 ./llama-cli \
            -m "$M27" -c 512 -p "The capital of France is" -n 8 --ignore-eos \
            -ngl 99 -nkvo --temp 0 -v < /dev/null > /dev/null 2> "$log"
    else
        timeout 300 env -u GGML_GAUDI_RMS_NORM_SCALE GGML_GAUDI_Q8_TRACE=1 ./llama-cli \
            -m "$M27" -c 512 -p "The capital of France is" -n 8 --ignore-eos \
            -ngl 99 -nkvo --temp 0 -v < /dev/null > /dev/null 2> "$log"
    fi
    echo "-- $mode rc=$?  trace lines: $(grep -c 'launch trace' "$log")"
    grep -o "launch trace: [A-Za-z0-9_]* entry" "$log" | sed 's/launch trace: //; s/ entry//' \
        | sort | uniq -c | sort -rn | head -6
    echo "   rms_norm rows=$(grep -c 'rms_norm' "$log")  scale rows=$(grep -c 'rms_norm_scale' "$log")"
done
