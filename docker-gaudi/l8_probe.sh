#!/bin/bash
# Why does the 1B text arm exit 1 with no output? Try the flag combinations.
set -u
cd /mnt/build_gaudi || exit 1
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
try() { # $1 tag, rest = extra flags
    local tag="$1"; shift
    local log="$OUT/l8_probe_$tag.log"
    timeout 180 ./llama-cli -m "$MQ0" -p "The capital of France is" -n 8 --ignore-eos \
        -ngl 99 --temp 0 "$@" < /dev/null > "$log" 2> "$log.err"
    printf "%-12s rc=%s out=%sB err1=%s\n" "$tag" "$?" \
        "$(wc -c < "$log")" "$(head -1 "$log.err" | cut -c1-90)"
}
try with_nkvo   -nkvo -c 512
try no_nkvo     -c 512
try no_ctx      -nkvo
