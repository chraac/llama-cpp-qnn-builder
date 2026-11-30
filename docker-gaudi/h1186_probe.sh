#!/bin/bash
# h1186 item 2 -- the multi-pass L10 cache price.
# Reversed pair off,on,on,off across two 2-load invocations (`a` = off,on;
# `b` = on,off). ONE 27B load per arm, same build; the ONLY difference between
# the arms is GGML_GAUDI_CLAIM_EXTRA. NO OP_TRACE (it inflates host work and
# flatters claims -- measured h1182). PASS_CACHE=1 on every arm (it is the
# feature under test; compose defaults it on).
#
# Cell: -nkvo 0 + CLAIM_DELTA + HOST_BUFT + ATTN_D256. LAUNCH_TIMING=1 -v so the
# fetched log carries the L10 census (graphs/chunks/ops/flushes, refused, and
# the new multicache line: passes/graph, multi-pass stored/hit) and every
# [gaudi-timing] bucket (build/submit/wait).
set -u
PAIR="${1:-a}"
M27=models/Qwen3.8-27B-q4.gguf
load() { echo "[load] $pair_load $(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

COMMON_ENV="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_PASS_CACHE=1"

run_arm() {
    local extra="$1" tag="$2"
    echo "===================== ARM $tag  GGML_GAUDI_CLAIM_EXTRA=${extra:-<unset>} ====================="
    load
    if [ "$extra" = "1" ]; then
        env $COMMON_ENV GGML_GAUDI_CLAIM_EXTRA=1 \
            ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo 0 -lm dio -v 2>&1
    else
        env $COMMON_ENV \
            ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo 0 -lm dio -v 2>&1
    fi
    echo "rc=$?"
    load
    echo
}

pair_load="pair$PAIR"
if [ "$PAIR" = "b" ]; then
    run_arm "1" "on"
    run_arm ""  "off"
else
    run_arm ""  "off"
    run_arm "1" "on"
fi
exit 0
