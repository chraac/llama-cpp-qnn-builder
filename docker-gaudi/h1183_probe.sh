#!/bin/bash
# h1183 item 0 -- does a claimed op cost per PASS or per OP?
# One card slot, two arms, ONE 27B load each, same build. Nothing changes
# between the arms except GGML_GAUDI_CLAIM_EXTRA (off then on). NO OP_TRACE
# (it inflates host work and flatters device claims -- measured h1182).
#
# Cell: -nkvo 0 + CLAIM_DELTA + HOST_BUFT + ATTN_D256 (the cell that ties
# shipped today). Both arms: LAUNCH_TIMING=1 -v.
#
# Output is RAW (no grep): the fetched log must carry the L10 census
# (graphs/chunks/ops/flushes), every [gaudi-timing] bucket line
# (build/submit/wait/copies), and the sched_reserve: graph split count.
set -u
M27=models/Qwen3.8-27B-q4.gguf
load() { echo "[load] load1 $(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

COMMON_ENV="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_LAUNCH_TIMING=1"

run_arm() {
    local extra="$1" tag="$2"
    echo "===================== ARM $tag  GGML_GAUDI_CLAIM_EXTRA=${extra:-<unset>} ====================="
    load
    if [ "$extra" = "1" ]; then
        env $COMMON_ENV GGML_GAUDI_CLAIM_EXTRA=1 \
            ./llama-bench -m "$M27" -p 32 -n 16 -r 1 -ngl 99 -nkvo 0 -lm dio -v 2>&1
    else
        env $COMMON_ENV \
            ./llama-bench -m "$M27" -p 32 -n 16 -r 1 -ngl 99 -nkvo 0 -lm dio -v 2>&1
    fi
    echo "rc=$?"
    load
    echo
}

run_arm "" off
run_arm "1" on
exit 0
