#!/bin/bash
# h1195 -- one-load delta-cell GGML_SCHED_DEBUG=2 dump, NODE LINES KEPT.
#
# h1194's census kept only `## SPLIT #` marker counts and threw the `node #`
# lines away; the whole point here is those node lines: which backend each of
# the recurrent-state nodes actually runs on at the delta cell.
#
# Exactly one invocation, exactly the plan's flags:
#   GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1
#   GGML_SCHED_DEBUG=2
#   llama-bench -m models/Qwen3.8-27B-q4.gguf -p 1 -n 2 -r 1 -ngl 99 -nkvo 0 -lm dio -v
#
# No OP_TRACE, no PASS_CACHE, no LAUNCH_TIMING (not part of this cell's read).
# GGML_GAUDI_LAUNCH=hlthunk is injected by run_device.sh for non-stub runs.
#
# Output protocol:
#   * full raw dump  -> /tmp/h1195_sched_raw.log, and copied to
#                       $RUN_LOG_PATH/gaudi/h1195_sched_raw.<rev>.log (fetched)
#   * `## SPLIT #` headers and every `node #` line re-emitted verbatim to
#     stdout, so the fetched cmd log carries them even if the copy fails.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1195: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
M27=models/Qwen3.8-27B-q4.gguf
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
RAW=/tmp/h1195_sched_raw.log
rev=$(cat build_rev.txt 2>/dev/null || echo unknown)

echo "===================== H1195 DELTA-CELL SCHED DUMP ====================="
echo "rev=$rev  $(date +%H:%M:%S)  $(grep MemAvailable /proc/meminfo)"

# shellcheck disable=SC2086
env $CELL_D GGML_SCHED_DEBUG=2 timeout 1800 ./llama-bench \
    -m "$M27" -p 1 -n 2 -r 1 -ngl 99 -nkvo 0 -lm dio -v \
    > "$RAW" 2>&1
rc=$?
echo "rc=$rc"
echo "RAW bytes=$(wc -c < "$RAW") lines=$(wc -l < "$RAW")"

echo "----- fault scan -----"
fault=$(grep -aE 'submit_at_group|Device or resource busy|prepared pass submission failed|PAGE_FAULT|ioctl failed|res = -3|ggml_abort|assert' "$RAW" | head -8)
if [ -n "$fault" ]; then echo "$fault" | sed 's/^/  /'; else echo "  (none)"; fi

echo "----- bench rows -----"
grep -aE '\| *[0-9]+ *\|' "$RAW" | sed 's/^/  /'

echo "----- census -----"
printf '  SPLIT_HDR=%s  NODE_LINES=%s  GRAPH_STARTS(split#0)=%s\n' \
    "$(grep -ac '^## SPLIT #' "$RAW")" \
    "$(grep -ac '^node #' "$RAW")" \
    "$(grep -ac '^## SPLIT #0:' "$RAW")"

echo "----- raw head -----"
head -40 "$RAW" | sed 's/^/  /'

# persist the full raw dump into the fetched run_logs tree
if [ -n "${RUN_LOG_PATH:-}" ] && mkdir -p "$RUN_LOG_PATH/gaudi" 2>/dev/null; then
    if cp -f "$RAW" "$RUN_LOG_PATH/gaudi/h1195_sched_raw.${rev}.log"; then
        echo "RAW_SAVED=$RUN_LOG_PATH/gaudi/h1195_sched_raw.${rev}.log"
    else
        echo "RAW_SAVE_FAILED"
    fi
else
    echo "RAW_SAVE_SKIPPED (no RUN_LOG_PATH)"
fi

# re-emit the dump lines we actually read (verbatim, no rewriting)
echo "===================== RAW DUMP BEGIN ====================="
grep -aE '^(## SPLIT #|node #)' "$RAW"
echo "===================== RAW DUMP END ====================="
echo "H1195_COMPLETE"
exit 0
