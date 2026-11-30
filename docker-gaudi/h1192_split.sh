#!/bin/bash
# h1192 helper -- phase-ISOLATED split census for the exact subset GT.
# The h1192 text run mixed prefill and decode graphs in one SCHED_DEBUG dump,
# so its two counts (610 / 706) could not be assigned to a phase without
# guessing. This runs two llama-bench invocations that each build ONE kind of
# graph, so the '## SPLIT #' count is unambiguous:
#   -p 512 -n 0  -> pp512 graphs only           (GT prefill split count)
#   -p 1   -n 16 -> 1-token forward graphs only (GT decode/tg split count)
# D's counts are already pinned: pp = 610, tg = 802 (d1 census + h1183).
# Device-KV only (-nkvo 0). Reads the sched markers, not 'splits = N' (absent).
set -u
[ -d /mnt/build_gaudi ] || { echo "h1192_split: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
GT_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0 GGML_GAUDI_CLAIM_SOFTPLUS=0"
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(date +%H:%M:%S)"; }

split_census() {  # split_census <log> <label>
    echo "----- split census [$2] -----"
    if ! grep -qaE '## SPLIT #' "$1" 2>/dev/null; then
        echo "  (NO '## SPLIT #' markers in $1)"; return
    fi
    grep -aoE '## SPLIT #[0-9]+' "$1" | grep -oE '[0-9]+$' \
      | awk '{ if ($1==0) { if (n) print n; n=1 } else n++ } END { if (n) print n }' \
      | sort -n | uniq -c | awk '{ printf "  %d graph(s): %d splits/graph\n", $1, $2 }'
    echo "  (total '## SPLIT #' markers: $(grep -acE '## SPLIT #' "$1" 2>/dev/null))"
}

run_split() {  # run_split <tag> <args...>
    local tag="$1"; shift
    echo "===================== SPLIT $tag  args=<$*>  ENV=GT ====================="
    load "split_$tag"
    env $CELL_D $GT_ENV GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 GGML_SCHED_DEBUG=2 \
        ./llama-bench -m "$M27" "$@" -r 1 -ngl 99 -nkvo 0 -lm dio -v \
        > "/tmp/h1192_split_${tag}.txt" 2>&1
    echo "rc=$?"
    grep -aE '\| *[0-9]+ *\|' "/tmp/h1192_split_${tag}.txt" | sed "s/^/  [$tag] /"
    split_census "/tmp/h1192_split_${tag}.txt" "$tag"
    load "split_$tag"
    echo
}

run_split gt_pp512 -p 512 -n 0
run_split gt_tg1   -p 1   -n 16
echo "H1192_SPLIT_DONE"
exit 0
