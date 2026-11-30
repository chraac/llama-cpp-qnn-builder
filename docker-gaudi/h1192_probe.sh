#!/bin/bash
# h1192 -- price the EXACT CLAIM_EXTRA subset.
#
# Cell GT = CELL_D + GGML_GAUDI_CLAIM_EXTRA=1 with the three corrupting
# unary transcendentals claimed OFF:
#   GGML_GAUDI_CLAIM_{SILU,SIGMOID,SOFTPLUS}=0
# h1190 proved GT == REF twice, so SCALE / SSM_CONV / CONCAT / CPY are exact.
# This measures what that exact subset is worth at decode with L10 alive.
#
# Device-KV only: text uses -kvo, bench uses -nkvo 0. The host-KV regime
# (-nkvo 1 / llama-cli -nkvo) is FORBIDDEN -- with L10 armed it faults the
# device (h1189). No OP_TRACE anywhere.
#
# Loads (7): text GT (gate + GT split census), gh3 x2 (two-unary determinism),
#            bench D, GT, GT, D (D1 carries the D split census).
#
# usage: h1192_probe.sh all | text | bench
set -u
ARM="${1:-all}"
[ -d /mnt/build_gaudi ] || { echo "h1192: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF=5329eb6234e42966
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
# GT: the exact subset -- three unaries OFF, SCALE/SSM_CONV/CONCAT/CPY stay ON.
GT_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0 GGML_GAUDI_CLAIM_SOFTPLUS=0"
# gh3: EXTRA with ONLY SOFTPLUS off -> SILU+SIGMOID still claimed.
GH3_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SOFTPLUS=0"
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }
LAST_SHA=''

# Per-graph scheduler-split census from a GGML_SCHED_DEBUG=2 log.
# GGML_SCHED_DEBUG=2 prints one '## SPLIT #k:' block per split; a new graph
# starts at '## SPLIT #0'. NB: the literal 'splits = N' string this plan names
# does NOT exist in the tree (ggml-backend.cpp:1433 prints '## SPLIT #%d'); the
# count is the number of markers per graph, grouped here. If no markers, say so.
split_census() {  # split_census <log> <label>
    echo "----- split census [$2] (per-graph '## SPLIT #' counts) -----"
    if ! grep -qaE '## SPLIT #' "$1" 2>/dev/null; then
        echo "  (NO '## SPLIT #' markers in $1 -- SCHED_DEBUG dump absent)"
        return
    fi
    grep -aoE '## SPLIT #[0-9]+' "$1" | grep -oE '[0-9]+$' \
      | awk '{ if ($1==0) { if (n) print n; n=1 } else n++ } END { if (n) print n }' \
      | sort -n | uniq -c | awk '{ printf "  %d graph(s): %d splits/graph\n", $1, $2 }'
    echo "  (total '## SPLIT #' markers: $(grep -acE '## SPLIT #' "$1" 2>/dev/null))"
}

run_text() {  # run_text <tag> <xenv> <sched:0|1>
    local tag="$1" xenv="$2" sched="${3:-0}"
    local sched_env="";  [ "$sched" = 1 ] && sched_env="GGML_SCHED_DEBUG=2"
    local vflag="";      [ "$sched" = 1 ] && vflag="-v"   # -v raises ggml log to DEBUG (stderr only)
    echo "===================== TEXT $tag  ENV=<$xenv>  SCHED=$sched ====================="
    load "text_$tag"
    # shellcheck disable=SC2086
    env $CELL_D $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 $sched_env \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 -kvo --temp 0 -st $vflag \
        > "/tmp/h1192_${tag}.out" 2> "/tmp/h1192_${tag}.err" < /dev/null
    echo "rc=$?"
    if [ "$(wc -c < "/tmp/h1192_${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -20 "/tmp/h1192_${tag}.err" | sed 's/^/    /'
    fi
    grep -aE 'eval time|prompt eval time|tokens per second' "/tmp/h1192_${tag}.err" | tail -4 | sed 's/^/  PERF /'
    grep -aiE 'not supported|cannot run|ggml_abort|stale state|corrupt' "/tmp/h1192_${tag}.err" | head -8 | sed 's/^/  REFUSE /'
    local sha
    sha=$(tr -d '\r' < "/tmp/h1192_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    LAST_SHA="$sha"
    echo "TEXT_SHA_$tag=$sha  (ref=$REF)"
    if [ "$sha" = "$REF" ]; then echo "TEXT_MATCH_$tag=REF"; else echo "TEXT_MATCH_$tag=OTHER"; fi
    echo "TEXT_$tag<<<"
    tr -d '\r' < "/tmp/h1192_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | head -6
    echo ">>>"
    grep -aE 'L10 census|L10 multicache|L10 pass cache FINAL|first hit' "/tmp/h1192_${tag}.err" \
        | sed "s/^/  L10[$tag] /"
    [ "$sched" = 1 ] && split_census "/tmp/h1192_${tag}.err" "text_$tag"
    load "text_$tag"
    echo
}

run_bench() {  # run_bench <tag> <xenv> <sched:0|1>
    local tag="$1" xenv="$2" sched="${3:-0}"
    local sched_env=""; [ "$sched" = 1 ] && sched_env="GGML_SCHED_DEBUG=2"
    echo "===================== BENCH $tag  ENV=<$xenv>  SCHED=$sched ====================="
    load "bench_$tag"
    # shellcheck disable=SC2086
    env $CELL_D $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 $sched_env \
        ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo 0 -lm dio -v \
        > "/tmp/h1192_bench_${tag}.txt" 2>&1
    echo "rc=$?"
    if ! grep -qE '\| *[0-9]+ *\|' "/tmp/h1192_bench_${tag}.txt"; then
        echo "  ERRDUMP[$tag] (tail):"; tail -40 "/tmp/h1192_bench_${tag}.txt" | sed 's/^/    /'
    fi
    echo "----- bench table [$tag] (model | size | t/s ...) -----"
    grep -aE '\| *[0-9]+ *\|' "/tmp/h1192_bench_${tag}.txt" | sed "s/^/  [$tag] /"
    echo "----- L10 census [$tag] -----"
    grep -aE 'L10 census|L10 multicache|L10 pass cache FINAL|first hit' "/tmp/h1192_bench_${tag}.txt" \
        | sed "s/^/  L10[$tag] /"
    echo "----- gaudi-timing buckets [$tag] (build/wait/submit; second block = whole run) -----"
    grep -aE '\[gaudi-timing\] (build|wait|submit) ' "/tmp/h1192_bench_${tag}.txt" \
        | sed "s/^/  [$tag] /"
    [ "$sched" = 1 ] && split_census "/tmp/h1192_bench_${tag}.txt" "bench_$tag"
    echo "ARM_DONE_$tag"
    load "bench_$tag"
    echo
}

do_text() {
    # 1) GT gate -- must reproduce the h1190 hash. SCHED_DEBUG gives GT splits.
    run_text GT "$GT_ENV" 1;  local gt="$LAST_SHA"
    if [ "$gt" != "$REF" ]; then
        echo "GT_GATE=FAIL ($gt != $REF) -> STOP: cell is not the h1190-measured GT"
        return 1
    fi
    echo "GT_GATE=PASS"
    # 2) gh3 twice -- do two unaries alone (SILU+SIGMOID on, SOFTPLUS off)
    #    already nondeterminize, or are three required?
    run_text gh3a "$GH3_ENV" 0; local g1="$LAST_SHA"
    run_text gh3b "$GH3_ENV" 0; local g2="$LAST_SHA"
    echo "GH3_SHA_1=$g1  GH3_SHA_2=$g2"
    if [ "$g1" = "$g2" ]; then echo "GH3_DETERMINISTIC=$g1"
    else echo "GH3_NONDETERMINISTIC ($g1 != $g2)"; fi
    return 0
}

do_bench() {
    # reversed pair D, GT, GT, D. D1 carries the split census (its timing is
    # perturbed by the dump and is NOT used for the gate); GT1/GT2/D2 are clean.
    run_bench d1  ""       1
    run_bench gt1 "$GT_ENV" 0
    run_bench gt2 "$GT_ENV" 0
    run_bench d2  ""       0
}

case "$ARM" in
  text)  do_text ;;
  bench) do_bench ;;
  all)   do_text && do_bench ;;
  *) echo "usage: h1192_probe.sh all|text|bench"; exit 2 ;;
esac
echo "H1192_ARM_${ARM}_COMPLETE"
exit 0
