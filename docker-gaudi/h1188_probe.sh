#!/bin/bash
# h1188 -- replay the recurrent-state FILL inside the L10 prepared pass, and
# drop the h1187 "bypass any graph with a FILL" guard.
#
# item2  correctness FIRST. TWO 27B greedy generations at the plan cell
#        (-nkvo 0 + CLAIM_DELTA + HOST_BUFT + ATTN_D256):
#          on  = GGML_GAUDI_PASS_CACHE=1 (the feature under test; compose default)
#          off = GGML_GAUDI_PASS_CACHE=0 (the shipped build; replay-exactness gate)
#        both must reproduce the h1088 sha 5329eb6234e42966.
# item3  reversed pair off,on,on,off of llama-bench -p 32,128,512 -n 16 -r 5 at
#        the same cell, PASS_CACHE off vs on, LAUNCH_TIMING=1 -v for the L10
#        census (graphs/chunks/flushes/fills, refused, passes/graph, multi-pass)
#        and the [gaudi-timing] buckets (build/submit/wait -- read the SECOND
#        summary block, the first is zeros).
set -u
PAIR="${1:-x}"
[ -d /mnt/build_gaudi ] || { echo "h1188: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF=5329eb6234e42966
CELL="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

run_text() {  # run_text <tag> <pc>
    local tag="$1" pc="$2"
    echo "===================== TEXT $tag  PASS_CACHE=$pc  ====================="
    load "text_$tag"
    env $CELL GGML_GAUDI_PASS_CACHE="$pc" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 -kvo --temp 0 -st \
        > "/tmp/h1188_${tag}.out" 2> "/tmp/h1188_${tag}.err" < /dev/null
    echo "rc=$?"
    if [ "$(wc -c < "/tmp/h1188_${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -20 "/tmp/h1188_${tag}.err" | sed 's/^/    /'
    fi
    grep -aE 'eval time|prompt eval time|tokens per second' "/tmp/h1188_${tag}.err" | tail -4 | sed 's/^/  PERF /'
    grep -aiE 'not supported|cannot run|ggml_abort|abort|stale|corrupt' "/tmp/h1188_${tag}.err" | sed 's/^/  REFUSE /'
    local sha
    sha=$(tr -d '\r' < "/tmp/h1188_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    echo "TEXT_SHA_$tag=$sha  (ref=$REF)"
    if [ "$sha" = "$REF" ]; then echo "TEXT_MATCH_$tag=YES"; else echo "TEXT_MATCH_$tag=NO"; fi
    echo "TEXT_$tag<<<"
    tr -d '\r' < "/tmp/h1188_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> Once upon a time/,\$p" | head -8
    echo ">>>"
    grep -aE 'L10 census|L10 multicache|pass cache FINAL|first hit' "/tmp/h1188_${tag}.err" \
        | sed "s/^/  L10[$tag] /"
    load "text_$tag"
    echo
}

run_bench() {  # run_bench <tag> <pc>
    local tag="$1" pc="$2"
    echo "===================== BENCH $tag  PASS_CACHE=$pc  ====================="
    load "bench_$tag"
    env $CELL GGML_GAUDI_PASS_CACHE="$pc" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo 0 -lm dio -v \
        > "/tmp/h1188_bench_${tag}.txt" 2>&1
    echo "rc=$?"
    if ! grep -qE '\| *[0-9]+ *\|' "/tmp/h1188_bench_${tag}.txt"; then
        echo "  ERRDUMP[$tag]:"; head -20 "/tmp/h1188_bench_${tag}.txt" | sed 's/^/    /'
    fi
    echo "----- bench table [$tag PASS_CACHE=$pc] -----"
    grep -aE '\| *[0-9]+ *\|' "/tmp/h1188_bench_${tag}.txt" | sed "s/^/  [$tag] /"
    echo "----- L10 census [$tag] -----"
    grep -aE 'L10 census|L10 multicache|pass cache FINAL|first hit' "/tmp/h1188_bench_${tag}.txt" \
        | sed "s/^/  L10[$tag] /"
    echo "----- gaudi-timing buckets [$tag] (second summary = real) -----"
    grep -aE '\[gaudi-timing\]' "/tmp/h1188_bench_${tag}.txt" | sed "s/^/  [$tag] /"
    load "bench_$tag"
    echo
}

case "$PAIR" in
  item2) run_text on 1;  run_text off 0 ;;
  a)     run_bench off 0; run_bench on 1 ;;   # off,on
  b)     run_bench on 1;  run_bench off 0 ;;   # on,off
  all)   run_bench off1 0; run_bench on1 1; run_bench on2 1; run_bench off2 0 ;;  # off,on,on,off one slot
  *) echo "usage: h1188_probe.sh item2|a|b|all"; exit 2 ;;
esac
exit 0
