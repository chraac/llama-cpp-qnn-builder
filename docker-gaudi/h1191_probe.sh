#!/bin/bash
# h1191 -- the host-KV L10 fault: bisect the entry shape, then verify the guard.
#
# item 2 (arms, S cell = -nkvo 1 + PASS_CACHE=1 + LAUNCH_TIMING=1, -p 32,128,512 -n 16):
#   b = S + MULTI=0 + FILL=0   (most conservative)
#   a = S + MULTI=0            (if multi-pass is the trigger)
#   c = S + FILL=0             (if the fill record is the trigger)
#   f = S, both knobs unset    (the reproduction; run LAST)
# item 3 (guard verification, after the guarded build):
#   sbench/stext = S cell, PASS_CACHE=1, no knob env (guard active)
#   dbench/dtext = D cell (-nkvo 0 / -kvo; CLAIM_DELTA+HOST_BUFT+ATTN_D256), PASS_CACHE=1
#
# usage: h1191_probe.sh b|a|c|f|sbench|stext|dbench|dtext
set -u
MODE="${1:-x}"
[ -d /mnt/build_gaudi ] || { echo "h1191: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

run_bench() {  # run_bench <tag> <nkvo> <extra env string>
    local tag="$1" nkvo="$2" extra="$3"
    echo "===================== BENCH $tag  nkvo=$nkvo  EXTRA=<$extra>  ====================="
    load "bench_$tag"
    env $extra GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        timeout 900 ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo "$nkvo" -lm dio -v \
        > "/tmp/h1191_bench_${tag}.txt" 2>&1
    echo "rc=$?"
    if ! grep -qE '\| *[0-9]+ *\|' "/tmp/h1191_bench_${tag}.txt"; then
        echo "  ERRSIG[$tag]:"
        grep -aiE 'abort|assert|fault|error|fail|not supported|cannot|out of memory|alloc|submit_at_group|busy|ioctl|prepared pass' \
            "/tmp/h1191_bench_${tag}.txt" | tail -25 | sed 's/^/    /'
        echo "  TAIL[$tag]:"
        tail -20 "/tmp/h1191_bench_${tag}.txt" | sed 's/^/    /'
    fi
    echo "----- bench table [$tag nkvo=$nkvo] -----"
    grep -aE '\| *[0-9]+ *\|' "/tmp/h1191_bench_${tag}.txt" | sed 's/^/  /'
    echo "----- L10 census / host maps [$tag] -----"
    grep -aE 'graph\(s\) stored|L10 pass cache|host maps|S20:|multi.*stored|fill' \
        "/tmp/h1191_bench_${tag}.txt" | sed 's/^/  /'
    load "bench_$tag"
    echo "ARM_${tag}_DONE"
}

run_text() {  # run_text <tag> <kv flag> <extra env string>
    local tag="$1" kv="$2" extra="$3"
    echo "===================== TEXT $tag  kv=$kv  EXTRA=<$extra>  ====================="
    load "text_$tag"
    env $extra GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        timeout 900 ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 $kv --temp 0 -st \
        > "/tmp/h1191_${tag}.out" 2> "/tmp/h1191_${tag}.err" < /dev/null
    echo "rc=$?"
    if [ "$(wc -c < "/tmp/h1191_${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -25 "/tmp/h1191_${tag}.err" | sed 's/^/    /'
    fi
    grep -aE 'eval time|prompt eval time|tokens per second' "/tmp/h1191_${tag}.err" | tail -4 | sed 's/^/  PERF /'
    local sha
    sha=$(tr -d '\r' < "/tmp/h1191_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    echo "TEXT_SHA_$tag=$sha"
    echo "TEXT_$tag<<<"
    tr -d '\r' < "/tmp/h1191_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> Once upon a time/,\$p" | head -6
    echo ">>>"
    grep -aE 'graph\(s\) stored|L10 pass cache|host maps|S20:' "/tmp/h1191_${tag}.err" | sed 's/^/  /'
    load "text_$tag"
    echo "ARM_${tag}_DONE"
}

case "$MODE" in
  b) run_bench B 1 "GGML_GAUDI_PASS_CACHE_MULTI=0 GGML_GAUDI_PASS_CACHE_FILL=0" ;;
  a) run_bench A 1 "GGML_GAUDI_PASS_CACHE_MULTI=0" ;;
  c) run_bench C 1 "GGML_GAUDI_PASS_CACHE_FILL=0" ;;
  f) run_bench F 1 "" ;;
  sbench) run_bench S 1 "" ;;
  stext)  run_text S -nkvo "" ;;
  dbench) run_bench D 0 "$CELL_D" ;;
  dtext)  run_text D -kvo "$CELL_D" ;;
  *) echo "usage: h1191_probe.sh b|a|c|f|sbench|stext|dbench|dtext"; exit 2 ;;
esac
echo "H1191_${MODE}_COMPLETE"
exit 0
