#!/bin/bash
# h1189 -- re-price the claim ladder with L10 alive (multi-pass cache + FILL replay).
#
# item1  correctness FIRST (delta cell): two 27B greedy generations, cache on.
#          D = CELL_D  (CLAIM_DELTA + HOST_BUFT + ATTN_D256), -kvo
#          E = CELL_E  (D + CLAIM_EXTRA=1), -kvo
#        D must reproduce 5329eb6234e42966 (rebuild exactness gate).
#        If E != D, run E once more with GGML_GAUDI_PASS_CACHE=0: cache-on==cache-off
#        isolates claim exactness from replay exactness.
# item2  the ladder, reversed S D E E D S, one 27B load each:
#          S -nkvo 1, NO claim envs       (shipped reference)
#          D -nkvo 0 + CELL_D
#          E -nkvo 0 + CELL_E
#        every arm: GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1, no OP_TRACE.
#        report pp32/pp128/pp512/tg16, L10 census, and the [gaudi-timing] build bucket.
#
# usage: h1189_probe.sh text|bench|all|s|d|e
set -u
ARM="${1:-x}"
[ -d /mnt/build_gaudi ] || { echo "h1189: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF=5329eb6234e42966
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
CELL_E="$CELL_D GGML_GAUDI_CLAIM_EXTRA=1"
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }
LAST_SHA=''

run_text() {  # run_text <tag> <cell> <pc> <cell_label>
    local tag="$1" cell="$2" pc="$3" clabel="$4"
    echo "===================== TEXT $tag  CELL=$clabel  PASS_CACHE=$pc  ====================="
    load "text_$tag"
    env $cell GGML_GAUDI_PASS_CACHE="$pc" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 -kvo --temp 0 -st \
        > "/tmp/h1189_${tag}.out" 2> "/tmp/h1189_${tag}.err" < /dev/null
    echo "rc=$?"
    if [ "$(wc -c < "/tmp/h1189_${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -20 "/tmp/h1189_${tag}.err" | sed 's/^/    /'
    fi
    grep -aE 'eval time|prompt eval time|tokens per second' "/tmp/h1189_${tag}.err" | tail -4 | sed 's/^/  PERF /'
    grep -aiE 'not supported|cannot run|ggml_abort|abort|stale|corrupt' "/tmp/h1189_${tag}.err" | sed 's/^/  REFUSE /'
    local sha
    sha=$(tr -d '\r' < "/tmp/h1189_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    LAST_SHA="$sha"
    echo "TEXT_SHA_$tag=$sha  (ref=$REF)"
    if [ "$sha" = "$REF" ]; then echo "TEXT_MATCH_$tag=YES"; else echo "TEXT_MATCH_$tag=NO"; fi
    echo "TEXT_$tag<<<"
    tr -d '\r' < "/tmp/h1189_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> Once upon a time/,\$p" | head -8
    echo ">>>"
    grep -aE 'L10 census|L10 multicache|pass cache FINAL|first hit' "/tmp/h1189_${tag}.err" \
        | sed "s/^/  L10[$tag] /"
    load "text_$tag"
    echo
}

run_bench() {  # run_bench <tag> <cell> <pc> <nkvo>
    local tag="$1" cell="$2" pc="$3" nkvo="$4"
    if [ "${H1189_SETTLE:-0}" -gt 0 ]; then echo "settle ${H1189_SETTLE}s before $tag"; sleep "${H1189_SETTLE}"; fi
    echo "===================== BENCH $tag  nkvo=$nkvo  PASS_CACHE=$pc  ====================="
    load "bench_$tag"
    env $cell GGML_GAUDI_PASS_CACHE="$pc" GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo "$nkvo" -lm dio -v \
        > "/tmp/h1189_bench_${tag}.txt" 2>&1
    echo "rc=$?"
    if ! grep -qE '\| *[0-9]+ *\|' "/tmp/h1189_bench_${tag}.txt"; then
        echo "  ERRDUMP[$tag] (full tail):"; tail -50 "/tmp/h1189_bench_${tag}.txt" | sed 's/^/    /'
        echo "  ERRSIG[$tag]:"
        grep -aiE 'abort|assert|segfault|fault|error|fail|not supported|cannot|out of memory|alloc|ggml_gaudi' "/tmp/h1189_bench_${tag}.txt" | tail -25 | sed 's/^/    /'
    fi
    echo "----- bench table [$tag nkvo=$nkvo PASS_CACHE=$pc] -----"
    grep -aE '\| *[0-9]+ *\|' "/tmp/h1189_bench_${tag}.txt" | sed "s/^/  [$tag] /"
    echo "----- L10 census [$tag] -----"
    grep -aE 'L10 census|L10 multicache|pass cache FINAL|first hit' "/tmp/h1189_bench_${tag}.txt" \
        | sed "s/^/  L10[$tag] /"
    echo "----- gaudi-timing build bucket [$tag] (all blocks; last pair = whole run) -----"
    grep -aE '\[gaudi-timing\] (build|wait|submit) ' "/tmp/h1189_bench_${tag}.txt" \
        | sed "s/^/  [$tag] /"
    echo "ARM_DONE_$tag"
    load "bench_$tag"
    echo
}

do_text() {  # item 1
    local d_sha e_sha
    run_text d "$CELL_D" 1 D;  d_sha=$LAST_SHA
    run_text e "$CELL_E" 1 E;  e_sha=$LAST_SHA
    echo "----- TEXT COMPARE -----"
    echo "D_SHA=$d_sha  E_SHA=$e_sha  REF=$REF"
    if [ "$d_sha" = "$REF" ]; then echo "D_GATE=PASS"; else echo "D_GATE=FAIL"; fi
    if [ "$e_sha" = "$d_sha" ]; then
        echo "E_EQ_D=YES"
    else
        echo "E_EQ_D=NO -> running E with PASS_CACHE=0 (claim-exactness isolation)"
        run_text eoff "$CELL_E" 0 E
        echo "EOFF_SHA=$LAST_SHA  (E cache-on=$e_sha)"
    fi
    D_SHA="$d_sha"
}

do_bench() {  # item 2: S D E E D S
    run_bench s1 ""       1 1
    run_bench d1 "$CELL_D" 1 0
    run_bench e1 "$CELL_E" 1 0
    run_bench e2 "$CELL_E" 1 0
    run_bench d2 "$CELL_D" 1 0
    run_bench s2 ""       1 1
}

case "$ARM" in
  text)  do_text ;;
  bench) do_bench ;;
  all)
    do_text
    if [ "${D_SHA:-}" = "$REF" ]; then
        echo "D_GATE=PASS -> proceeding to the ladder"
        do_bench
    else
        echo "D_GATE=FAIL ($D_SHA != $REF) -> STOP: rebuilt binary is not the tree; bench skipped"
    fi ;;
  s) run_bench s1 ""       1 1 ;;
  d) run_bench d1 "$CELL_D" 1 0 ;;
  e) run_bench e1 "$CELL_E" 1 0 ;;
  diag)  # isolate the S-arm fault: PASS_CACHE=0 (safe baseline) then =1 (failing cond)
    run_bench s_pc0 "" 0 1
    run_bench s_pc1 "" 1 1 ;;
  core)  # h1189 fallback: S-arm host-KV faults the device, so run the claim ladder
    # (device-KV, -nkvo 0) FIRST for the E-vs-D answer; S (host-KV) reference LAST.
    run_bench d1 "$CELL_D" 1 0
    run_bench e1 "$CELL_E" 1 0
    run_bench e2 "$CELL_E" 1 0
    run_bench d2 "$CELL_D" 1 0
    run_bench s_pc0 "" 0 1 ;;
  *) echo "usage: h1189_probe.sh text|bench|all|s|d|e|diag|core"; exit 2 ;;
esac
echo "H1189_ARM_${ARM}_COMPLETE"
exit 0
