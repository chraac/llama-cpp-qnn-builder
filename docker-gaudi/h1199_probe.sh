#!/bin/bash
# h1199 -- route A: claim the conv cluster (CONCAT + SSM_CONV) at DECODE only,
# and price it. The on arm is the h1190-measured exact GT subset (EXTRA=1 with
# the three unary transcendentals OFF) PLUS the new CONCAT claim (the nd[0]==1
# predicate exception + zero-dim0-stride descriptor) and the SSM_CONV nd[1]==1
# decode gate. Prefill keeps the CPU cluster (the CONCAT exception is refused
# at n_tok>1, SSM_CONV refuses n_tok>1).
#
# Device-KV only: text uses -kvo, bench uses -nkvo 0. Text gate D = 5329eb on
# BOTH arms (route A is exact). Host-KV (-nkvo 1 / -nkvo) is FORBIDDEN.
#
# Loads (6): text OFF (+decode/prefill split census), text ON (+census),
#            bench off, on, on, off (clean, no SCHED_DEBUG).
#
# usage: h1199_probe.sh all
set -u
[ -d /mnt/build_gaudi ] || { echo "h1199: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF_D=5329eb6234e42966
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
ON_ENV="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SIGMOID=0 GGML_GAUDI_CLAIM_SOFTPLUS=0"
# OFF: EXTRA explicitly empty (env_on("0") is ON, so off must be an empty assign).
OFF_ENV="GGML_GAUDI_CLAIM_EXTRA="
OUT=/tmp/h1199; mkdir -p "$OUT"
strip() { sed -E 's/\x1b\[[0-9;]*m//g'; }
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

# per-graph '## SPLIT #' counts (h1192 form)
split_census() {  # split_census <log> <label>
    echo "----- split census [$2] -----"
    if ! grep -qaE '## SPLIT #' "$1" 2>/dev/null; then
        echo "  (NO '## SPLIT #' markers -- SCHED_DEBUG dump absent)"; return
    fi
    grep -aoE '## SPLIT #[0-9]+' "$1" | grep -oE '[0-9]+$' \
      | awk '{ if ($1==0) { if (n) print n; n=1 } else n++ } END { if (n) print n }' \
      | sort -n | uniq -c | awk '{ printf "  %d graph(s): %d splits/graph\n", $1, $2 }'
}

# Extract one graph block (first=prefill, last=decode) from a sched dump.
extract_graph() {  # extract_graph <errfile> <first|last>
    awk -v which="$2" '
        /## SPLIT #0:/ { start[g]=NR; g++ }
        { a[NR]=$0 }
        END {
            for (k=0;k<g;k++) end[k] = (k+1<g ? start[k+1]-1 : NR);
            if (g==0) { exit }
            if (which=="first") { s=start[0]; e=end[0] } else { s=start[g-1]; e=end[g-1] }
            for (i=s;i<=e;i++) print a[i];
        }' "$1"
}

# Tally each op node line's backend assignment (GAUDI vs CPU).
# Node line: "node # 22 (   CONCAT): conv_input (120K) [GAUDI 2.sup] use=1,..."
# (backend tag is "[GAUDI <cause>]", the first bracket after the op colon)
tally_ops() {  # read graph block on stdin
    grep -aoE '\( *[A-Z_0-9]+\):[^[]*\[(GAUDI|CPU)[^]]*\]' \
    | sed -E 's/^\( *([A-Z_0-9]+)\):.*\[(GAUDI|CPU)[^]]*\]$/\1 \2/' \
    | sort | uniq -c | sort -k2,2 -k3,3
}

# Pull out just the conv-cluster ops from a tally stream.
conv_ops() {  # read tally on stdin
    grep -E ' (CONCAT|SSM_CONV|SILU|CPY|SCALE|GET_ROWS|FILL) ' || true
}

conv_census() {  # conv_census <errfile> <label> <first|last>
    echo "  --- conv-cluster op backends [$2 $3 graph] ---"
    extract_graph "$1" "$3" | tally_ops | conv_ops | sed "s/^/    [$2-$3] /"
}

run_text() {  # run_text <tag> <extra_env_for_off_or_on>
    local tag="$1" xenv="$2"
    echo "===================== TEXT $tag  ENV=<$xenv> ====================="
    load "text_$tag"
    # shellcheck disable=SC2086
    env $CELL_D $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        GGML_SCHED_DEBUG=2 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 -kvo --temp 0 -st -v \
        > "$OUT/${tag}.out" 2> "$OUT/${tag}.err" < /dev/null
    echo "rc=$?"
    if [ "$(wc -c < "$OUT/${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -20 "$OUT/${tag}.err" | strip | sed 's/^/    /'
    fi
    grep -aE 'eval time|prompt eval time|tokens per second' "$OUT/${tag}.err" | tail -4 | sed 's/^/  PERF /'
    grep -aiE 'not supported|cannot run|ggml_abort|stale state|corrupt|fault|PAGE_FAULT' "$OUT/${tag}.err" | head -8 | sed 's/^/  SIG /'
    local sha
    sha=$(tr -d '\r' < "$OUT/${tag}.out" | strip \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    echo "TEXT_SHA_$tag=$sha  (ref=$REF_D)"
    if [ "$sha" = "$REF_D" ]; then echo "TEXT_MATCH_$tag=REF"; else echo "TEXT_MATCH_$tag=OTHER"; fi
    split_census "$OUT/${tag}.err" "text_$tag"
    conv_census "$OUT/${tag}.err" "$tag" first
    conv_census "$OUT/${tag}.err" "$tag" last
    # hand the raw dump back for sched_splits.py on the dev box
    if [ -n "${RUN_LOG_PATH:-}" ] && mkdir -p "$RUN_LOG_PATH/gaudi" 2>/dev/null; then
        cp -f "$OUT/${tag}.err" "$RUN_LOG_PATH/gaudi/h1199_text_${tag}.err" 2>/dev/null \
            && echo "  SAVED=$RUN_LOG_PATH/gaudi/h1199_text_${tag}.err"
        cp -f "$OUT/${tag}.out" "$RUN_LOG_PATH/gaudi/h1199_text_${tag}.out" 2>/dev/null
    fi
    load "text_$tag"; echo
}

run_bench() {  # run_bench <tag> <extra_env>
    local tag="$1" xenv="$2"
    echo "===================== BENCH $tag  ENV=<$xenv> ====================="
    load "bench_$tag"
    # shellcheck disable=SC2086
    env $CELL_D $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 32,512 -n 16 -r 5 -ngl 99 -nkvo 0 -lm dio -v \
        > "$OUT/bench_${tag}.txt" 2>&1
    echo "rc=$?"
    if ! grep -qE '\| *[0-9]+ *\|' "$OUT/bench_${tag}.txt"; then
        echo "  ERRDUMP[$tag] (tail):"; tail -40 "$OUT/bench_${tag}.txt" | strip | sed 's/^/    /'
    fi
    echo "----- bench rows [$tag] -----"
    grep -aE '\| *[0-9]+ *\|' "$OUT/bench_${tag}.txt" | strip | sed "s/^/  [$tag] /"
    grep -aiE 'not supported|ggml_abort|fault|PAGE_FAULT|out of memory|alloc failed' "$OUT/bench_${tag}.txt" | head -6 | sed "s/^/  SIG[$tag] /"
    if [ -n "${RUN_LOG_PATH:-}" ] && mkdir -p "$RUN_LOG_PATH/gaudi" 2>/dev/null; then
        cp -f "$OUT/bench_${tag}.txt" "$RUN_LOG_PATH/gaudi/h1199_bench_${tag}.txt" 2>/dev/null
    fi
    echo "ARM_DONE_$tag"
    load "bench_$tag"; echo
}

echo "===================== H1199 ROUTE A (decode-gated conv cluster) ====================="
echo "rev=$(cat build_rev.txt 2>/dev/null || echo unknown)  $(date +%H:%M:%S)"

# 1-2) text gate + conv-cluster census (decode=last graph, prefill=first graph)
run_text OFF "$OFF_ENV"
run_text ON  "$ON_ENV"

# 3) reversed bench off, on, on, off
run_bench off1 "$OFF_ENV"
run_bench on1  "$ON_ENV"
run_bench on2  "$ON_ENV"
run_bench off2 "$OFF_ENV"

echo "H1199_COMPLETE"
