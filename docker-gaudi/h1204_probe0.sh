#!/bin/bash
# h1204 item 0 -- attribute the delta cell's prefill cost between CLAIM_DELTA
# and ATTN_D256. The 4-cell table (h1193/h1199) never separated the two; the
# plan's decision hinges on WHICH claim owns the ~-11 % prefill.
#
# Regime: -nkvo 0 (the FLAGLESS default: offload_kqv=true is device-KV; -nkvo 0
# is the same device-resident KV). -nkvo 1 (host-KV) is the REFERENCE, not the
# default, and is not measured here.
#
# PRE-FLIP binary (build_rev 57beb7a23; the h1203 build #3): the knobs are
# env_on() semantics (unset/empty = OFF, "1" = ON). So an OFF arm is the EMPTY
# assignment, ON is "1". (Item 2's "=0 is OFF" is the POST-flip A/B.)
#
# Four arms (4 llama-bench loads at -p 512 -n 16 -r 3):
#   B_OFF   CLAIM_DELTA=      ATTN_D256=        (== the flagless default)
#   D_ONLY  CLAIM_DELTA=1     ATTN_D256=
#   A_ONLY  CLAIM_DELTA=      ATTN_D256=1
#   BOTH    CLAIM_DELTA=1     ATTN_D256=1
#
# Each arm runs llama-bench with GGML_SCHED_DEBUG=2 so the SAME load carries the
# per-graph split census and the GATED_DELTA_NET / FLASH_ATTN_EXT backend tally.
# SCHED_DEBUG is a graph-level dump (ggml-backend.cpp), not the device OP_TRACE
# that flatters claims; llama-bench reports its own internal timing table.
#
# usage: h1204_probe0.sh all
set -u
[ -d /mnt/build_gaudi ] || { echo "h1204_probe0: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
M27=models/Qwen3.8-27B-q4.gguf
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1204"; mkdir -p "$OUT" || OUT=/tmp/h1204; mkdir -p "$OUT"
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
# one graph block (first=prefill, last=decode) from a sched dump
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
tally_ops() {  # read graph block on stdin -> "<op> <GAUDI|CPU>" counts
    grep -aoE '\( *[A-Z_0-9]+\):[^[]*\[\s*(GAUDI|CPU)[^]]*\]' \
    | sed -E 's/^\( *([A-Z_0-9]+)\):.*\[\s*(GAUDI|CPU)[^]]*\]$/\1 \2/' \
    | sort | uniq -c | sort -k2,2 -k3,3
}
gd_census() {  # gd_census <errfile> <label> <first|last>
    echo "  --- delta+FA backends [$2 $3 graph] ---"
    extract_graph "$1" "$3" | tally_ops | grep -E ' (GATED_DELTA_NET|FLASH_ATTN_EXT) ' \
        | sed "s/^/    [$2-$3] /"
}

run_arm() {  # run_arm <tag> <"ENV1 ENV2">
    local tag="$1" xenv="$2"
    local L="$OUT/bench_${tag}.log" E="$OUT/bench_${tag}.err"
    echo "===================== ARM $tag  ENV=<$xenv>  (-nkvo 0, -p 512 -n 16 -r 3) ====================="
    load "arm_$tag"
    # shellcheck disable=SC2086
    env $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 GGML_SCHED_DEBUG=2 \
        ./llama-bench -m "$M27" -p 512 -n 16 -r 3 -ngl 99 -nkvo 0 -lm dio -v \
        > "$L" 2> "$E"
    echo "rc=$?"
    if ! grep -qE '\| *[0-9]+ *\|' "$L"; then
        echo "  ERRDUMP[$tag] (tail):"; tail -40 "$E" | strip | sed 's/^/    /'
    fi
    echo "----- bench rows [$tag] -----"
    grep -aE '\| *[0-9]+ *\|' "$L" | strip | sed "s/^/  [$tag] /"
    grep -aiE 'not supported|ggml_abort|fault|PAGE_FAULT|out of memory|alloc failed|graph reserve' \
        "$E" | head -6 | sed "s/^/  SIG[$tag] /"
    split_census "$E" "$tag"
    gd_census "$E" "$tag" first
    gd_census "$E" "$tag" last
    echo "ARM_DONE_$tag"
    load "arm_$tag"; echo
}

echo "===================== H1204 ITEM0 (4-arm prefill attribution) ====================="
echo "rev=$(cat build_rev.txt 2>/dev/null || echo unknown)  $(date +%H:%M:%S)"

run_arm B_OFF  "GGML_GAUDI_CLAIM_DELTA= GGML_GAUDI_ATTN_D256="
run_arm D_ONLY "GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_ATTN_D256="
run_arm A_ONLY "GGML_GAUDI_CLAIM_DELTA= GGML_GAUDI_ATTN_D256=1"
run_arm BOTH   "GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_ATTN_D256=1"

echo "H1204_ITEM0_COMPLETE"
