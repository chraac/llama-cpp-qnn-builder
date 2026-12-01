#!/bin/bash
# h1204 item 2 -- the flagless A/B of the flipped defaults (POST-flip binary).
#
#   on  = the new default: no claim env (device-KV, offload_kqv=true)
#   off = GGML_GAUDI_CLAIM_DELTA=0 GGML_GAUDI_ATTN_D256=0  (same-binary A/B)
#
# Post-flip semantics: unset/empty = ON, "0" = OFF (env_off form).
#
# Loads (6): text on (+split census), text off (+census),
#            bench on1, off1, off2, on1b (clean, no SCHED_DEBUG) at -nkvo 0.
# Text is `-kvo` (device KV) to match the delta-cell REF 5329eb6234e42966.
#
# Gate:
#   decode tg16 on >= off + 2 %          (the whole point)
#   pp512 on within -2 % of off           (the gate held prefill)
#   text on == text off == 5329eb6234e42966
#   prefill splits EQUAL between arms; decode splits LOWER on
#
# usage: h1204_ab.sh all
set -u
[ -d /mnt/build_gaudi ] || { echo "h1204_ab: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
REF_D=5329eb6234e42966
ON_ENV=""
OFF_ENV="GGML_GAUDI_CLAIM_DELTA=0 GGML_GAUDI_ATTN_D256=0"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1204"; mkdir -p "$OUT" || OUT=/tmp/h1204; mkdir -p "$OUT"
strip() { sed -E 's/\x1b\[[0-9;]*m//g'; }
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

split_census() {  # split_census <log> <label>
    echo "----- split census [$2] -----"
    if ! grep -qaE '## SPLIT #' "$1" 2>/dev/null; then
        echo "  (NO '## SPLIT #' markers -- SCHED_DEBUG dump absent)"; return
    fi
    grep -aoE '## SPLIT #[0-9]+' "$1" | grep -oE '[0-9]+$' \
      | awk '{ if ($1==0) { if (n) print n; n=1 } else n++ } END { if (n) print n }' \
      | sort -n | uniq -c | awk '{ printf "  %d graph(s): %d splits/graph\n", $1, $2 }'
}
first_last_splits() {  # first_last_splits <log> <label>  -> PRE/DEC split counts
    local first last
    first=$(grep -aoE '## SPLIT #[0-9]+' "$1" 2>/dev/null | grep -oE '[0-9]+$' \
            | awk '{ if ($1==0){ if(n) print n; n=1 } else n++ } END { if(n) print n }' | head -1)
    last=$(grep -aoE '## SPLIT #[0-9]+' "$1" 2>/dev/null | grep -oE '[0-9]+$' \
            | awk '{ if ($1==0){ if(n) print n; n=1 } else n++ } END { if(n) print n }' | tail -1)
    echo "  SPLITS_$2 prefill=${first:-NA} decode=${last:-NA}"
}
extract_graph() { awk -v which="$2" '
        /## SPLIT #0:/ { start[g]=NR; g++ }
        { a[NR]=$0 }
        END { for (k=0;k<g;k++) end[k]=(k+1<g?start[k+1]-1:NR);
              if (g==0) exit;
              if (which=="first"){s=start[0];e=end[0]} else {s=start[g-1];e=end[g-1]}
              for (i=s;i<=e;i++) print a[i]; }' "$1"; }
tally_ops() { grep -aoE '\( *[A-Z_0-9]+\):[^[]*\[\s*(GAUDI|CPU)[^]]*\]' \
    | sed -E 's/^\( *([A-Z_0-9]+)\):.*\[\s*(GAUDI|CPU)[^]]*\]$/\1 \2/' | sort | uniq -c | sort -k2,2 -k3,3; }
gd_census() { echo "  --- delta+FA backends [$2 $3 graph] ---"
    # NB the scheduler dump truncates op names to 10 chars: GATED_DELT / FLASH_ATTN
    extract_graph "$1" "$3" | tally_ops | grep -E ' (GATED_DELT|FLASH_ATTN) ' | sed "s/^/    [$2-$3] /"; }

run_text() {  # run_text <tag> <xenv>
    local tag="$1" xenv="$2"
    local O="$OUT/text_${tag}.out" E="$OUT/text_${tag}.err"
    echo "===================== TEXT $tag  ENV=<$xenv> ====================="
    load "text_$tag"
    # shellcheck disable=SC2086
    env $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 GGML_SCHED_DEBUG=2 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 -kvo --temp 0 -st -v > "$O" 2> "$E" < /dev/null
    echo "rc=$?"
    if [ "$(wc -c < "$O")" -lt 10 ]; then echo "  ERRDUMP[$tag]:"; head -20 "$E" | strip | sed 's/^/    /'; fi
    grep -aE 'eval time|prompt eval time|tokens per second' "$E" | tail -4 | sed 's/^/  PERF /'
    grep -aiE 'not supported|cannot run|ggml_abort|stale state|corrupt|fault|PAGE_FAULT' "$E" | head -8 | sed 's/^/  SIG /'
    local sha
    sha=$(tr -d '\r' < "$O" | strip | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    echo "$sha" > "$OUT/sha_$tag"
    echo "TEXT_SHA_$tag=$sha  (ref=$REF_D)"
    if [ "$sha" = "$REF_D" ]; then echo "TEXT_MATCH_$tag=REF"; else echo "TEXT_MATCH_$tag=OTHER"; fi
    split_census "$E" "text_$tag"
    first_last_splits "$E" "text_$tag"
    gd_census "$E" "$tag" first
    gd_census "$E" "$tag" last
    load "text_$tag"; echo
}

run_bench() {  # run_bench <tag> <xenv>
    local tag="$1" xenv="$2"
    local L="$OUT/bench_${tag}.txt" E="$OUT/bench_${tag}.err"
    echo "===================== BENCH $tag  ENV=<$xenv>  (-p 32,512 -n 16 -r 5 -nkvo 0) ====================="
    load "bench_$tag"
    # shellcheck disable=SC2086
    env $xenv GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 32,512 -n 16 -r 5 -ngl 99 -nkvo 0 -lm dio -v \
        > "$L" 2> "$E"
    echo "rc=$?"
    if ! grep -qE '\| *[0-9]+ *\|' "$L"; then echo "  ERRDUMP[$tag] (tail):"; tail -40 "$E" | strip | sed 's/^/    /'; fi
    echo "----- bench rows [$tag] -----"
    grep -aE '\| *[0-9]+ *\|' "$L" | strip | sed "s/^/  [$tag] /"
    grep -aiE 'not supported|ggml_abort|fault|PAGE_FAULT|out of memory|alloc failed|graph reserve' "$E" | head -6 | sed "s/^/  SIG[$tag] /"
    echo "ARM_DONE_$tag"
    load "bench_$tag"; echo
}

echo "===================== H1204 ITEM2 (flagless A/B, new defaults) ====================="
echo "rev=$(cat build_rev.txt 2>/dev/null || echo unknown)  $(date +%H:%M:%S)"

run_text on  "$ON_ENV"
run_text off "$OFF_ENV"

run_bench on1  "$ON_ENV"
run_bench off1 "$OFF_ENV"
run_bench off2 "$OFF_ENV"
run_bench on2  "$ON_ENV"

# ---- text equality + REF ---------------------------------------------------
on_sha=$(cat "$OUT/sha_on" 2>/dev/null)
off_sha=$(cat "$OUT/sha_off" 2>/dev/null)
echo "  TEXT on=$on_sha off=$off_sha ref=$REF_D"
if [ -n "$on_sha" ] && [ "$on_sha" = "$off_sha" ] && [ "$on_sha" = "$REF_D" ]; then
    echo "  TEXT_MATCH=BOTH_REF PASS"
elif [ -n "$on_sha" ] && [ "$on_sha" = "$off_sha" ]; then
    echo "  TEXT_MATCH=BOTH_EQUAL ($on_sha != ref) TREE-DRIFT"
else
    echo "  !! TEXT arms differ or empty (on=$on_sha off=$off_sha)"
fi

# ---- perf delta: ON avg vs OFF avg -----------------------------------------
row_val() { grep -aE "\\| *$2 *\\|" "$1" | tail -1 | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1; }
on_tg=$( awk -v a="$(row_val "$OUT/bench_on1.txt" tg16)" -v c="$(row_val "$OUT/bench_on2.txt" tg16)" 'BEGIN{if(a&&c)printf "%.3f",(a+c)/2}')
off_tg=$(awk -v a="$(row_val "$OUT/bench_off1.txt" tg16)" -v c="$(row_val "$OUT/bench_off2.txt" tg16)" 'BEGIN{if(a&&c)printf "%.3f",(a+c)/2}')
on_pp=$( awk -v a="$(row_val "$OUT/bench_on1.txt" pp512)" -v c="$(row_val "$OUT/bench_on2.txt" pp512)" 'BEGIN{if(a&&c)printf "%.3f",(a+c)/2}')
off_pp=$(awk -v a="$(row_val "$OUT/bench_off1.txt" pp512)" -v c="$(row_val "$OUT/bench_off2.txt" pp512)" 'BEGIN{if(a&&c)printf "%.3f",(a+c)/2}')
d_tg=$(awk -v o="$on_tg" -v f="$off_tg" 'BEGIN{if(f)printf "%+.2f",(o-f)/f*100}')
d_pp=$(awk -v o="$on_pp" -v f="$off_pp" 'BEGIN{if(f)printf "%+.2f",(o-f)/f*100}')
echo "  SCELL_DELTA  tg16 on=$on_tg off=$off_tg ($d_tg %)  pp512 on=$on_pp off=$off_pp ($d_pp %)"
awk -v d="$d_tg" 'BEGIN{exit !(d>=2.0)}' \
    && echo "  DECODE PASS (>= +2 %)" || echo "  !! DECODE FAIL (need >= +2 %, got $d_tg %)"
awk -v d="$d_pp" 'BEGIN{exit !(d>=-2.0)}' \
    && echo "  PREFILL PASS (within -2 %)" || echo "  !! PREFILL FAIL ($d_pp % beyond -2 %)"
echo "H1204_ITEM2_COMPLETE"
