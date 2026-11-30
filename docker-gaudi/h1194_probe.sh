#!/bin/bash
# h1194 -- replay a host-destination FILL as a host write, and prove S recovers.
#
# ONE card slot, 4 loads: S text, S bench, D text, D bench. STOPS on the first
# arm that aborts/faults -- never substitutes another binary.
#
# Gates (against the guarded h1193 baseline):
#   S text  must stay b9b2f7f502141027  (the host-write replay is bit-exact)
#   S bench 13.30 / 104.95 guarded baseline; hit rate should rise toward D's 93 %,
#           the new `refused ... fill` counter should read ~0 (fills now replay)
#   D text  must stay 5329eb6234e42966  (device-dst replay unchanged)
#   D bench census must stay 35335 hits / 2632 misses, 764 host fills, ~13.6 tg16
#
# S cell: -nkvo 1 (host KV). D cell: -nkvo 0 + CLAIM_DELTA/HOST_BUFT/ATTN_D256.
# Both: GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1, no OP_TRACE.
#
# usage: h1194_probe.sh all
set -u
[ -d /mnt/build_gaudi ] || { echo "h1194: not in the device container" >&2; exit 1; }
MODE="${1:-all}"
M27=models/Qwen3.8-27B-q4.gguf
PROMPT="Once upon a time there was a machine that could"
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
REF_S=b9b2f7f502141027
REF_D=5329eb6234e42966
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

run_bench() {  # run_bench <tag> <nkvo> <extra>; return 1 on fault/no-row/nonzero rc
    local tag="$1" nkvo="$2" extra="$3"
    local f="/tmp/h1194_bench_${tag}.txt"
    echo "===================== BENCH $tag  nkvo=$nkvo  EXTRA=<$extra>  ====================="
    load "bench_$tag"
    # shellcheck disable=SC2086
    env $extra GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        timeout 900 ./llama-bench -m "$M27" -p 32,128,512 -n 16 -r 5 -ngl 99 -nkvo "$nkvo" -lm dio -v \
        > "$f" 2>&1
    local rc=$?
    echo "rc=$rc"
    local fault
    fault=$(grep -aE 'submit_at_group|Device or resource busy|prepared pass submission failed|PAGE_FAULT|ioctl failed|res = -3|ggml_abort|assert' "$f" | head -8)
    if [ -n "$fault" ]; then echo "FAULT_SIG[$tag]:"; echo "$fault" | sed 's/^/    /'; fi
    if ! grep -qE '\| *[0-9]+ *\|' "$f"; then
        echo "  NO_ROW[$tag] tail:"; tail -25 "$f" | sed 's/^/    /'
    fi
    echo "----- bench table [$tag] -----"
    grep -aE '\| *[0-9]+ *\|' "$f" | sed 's/^/  /'
    echo "----- L10 census / fills / host maps [$tag] -----"
    grep -aE 'L10 census|L10 multicache|L10 pass cache FINAL|first hit|graph\(s\) stored|host maps|S20:|fill' \
        "$f" | sed "s/^/  [$tag] /"
    load "bench_$tag"
    if [ "$rc" -ne 0 ] || [ -n "$fault" ] || ! grep -qE '\| *[0-9]+ *\|' "$f"; then
        echo "ARM_${tag}_FAIL rc=$rc fault=${fault:+yes}"
        return 1
    fi
    echo "ARM_${tag}_DONE"
    return 0
}

run_text() {  # run_text <tag> <kv flag> <extra> <ref>; return 1 on fault/empty/nonzero rc
    local tag="$1" kv="$2" extra="$3" ref="$4"
    echo "===================== TEXT $tag  kv=$kv  EXTRA=<$extra>  REF=$ref  ====================="
    load "text_$tag"
    # shellcheck disable=SC2086
    env $extra GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1 \
        timeout 900 ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos \
        -ngl 99 $kv --temp 0 -st \
        > "/tmp/h1194_${tag}.out" 2> "/tmp/h1194_${tag}.err" < /dev/null
    local rc=$?
    echo "rc=$rc"
    local fault
    fault=$(grep -aE 'submit_at_group|Device or resource busy|prepared pass submission failed|PAGE_FAULT|ioctl failed|res = -3|ggml_abort|assert' "/tmp/h1194_${tag}.err" | head -8)
    if [ -n "$fault" ]; then echo "FAULT_SIG[$tag]:"; echo "$fault" | sed 's/^/    /'; fi
    if [ "$(wc -c < "/tmp/h1194_${tag}.out")" -lt 10 ]; then
        echo "  ERRDUMP[$tag]:"; head -25 "/tmp/h1194_${tag}.err" | sed 's/^/    /'
    fi
    grep -aE 'eval time|prompt eval time|tokens per second' "/tmp/h1194_${tag}.err" | tail -4 | sed 's/^/  PERF /'
    local sha
    sha=$(tr -d '\r' < "/tmp/h1194_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
          | sed -n "/^> Once upon a time/,\$p" | grep -v '^\[ Prompt' | sha256sum | cut -c1-16)
    echo "TEXT_SHA_$tag=$sha  (ref=$ref)"
    if [ "$sha" = "$ref" ]; then echo "TEXT_MATCH_$tag=REF"; else echo "TEXT_MATCH_$tag=OTHER"; fi
    echo "TEXT_$tag<<<"
    tr -d '\r' < "/tmp/h1194_${tag}.out" | sed -E 's/\x1b\[[0-9;]*m//g' \
        | sed -n "/^> Once upon a time/,\$p" | head -6
    echo ">>>"
    echo "----- L10 census / fills [$tag] -----"
    grep -aE 'L10 census|L10 multicache|L10 pass cache FINAL|first hit|graph\(s\) stored|host maps|S20:|fill' \
        "/tmp/h1194_${tag}.err" | sed "s/^/  [$tag] /"
    load "text_$tag"
    if [ "$rc" -ne 0 ] || [ -n "$fault" ] || [ "$sha" != "$ref" ]; then
        echo "ARM_${tag}_FAIL rc=$rc fault=${fault:+yes} match=$([ "$sha" = "$ref" ] && echo yes || echo no)"
        return 1
    fi
    echo "ARM_${tag}_DONE"
    return 0
}

case "$MODE" in
  all)
    run_text  S_text -nkvo ""        "$REF_S" || { echo "STOP_AFTER_S_TEXT"; exit 3; }
    run_bench S_bench 1     ""                 || { echo "STOP_AFTER_S_BENCH"; exit 3; }
    run_text  D_text -kvo "$CELL_D"   "$REF_D" || { echo "STOP_AFTER_D_TEXT"; exit 3; }
    run_bench D_bench 0     "$CELL_D"          || { echo "STOP_AFTER_D_BENCH"; exit 3; }
    echo "H1194_ALL_COMPLETE"
    ;;
  *) echo "usage: h1194_probe.sh all"; exit 2 ;;
esac
exit 0
