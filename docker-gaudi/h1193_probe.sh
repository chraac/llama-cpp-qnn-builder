#!/bin/bash
# h1193 -- ONE binary, reversed pair S D D S. The single measurement the GDN
# campaign has been missing: does the device-resident delta cell (D) beat the
# host-KV reference (S) at decode on the SAME guarded build (56e675094 source,
# built by h1191; build_rev.txt still reads the pre-commit d668f538b)?
#
# S cell: -nkvo 1, no claim env. D cell: -nkvo 0 + CLAIM_DELTA/HOST_BUFT/ATTN_D256.
# Both: GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_LAUNCH_TIMING=1, no OP_TRACE.
#
# ONE card slot, 4 bench loads (S D D S), no text (both texts gated h1191/h1192).
# STOPS on the first arm that aborts/faults -- never substitutes another binary.
#
# usage: h1193_probe.sh pair
set -u
[ -d /mnt/build_gaudi ] || { echo "h1193: not in the device container" >&2; exit 1; }
M27=models/Qwen3.8-27B-q4.gguf
CELL_D="GGML_GAUDI_CLAIM_DELTA=1 GGML_GAUDI_HOST_BUFT=1 GGML_GAUDI_ATTN_D256=1"
load() { echo "[load] $1 load=$(cut -d' ' -f1 /proc/loadavg)  $(grep MemAvailable /proc/meminfo)  $(date +%H:%M:%S)"; }

run_bench() {  # run_bench <tag> <nkvo> <extra env string>; return 1 on fault/no-row/nonzero rc
    local tag="$1" nkvo="$2" extra="$3"
    local f="/tmp/h1193_bench_${tag}.txt"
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
    echo "----- gaudi-timing build/wait/submit [$tag] (each printed twice; 2nd is the one to read) -----"
    grep -aE '\[gaudi-timing\] (build|wait|submit) ' "$f" | sed "s/^/  [$tag] /"
    load "bench_$tag"
    if [ "$rc" -ne 0 ] || [ -n "$fault" ] || ! grep -qE '\| *[0-9]+ *\|' "$f"; then
        echo "ARM_${tag}_FAIL rc=$rc fault=${fault:+yes}"
        return 1
    fi
    echo "ARM_${tag}_DONE"
    return 0
}

# reversed sequence: S1 D1 D2 S2, stop on the first failing arm.
run_bench S1 1 ""            || { echo "STOP_AFTER_S1"; exit 3; }
run_bench D1 0 "$CELL_D"     || { echo "STOP_AFTER_D1"; exit 3; }
run_bench D2 0 "$CELL_D"     || { echo "STOP_AFTER_D2"; exit 3; }
run_bench S2 1 ""            || { echo "STOP_AFTER_S2"; exit 3; }
echo "H1193_PAIR_COMPLETE"
exit 0
