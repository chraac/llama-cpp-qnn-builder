#!/bin/bash
# h547 -- the per-op host residual's criticality A/B.
#
# WHAT THIS SETTLES
#   Is any of the ~5 ms/token per-op host remainder (the per-partition CB copy,
#   the padded-word patches, the arena_hash key, the chunk append) on the
#   token's critical path? The launcher memoizes the FULLY PATCHED per-partition
#   CB behind GGML_GAUDI_PART_CB_CACHE (off by default) and counts each segment.
#   Falsifier: tg16 moves >= 0.8 ms in both orders -> exposed; flat while the
#   copy/patch counters fall to ~0 -> overlapped.
#
# IDENTITY (verify before trusting a row)
#   binary  build_rev.txt must be the h547 worktree build (0a1a2e02f+h547)
#   card    HL-225, real device (the hlthunk attestation line, not MOCK)
#   LUT     the runtime `TPC function LUT arena` line (h525: a fresh --output
#           tree has none and faults the card)
#   model   27B Qwen3.8-27B-q4.gguf, tg16 -p 0 -n 16 -ngl 99 -nkvo 1 -r 3
#
# ARMS
#   lut          1B Q4_0 verbose tiny load -> the LUT arena line (no 27B load)
#   ab <a> [b]   one 27B load per arm, in the given order. arm = on|off
#                on  = GGML_GAUDI_PART_CB_CACHE=1
#                off = GGML_GAUDI_PART_CB_CACHE=0
#                H547_TIMING=1 (default) -> segment counters (the ON arm also
#                skips four steady_clock reads per partition, so its delta is
#                instrumented, not shipped); H547_TIMING=0 -> the shipped-shape
#                clean pair. Both arms in ONE invocation share the value.
#                each arm also dumps the first 64 CBs (any kernel) and prints
#                a sha256 over them -- the byte-identity proof (OFF vs ON).
#   Counters come from GGML_GAUDI_LAUNCH_TIMING=1 at launcher teardown.
#
# Usage: ./h547_probe.sh lut | ab off on | ab on off
set -u

[ -d /mnt/build_gaudi ] || { echo "h547: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
DIFF="$(cat H547_DIFF.txt 2>/dev/null || echo missing)"
echo "[h547] rev $REV  source-diff-sha256 $DIFF"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

attest() { # $1 = log
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() { # $1 = log, $2 = rc
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  RESULT: DEVICE FAULT (verbatim):"
        grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|upload failed|ioctl failed|submit rejected|llama_bench: error' "$1" | sed 's/^/    /'
        return 3
    fi
    if [ "$2" -ne 0 ]; then
        echo "  RESULT: FAIL (exit $2, not a known fault). Tail:" >&2
        tail -20 "$1" | sed 's/^/    /' >&2
        return "$2"
    fi
    return 0
}

ts_of() { # $1 = log, $2 = test
    awk -F'|' -v t="$2" '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == t { v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", v); split(v, a, " "); print a[1]; exit }
    ' "$1"
}

# ------------------------------------------------------------------ gates --
lut_gate() { # static: the LUT arena files must be present in the tree
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    echo "  LUT files: $(ls /mnt/build_gaudi/kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2
        exit 1
    fi
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
}

lut_arm() {
    local log="$OUT/h547_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    lut_gate
    echo "=== h547 LUT proof (1B Q4_0 verbose tiny load) rev $REV log: $log ==="
    ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    else
        echo "  !! no LUT arena line -- refusing to run the cell (h525)" >&2
        return 1
    fi
}

one_arm() { # $1 = on|off
    local arm="$1"
    local log="$OUT/h547_ab_${arm}.$REV.log" rc ts ms d n dig
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    if [ "$arm" = on ]; then export GGML_GAUDI_PART_CB_CACHE=1; else export GGML_GAUDI_PART_CB_CACHE=0; fi
    export GGML_GAUDI_BATCH=1
    # H547_TIMING=0 gives the shipped-shape pair (no steady_clock in the loop);
    # the default 1 gives the segment counters. Both orders in ONE invocation
    # must use the same value.
    export GGML_GAUDI_LAUNCH_TIMING="${H547_TIMING:-1}"
    d="/tmp/h547_cb_$arm"
    rm -rf "$d"; mkdir -p "$d"
    # no kernel filter: the first N dumps are the same op sequence in both arms
    export GGML_GAUDI_CB_DUMP="$d"
    export GGML_GAUDI_CB_DUMP_MAX=64
    echo "=== h547 arm=$arm (27B tg16, rev $REV) log: $log ==="
    echo "  env: GGML_GAUDI_PART_CB_CACHE=$GGML_GAUDI_PART_CB_CACHE BATCH=1 LAUNCH_TIMING=$GGML_GAUDI_LAUNCH_TIMING CB_DUMP=any/64"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    ts="$(ts_of "$log" tg16)"
    [ -n "$ts" ] || { echo "  !! no tg16 row (empty run?)" >&2; tail -10 "$log" | sed 's/^/    /' >&2; return 4; }
    ms="$(awk -v t="$ts" 'BEGIN{printf "%.3f", 1000.0/t}')"
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    echo "  MEASURED arm=$arm tg16: $ts t/s = $ms ms/token (timing=$GGML_GAUDI_LAUNCH_TIMING)"
    echo "  counters:"
    grep -E '\[gaudi-timing\] (part_|--- part_cb_memo)' "$log" | sed 's/^/    /' || echo "    (none -- timing off by design)"
    n=$(ls "$d" 2>/dev/null | wc -l)
    if [ "$n" -gt 0 ]; then
        dig=$(cat "$d"/*.bin | sha256sum | awk '{print $1}')
        echo "  CBBYTES arm=$arm files=$n sha256=$dig"
    else
        echo "  CBBYTES arm=$arm files=0 NO PROOF"
    fi
    unset GGML_GAUDI_CB_DUMP GGML_GAUDI_CB_DUMP_MAX
    return 0
}

ab_arm() {
    local a
    for a in "$@"; do
        case "$a" in
            on|off) ;;
            *) echo "h547: bad arm '$a' (on|off)" >&2; return 1 ;;
        esac
    done
    echo "### h547 A/B order: $* (one 27B load per arm) rev $REV start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    for a in "$@"; do
        one_arm "$a" || { echo "### arm $a FAILED -- stopping before another 27B load" >&2; return 1; }
        echo
    done
    echo "### h547 A/B end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

# ------------------------------------------------------------------ bytes --
# The byte-identity proof, on the 1B (0.7 GiB, no 27B load): the cb_dump hook
# fires AFTER the patches / memo lookup, so a sha256 over the dumped files is a
# hash over the finished CB. OFF must equal ON; the memo only reuses the bytes
# a miss would have written.
one_small() { # $1 = on|off
    local arm="$1"
    local log="$OUT/h547_bytes_${arm}.$REV.log" rc d n dig
    if [ "$arm" = on ]; then export GGML_GAUDI_PART_CB_CACHE=1; else export GGML_GAUDI_PART_CB_CACHE=0; fi
    export GGML_GAUDI_BATCH=1
    export GGML_GAUDI_LAUNCH_TIMING=0
    d="/tmp/h547_cb1b_$arm"
    rm -rf "$d"; mkdir -p "$d"
    # no kernel filter: both arms dump the same op sequence
    export GGML_GAUDI_CB_DUMP="$d"
    export GGML_GAUDI_CB_DUMP_MAX=256
    echo "=== h547 bytes arm=$arm (1B Q4_0 tg16, rev $REV) log: $log ==="
    ./llama-bench -m "$MQ0" -p 0 -n 16 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    n=$(ls "$d" 2>/dev/null | wc -l)
    if [ "$n" -gt 0 ]; then
        dig=$(cat "$d"/*.bin | sha256sum | awk '{print $1}')
    else
        dig="NONE"
    fi
    echo "  CBBYTES arm=$arm files=$n sha256=$dig"
    unset GGML_GAUDI_CB_DUMP GGML_GAUDI_CB_DUMP_MAX
    return 0
}

bytes_arm() {
    local a
    for a in "$@"; do
        one_small "$a" || { echo "### bytes arm $a FAILED" >&2; return 1; }
        echo
    done
}

case "${1:-}" in
    lut) lut_arm ;;
    ab)  shift; [ $# -ge 1 ] || { echo "h547: ab needs at least one arm" >&2; exit 1; }; ab_arm "$@" ;;
    bytes) shift; if [ $# -eq 0 ]; then set -- on off; fi; bytes_arm "$@" ;;
    *)   echo "usage: $0 lut | ab <on|off> [on|off] | bytes [on|off] [on|off]" >&2; exit 1 ;;
esac
