#!/bin/bash
# h552 decode gate for the copy_stage_max lever (4 MiB vs 32 MiB).
#
# The prefill win is bought by bouncing 12-24 MiB d2h copies through the
# session staging buffer instead of map/unmap. Decode makes ~337 copies/token,
# all expected <= 4 MiB (already bounced) -- this gate measures whether the
# raised constant costs anything there.
#
# Both arms are the SAME build kind (profiling on, profiler OFF at run time),
# preserved as arm4/ (copy_stage_max = 4 MiB, rev 0a1a2e02f) and arm32/
# (32 MiB, rev 0a1a2e02f-s32) inside /mnt/build_gaudi. The kernel dir and LUT
# are shared (GGML_GAUDI_KERNEL_PATH is absolute); LD_LIBRARY_PATH is set to
# the arm dir so no library is taken from the other arm.
#
# Cell: 27B Q4_0 tg16  -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio  (one 27B load)
# Pairs (ABBA): pair1 = a then b; pair2 = b then a.
# Each invocation: 1B LUT proof, 1B text witness per arm, then the two 27B
# cells (2 x 27B loads, the card-host budget).
#
# Usage (inside the device container): ./h552_decode.sh pair1|pair2
set -u

[ -d /mnt/build_gaudi ] || { echo "h552_decode: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf
M1B=/mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
MQ0=/mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
PAIR="${1:-}"
case "$PAIR" in
    pair1) ORDER="a b" ;;
    pair2) ORDER="b a" ;;
    *) echo "usage: $0 pair1|pair2" >&2; exit 2 ;;
esac

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

attest() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  /'
    return 0
}

fault_gate() {
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  RESULT: DEVICE FAULT (verbatim):" >&2
        grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|upload failed|ioctl failed|submit rejected|llama_bench: error' "$1" | sed 's/^/    /' >&2
        return 3
    fi
    if [ "$2" -ne 0 ]; then
        echo "  RESULT: FAIL (exit $2). Tail:" >&2; tail -15 "$1" | sed 's/^/    /' >&2; return "$2"
    fi
    return 0
}

arm_dir() { [ "$1" = a ] && echo arm4 || echo arm32; }
arm_tag() { [ "$1" = a ] && echo 0a1a2e02f || echo 0a1a2e02f-s32; }

lut_arm() { # one 1B verbose tiny load; the arena line is the gate (h525)
    local d; d="$(arm_dir "$1")"
    local log="$OUT/h552_dlut.$PAIR.$(arm_tag "$1").log" rc
    echo "=== LUT proof ($d) ==="
    LD_LIBRARY_PATH=/mnt/build_gaudi/$d ./$d/llama-bench -v -m "$MQ0" -p 0 -n 2 \
        -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    else
        echo "  !! no LUT arena line -- refusing the 27B" >&2; return 1
    fi
}

text_arm() { # greedy 1B decode text: the decode-side identity witness
    local a="$1" d log rc h
    d="$(arm_dir "$a")"; log="$OUT/h552_dtext.$a.$PAIR.$(arm_tag "$a").log"
    echo "=== text $a ($d) ==="
    LD_LIBRARY_PATH=/mnt/build_gaudi/$d ./$d/llama-cli -m "$M1B" -p France -n 16 \
        -ngl 99 -nkvo -st --temp 0 > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    h="$(sed -n '/^> France$/,/^Exiting/p' "$log" \
          | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' | sha256sum | cut -d' ' -f1)"
    [ "$h" = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ] && {
        echo "  !! EMPTY generation" >&2; return 1; }
    echo "  TEXT $a sha256 $h"
}

cell() { # one 27B tg16 load
    local a="$1" d log rc ts
    d="$(arm_dir "$a")"; log="$OUT/h552_tg16.$a.$PAIR.$(arm_tag "$a").log"
    echo "=== cell $PAIR $a ($d, $(arm_tag "$a")) ==="
    echo "  lib sha256: $(sha256sum /mnt/build_gaudi/$d/libggml-gaudi.so | cut -d' ' -f1)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    LD_LIBRARY_PATH=/mnt/build_gaudi/$d ./$d/llama-bench -m "$M27" -p 0 -n 16 \
        -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -E '^\| qwen' "$log" | sed 's/^/    /'
    ts="$(grep -E '^\| qwen' "$log" | awk -F'|' '{v=$(NF-1); gsub(/^[ \t]+|[ \t]+$/,"",v); split(v,x," "); print x[1]; exit}')"
    [ -n "$ts" ] || { echo "  !! no tg16 row" >&2; tail -8 "$log" | sed 's/^/    /' >&2; return 4; }
    echo "  RESULT $PAIR $a t/s=$ts ms_per_token=$(awk -v t="$ts" 'BEGIN{printf "%.4f",1000/t}')"
}

lut_arm a || { echo "### LUT failed -- no 27B load" >&2; exit 1; }
text_arm a || exit 1
text_arm b || exit 1
for a in $ORDER; do
    cell "$a" || { echo "### cell $a FAILED -- stopping (0 faults budgeted)" >&2; exit 1; }
done
echo "### pair $PAIR done: $ORDER"
