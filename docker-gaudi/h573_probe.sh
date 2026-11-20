#!/bin/bash
# h573 -- the 8192 regime: pre-ship 0a1a2e02f vs shipped a3ddffae0 at pp4096/pp8192.
#
# WHAT THIS SETTLES
#   h556 measured the ship's pp8192 at 127,880.11 ms / 64.06 +- 0.65 (1.01 %
#   spread) at a3ddffae0; the pre-ship h550 read 113,243 ms / 72.34 +- 8.70 at
#   0a1a2e02f (+12.93 %). Was the elevation the SHIP (copy_stage_max 4 -> 32
#   MiB) or the 17 GiB host-resident KV's placement under -nkvo 1? The two
#   revs differ by ONE line (the staging constant), so a pre-ship binary run
#   TODAY on the same quiet card decides it.
#
# IDENTITY (verify before running)
#   ship  build_gaudi_h556            build_rev.txt = a3ddffae0, PROFILING off
#   pre   build_gaudi_h573_pre        build_rev.txt = 0a1a2e02f, PROFILING off
#   model 27B Qwen3.8-27B-q4.gguf; regime -nkvo 1; same container shape.
#
# ARMS (one 27B process each; ONE process per invocation -- ~8 min of compute
#       and ~17 GiB of host KV at 8192, so never two at once)
#   lut     1B Q4_0 verbose tiny load -> the `TPC function LUT arena` line.
#           PROVE the arena before ANY 27B load (h525: a fresh tree faults).
#   pp4096  llama-bench -p 4096 -n 0 ... -r 4
#   pp8192  llama-bench -p 8192 -n 0 ... -r 4
#
# A rep spread > 5 % marks the cell "undecided -- contention"; it is NOT
# averaged in. A MOCK line or a missing hlthunk attestation voids the run.
# A device fault is recorded verbatim and the arm STOPS (0 faults budgeted).
# Usage: ./h573_probe.sh lut | pp4096 | pp8192
set -u

[ -d /mnt/build_gaudi ] || { echo "h573: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2
        exit 1
    fi
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
}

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

# mean t/s, sd, ms, spread% from the pp row
rows() { # $1 = log
    awk -F'|' '
        NF >= 4 {
            m = $2; t = $(NF-2); v = $(NF-1);
            gsub(/^[ \t]+|[ \t]+$/, "", m); gsub(/^[ \t]+|[ \t]+$/, "", t); gsub(/^[ \t]+|[ \t]+$/, "", v);
            if (t ~ /^pp[0-9]+$/) {
                split(v, a, " ");
                n = substr(t, 3) + 0;
                ms = n * 1000.0 / a[1];
                sp = (a[3] != "") ? a[3] / a[1] * 100.0 : 0;
                printf "    %-24s %-8s %s t/s  sd %s  = %.2f ms  spread %.2f%%\n", m, t, a[1], (a[3]==""?"?":a[3]), ms, sp
            }
        }
    ' "$1"
}

cell_arm() { # $1 = size, $2 = tag
    local n="$1" tag="$2"
    local log="$OUT/h573_${tag}.$REV.log" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h573 $tag (27B, rev $REV) log: $log ==="
    echo "  cell: -p $n -n 0 -ngl 99 -nkvo 1 -r 4 -lm dio   (one 27B process)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench -m "$M27" -p "$n" -n 0 -ngl 99 -nkvo 1 -r 4 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    rows "$log"
    grep -m1 '^build:' "$log" | sed 's/^/    /'
}

lut_arm() {
    local log="$OUT/h573_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h573 lut proof (1B Q4_0, verbose tiny load) rev $REV log: $log ==="
    echo "  LUT files: $(ls kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    elif grep -q 'no TPC function LUTs' "$log"; then
        echo "  !! runtime reports NO LUTs -- refusing to run (h525)" >&2
        return 1
    else
        echo "  !! no LUT arena line in the verbose run -- cannot prove the LUT" >&2
        return 1
    fi
}

case "${1:-}" in
    lut)    lut_gate; lut_arm ;;
    pp4096) lut_gate; cell_arm 4096 pp4096 ;;
    pp8192) lut_gate; cell_arm 8192 pp8192 ;;
    *) echo "usage: $0 lut|pp4096|pp8192" >&2; exit 2 ;;
esac
