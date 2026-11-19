#!/bin/bash
# h556 -- the prefill law at the ship: re-fit W(n) on a3ddffae0.
#
# WHAT THIS SETTLES
#   The published law W = 180.713 + 9.08611n + 0.000543446n^2 (RMS 37.85 ms,
#   c at 9.41 sigma, quadratic to 2048) is a PRE-SHIP fit at 879df48fc. h552
#   shipped copy_stage_max 4 -> 32 MiB and moved every prefill absolute ~4 %,
#   so every coefficient is stale and the 8192 prediction (111,084.2 ms /
#   73.75 t/s) is a pre-ship extrapolation. Does the ship's eight-point set
#   re-fit a quadratic (|c|/se >= 3), a linear law, or neither -- and does
#   the 8192 point fall inside the fitted band this time?
#
# IDENTITY (verify before running)
#   binary  build_rev.txt = a3ddffae0, PROFILING off; this lane REUSES h555's
#           tree (build_gaudi_h555), it does not build.
#   card    chraac@192.168.1.115, HL-225, real device (hlthunk launcher)
#   model   27B Qwen3.8-27B-q4.gguf; regime -nkvo 1
#
# ARMS (one container each; two 27B loads total)
#   large  one process: -p 1024,2048,4096,8192 -n 0 -r 4 -lm dio
#          pp8192 is ~8 min of compute and ~17 GiB of host KV: one process,
#          -lm dio, no second 27B load in this arm.
#   small  one process: -p 32,128,256,512 -n 0 -r 4
#          pp512 here must agree with h555's pp512 inside 3.3 % -- that is
#          the cross-check that both lanes measured one carrier.
#   quiet  card-free-ish pre-gate: numeric hl-smi + the wall clock, so the
#          record can name the window (a rep within ~75 s of a KMD reset is
#          void, h550).
#
# A rep spread > 5 % marks that arm "undecided -- contention"; it is NOT
# averaged into the law. A MOCK line or a missing hlthunk attestation voids
# the run. A device fault is recorded verbatim and the arm STOPS.
# Usage: ./h556_probe.sh quiet | large | small
set -u

[ -d /mnt/build_gaudi ] || { echo "h556: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2
        exit 1
    fi
    echo "  LUT: func32 $(stat -c %s "$b" 2>/dev/null || echo ?) B / func $(stat -c %s "$a" 2>/dev/null || echo ?) B, rev $REV"
}

attest() {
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

# every "| model | test | mean ± sd |" row, with the per-rep ms computed
rows() { # $1 = log
    awk -F'|' '
        NF >= 4 {
            m = $2; t = $(NF-2); v = $(NF-1);
            gsub(/^[ \t]+|[ \t]+$/, "", m); gsub(/^[ \t]+|[ \t]+$/, "", t); gsub(/^[ \t]+|[ \t]+$/, "", v);
            if (t ~ /^pp[0-9]+$/) {
                split(v, a, " ");
                n = substr(t, 3) + 0;
                printf "    %-24s %-8s %s t/s  sd %s  = %.2f ms\n", m, t, a[1], a[3], n * 1000.0 / a[1]
            }
        }
    ' "$1"
}

one_arm() { # $1 = tag, $2 = -p list, $3 = reps
    local tag="$1" plist="$2" reps="$3"
    local log="$OUT/h556_${tag}.$REV.log" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h556 $tag (27B, rev $REV) log: $log ==="
    echo "  cell: -p $plist -n 0 -ngl 99 -nkvo 1 -r $reps -lm dio"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench -m "$M27" -p "$plist" -n 0 -ngl 99 -nkvo 1 -r "$reps" -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    rows "$log"
}

quiet_arm() {
    echo "=== h556 quiet pre-gate, rev $REV, $(date -u '+%Y-%m-%d %H:%M:%S') UTC ==="
    echo "  hl-smi memory.used (numeric required):"
    hl-smi -Q index,memory.used --format csv,noheader 2>&1 | sed 's/^/    /'
    echo "  containers:"
    docker ps --format '    {{.Names}} {{.Status}}' 2>&1 | head -5
    echo "  A N/A or a peer container => wait; a reset within 75 s => void (h550)."
}

case "${1:-}" in
    quiet) quiet_arm ;;
    large) lut_gate; one_arm large "1024,2048,4096,8192" 4 ;;
    small) lut_gate; one_arm small "32,128,256,512" 4 ;;
    *) echo "usage: $0 quiet|large|small" >&2; exit 2 ;;
esac
