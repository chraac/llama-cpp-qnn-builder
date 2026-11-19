#!/bin/bash
# h545 -- the gap's ground truth: is the device idle for the 22.12 ms/token
# host gap, or is the "island" an accounting artifact of the `pass` bracket?
#
# WHAT THIS BUILDS ON
#   The h538 cell (2d88d855c, -p 32 -n 32 -ngl 99 -nkvo 1 -r 1) decomposes a
#   token into raw gap 82.02 / pass-union 59.11 / host-only 22.12 / d2h 5.53 /
#   island 16.58 ms. Every `pass` row is a HOST span (submit -> deferred wait);
#   the agent that answers "was the device busy there" must come from the
#   device's own clock. This arm runs the same cell with GGML_GAUDI_DEV_RET=1,
#   which (dev build with -DGGML_GAUDI_PROFILING=on) wraps each queue's chunk
#   run in every pass with two MSG_LONG op=1 packets: a timestamp at dispatch
#   and one at retire (eng_msg). Those are the device's ticks, not the host's.
#
# MEASUREMENT-ONLY
#   The dev tree carries an uncommitted instrumentation diff (gaudi-cb.{h,cpp},
#   gaudi-launch-hlthunk.cpp, gaudi-prof.h). It emits CSV kinds `dev_ret`
#   (t0=start tick, dur=end-start ticks, a=pass, b=qid) and `dev_anchor`
#   (t0=host now_us at the CS wait, dur=max end tick of that pass). It is inert
#   unless GGML_GAUDI_DEV_RET is set. The tree is a profiling build: a
#   profiled binary is a deliberate artifact, never a clean A/B.
#
# ARMS
#   lut      1B Q4_0 -p 0 -n 2 -v -> the runtime `TPC function LUT arena` line
#            (a 1B load, not a 27B load; h525: no model load without the arena)
#   1bdev    the instrument MECHANICS on a 1B Q4_0 load (DEV_RET=1, -p 0 -n 8):
#            does a QMAN MSG_LONG op=1 write into host-mapped memory and do the
#            rows fit one linear clock? This is the cheap gate in front of the
#            27B: if the primitive is illegal or inert, stop here.
#   time27   the h538 cell with the device timeline on:
#            -p 32 -n 32 -ngl 99 -nkvo 1 -r 1 -> h545_time27.<rev>.{log,csv}
#   all      lut, 1bdev (gated), then time27
#
# Usage: ./h545_probe.sh lut | 1bdev | time27 | all
set -u

[ -d /mnt/build_gaudi ] || { echo "h545: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    echo "  LUT: $(ls /mnt/build_gaudi/kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then
        echo "  !! LUT arena incomplete -- refusing to load a model (h525)" >&2; exit 1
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

lut_arm() {
    local log="$OUT/h545_lut.$REV.log" rc
    [ -f "$M1B" ] || { echo "  !! 1B model missing: $M1B (cannot prove the runtime LUT line)" >&2; return 1; }
    echo "=== h545 LUT proof (1B Q4_0 tiny load) rev $REV log: $log ==="
    ./llama-bench -v -m "$M1B" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    echo "  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    elif grep -q 'no TPC function LUTs' "$log"; then
        echo "  !! runtime reports NO LUTs -- refusing the 27B" >&2; return 1
    else
        echo "  !! no LUT arena line in the verbose run -- cannot prove the LUT" >&2; return 1
    fi
}

# The instrument's liveness/legality gate on a cheap model: a QMAN MSG_LONG
# op=1 must (a) not fault the device and (b) produce a bounded, advancing set
# of ticks with one linear host<->device map. Anything else stops the lane
# before the 27B is spent.
one_dev() { # $1 = label, $2 = model, $3 = n_predict
    local label="$1" model="$2" n="$3"
    local log="$OUT/h545_${label}.$REV.log" csv="$OUT/h545_${label}.$REV.csv" rc
    [ -f "$model" ] || { echo "  !! model missing: $model" >&2; return 1; }
    rm -f "$csv"
    echo "=== h545 $label -- $model, -p 0 -n $n -ngl 99 -nkvo 1 -r 1, DEV_RET=1 (rev $REV) ==="
    echo "  log: $log  csv: $csv"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_DEV_RET=1 GGML_GAUDI_PROFILE="$csv" \
        ./llama-bench -m "$model" -p 0 -n "$n" -ngl 99 -nkvo 1 -r 1 > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -m1 'h545-devret' "$log" | sed 's/^/  /' || echo "  !! no [h545-devret] line"
    grep -m1 'h545 dev_ret ring' "$log" | sed 's/^/  /' || true
    local nd na
    nd=$(awk -F, '$1=="dev_ret"{n++} END{print n+0}' "$csv" 2>/dev/null)
    na=$(awk -F, '$1=="dev_anchor"{n++} END{print n+0}' "$csv" 2>/dev/null)
    local np
    np=$(awk -F, '$1=="pass"{n++} END{print n+0}' "$csv" 2>/dev/null)
    echo "  passes=$np dev_ret=$nd dev_anchor=$na"
    echo "  first dev rows:"; grep -m 6 -E '^dev_' "$csv" 2>/dev/null | sed 's/^/    /' || true
    # mechanics gate: rows exist, a substantial share run, ticks are positive
    # and (per queue) advance, and every anchor has a larger tick than the
    # previous anchor's (a monotone device clock)
    if ! awk -F, -v np="$np" '
        $1=="dev_ret" { n++; if ($4+0 > 0) pos++ ; if ($4+0 < 0) neg++ }
        $1=="dev_anchor" { na++; t=$4+0; if (na>1 && t < prev) back++; prev=t }
        END {
            if (n < 0.5*np*2) { print "dev_ret rows " n " < one per pass*queue?"; exit 1 }
            if (pos < 0.95*n) { print "non-positive spans: " (n-pos) "/" n; exit 1 }
            if (neg > 0) { print "negative spans: " neg; exit 1 }
            if (na < 10) { print "anchors " na " < 10"; exit 1 }
            if (back > 0.01*na) { print "non-monotone anchors: " back "/" na; exit 1 }
            print "MECHANICS OK: " n " spans over " na " anchors"
        }' "$csv"
    then
        echo "  !! dev_ret mechanics FAILED -- stop before the 27B" >&2
        return 1
    fi
}

time27_arm() {
    local log="$OUT/h545_time27.$REV.log" csv="$OUT/h545_time27.$REV.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h545 time27 -- 27B Q4_0, -p 32 -n 32 -ngl 99 -nkvo 1 -r 1, DEV_RET=1 (rev $REV) ==="
    echo "  log: $log"
    echo "  csv: $csv"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_DEV_RET=1 GGML_GAUDI_PROFILE="$csv" \
        ./llama-bench -m "$M27" -p 32 -n 32 -ngl 99 -nkvo 1 -r 1 > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -m1 'h545-devret' "$log" | sed 's/^/  /' || echo "  !! no [h545-devret] line -- instrument did not arm"
    grep -m1 'h545 dev_ret ring' "$log" | sed 's/^/  /' || true
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /' || true
    echo "  csv rows: $(wc -l < "$csv" 2>/dev/null || echo 0)"
    for k in graph op pass copy gap token sync dev_ret dev_anchor; do
        printf '    %-10s %s\n' "$k" "$(awk -F, -v k="$k" '$1==k{n++} END{print n+0}' "$csv" 2>/dev/null)"
    done
    echo "  first dev rows (liveness):"
    grep -m 6 -E '^dev_(ret|anchor),' "$csv" 2>/dev/null | sed 's/^/    /' || echo "    !! NONE"
}

# ------------------------------------------------------------- dispatch ---
lut_gate   # hard gate: no model load without the LUT arena on the mounted tree
case "${1:-}" in
    lut)    lut_arm ;;
    "1bdev") one_dev 1bdev "$M1B" 8 ;;
    time27) time27_arm ;;
    all)    lut_arm || exit $?; echo; one_dev 1bdev "$M1B" 8 || exit $?; echo; time27_arm ;;
    *) echo "usage: $0 lut | 1bdev | time27 | all" >&2; exit 2 ;;
esac
