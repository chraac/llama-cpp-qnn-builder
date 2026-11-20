#!/bin/bash
# h568 -- the decode token's DEVICE consumers (L2/L3/L4 of h567's ladder).
#
# WHAT THIS SETTLES
#   h567 reconciled the token and left the device half unresolved: on the tagged
#   carrier (build_gaudi_h557 = a3ddffae0 + docker-gaudi/h545_devret.patch,
#   -DGGML_GAUDI_PROFILING=on) the device is 47-53 % of the token, but no
#   instrument names a consumer. This probe pairs every `pass` row (the device
#   bracket) with its per-queue device-clock intervals (dev_ret, DEV_RET=1) and
#   with the ordered list of batch ops the pass is made of (BATCH_TRACE=1), then
#   prices the same op names on the BATCH=0 carrier where the pass span IS the
#   device time.
#
# ARMS (one container each; 2 x 27B loads total, one per 27B arm)
#   lut    LUT arena gate + the DEV_RET mechanics proof on a 1B Q4_0 load
#          (-p 0 -n 8): the ring arms, the ticks advance, one linear clock.
#          A 1B load, not a 27B load. Nothing is spent without this.
#   a      L2: 27B Q4_0 -p 0 -n 16 -ngl 99 -nkvo 1 -r 3, shipped BATCH=1,
#          PROFILE=csv + DEV_RET=1 + BATCH_TRACE=1 -> h568_a.<rev>.{log,csv}
#          (the trace text goes to stderr in the same log; the CSV pairing is
#          by count, never by interleaving).
#   b      L3: the same cell on GGML_GAUDI_BATCH=0 (one CS per op; the pass
#          span is the op's device time) -> h568_b.<rev>.{log,csv}
#
# A MOCK line, a missing hlthunk attestation or a device fault voids the arm;
# a fault stops the lane (0 faults budgeted). --env cannot reach a knob the
# compose file does not list, so every knob here is set INSIDE the container.
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h568_probe.sh lut | a | b
set -u

[ -d /mnt/build_gaudi ] || { echo "h568: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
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
        echo "  RESULT: DEVICE FAULT (verbatim):" >&2
        grep -nE 'not completed|no pass snapshot|LIN_DMA|repack|upload failed|ioctl failed|submit rejected|llama_bench: error' "$1" | sed 's/^/    /' >&2
        return 3
    fi
    if [ "$2" -ne 0 ]; then
        echo "  RESULT: FAIL (exit $2, not a known fault). Tail:" >&2
        tail -20 "$1" | sed 's/^/    /' >&2
        return "$2"
    fi
    return 0
}

kinds() { # $1 = csv
    for k in graph op pass token gap copy sync stage dev_ret dev_anchor api; do
        printf '    %-10s %s\n' "$k" "$(awk -F, -v k="$k" '$1==k{n++} END{print n+0}' "$1" 2>/dev/null)"
    done
}

mech_gate() { # $1 = csv: rows exist, spans positive, anchors monotone
    awk -F, '
        $1=="dev_ret"    { n++; if ($4+0 > 0) pos++; if ($4+0 < 0) neg++ }
        $1=="dev_anchor" { na++; t=$4+0; if (na>1 && t < prev) back++; prev=t }
        END {
            if (n < 100)          { print "dev_ret rows " n " < 100"; exit 1 }
            if (pos < 0.95*n)     { print "non-positive spans: " (n-pos) "/" n; exit 1 }
            if (neg > 0)          { print "negative spans: " neg; exit 1 }
            if (na < 10)          { print "anchors " na " < 10"; exit 1 }
            if (back > 0.01*na)   { print "non-monotone anchors: " back "/" na; exit 1 }
            print "MECHANICS OK: " n " spans over " na " anchors"
        }' "$1"
}

# ------------------------------------------------------------------ arms --
lut_arm() { # 1B DEV_RET mechanics + LUT line
    local log="$OUT/h568_lut.$REV.log" csv="$OUT/h568_lut.$REV.csv" rc
    [ -f "$M1B" ] || { echo "  !! model missing: $M1B" >&2; return 1; }
    rm -f "$csv"
    echo "=== h568 lut/mechanics -- 1B Q4_0 -p 0 -n 8 -r 1, DEV_RET=1 (rev $REV) ==="
    echo "  log: $log  csv: $csv"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_DEV_RET=1 GGML_GAUDI_PROFILE="$csv" \
        ./llama-bench -v -m "$M1B" -p 0 -n 8 -ngl 99 -nkvo 1 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -m1 'h545-devret' "$log" | sed 's/^/  /' || echo "  !! no [h545-devret] line -- instrument did not arm"
    grep -m1 'h545 dev_ret ring' "$log" | sed 's/^/  /' || true
    grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  /' || echo "  !! no LUT arena runtime line"
    kinds "$csv"
    mech_gate "$csv" || { echo "  !! DEV_RET mechanics FAILED -- no 27B load" >&2; return 1; }
}

cell() { # $1 = arm tag, $2 = extra env assignments (may be empty), $3 = use trace
    local tag="$1" envs="$2" trace="$3"
    local log="$OUT/h568_${tag}.$REV.log" csv="$OUT/h568_${tag}.$REV.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h568 $tag -- 27B Q4_0 -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 (rev $REV) ==="
    echo "  carrier: BATCH=${GGML_GAUDI_BATCH:-<default 1>} ${envs}"
    echo "  log: $log"
    echo "  csv: $csv"
    echo "  lib sha256: $(sha256sum ./libggml-gaudi.so | cut -d' ' -f1)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    env $envs GGML_GAUDI_PROFILE="$csv" ${trace:+GGML_GAUDI_BATCH_TRACE=1} \
        ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -m1 'h545-devret' "$log" | sed 's/^/  /' || echo "  (no dev_ret line)"
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /' || true
    echo "  csv rows: $(wc -l < "$csv" 2>/dev/null || echo 0)"
    kinds "$csv"
    if [ "$tag" = a ]; then
        echo "  batch op trace lines: $(grep -c 'ggml-gaudi: batch op ' "$log" 2>/dev/null || echo 0)"
        echo "  distinct kernel names:"
        grep -o 'batch op [0-9]*: [a-z0-9_]*' "$log" 2>/dev/null | sed 's/.*: //' | sort | uniq -c | sort -rn | head -30 | sed 's/^/    /'
        mech_gate "$csv" || { echo "  !! DEV_RET mechanics FAILED" >&2; return 1; }
    fi
}

# ------------------------------------------------------------- dispatch ---
lut_gate   # hard gate: no model load without the LUT arena on the mounted tree
case "${1:-}" in
    lut) lut_arm ;;
    a)   cell a "GGML_GAUDI_DEV_RET=1" 1 ;;
    b)   cell b "GGML_GAUDI_BATCH=0" 0 ;;
    *) echo "usage: $0 lut | a | b" >&2; exit 2 ;;
esac
