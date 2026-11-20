#!/bin/bash
# h579 -- the l_pre internal split: which of deps-scan / dep-index / part_list
# owns the 10.19 us/op, and does any clear 0.58 us/op (0.8 ms/token)?
#
# ONE build: a3ddffae0-lineage dev tip + the self-contained h579 split timer in
# gaudi-launch-hlthunk.cpp (inert unless GGML_GAUDI_LPRE_SPLIT). One 27B load,
# tg16 `-p 0 -n 16 -ngl 99 -nkvo 1 -r 3`, shipped BATCH. The timer build's own
# level is never a cell -- only its shares.
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h579_probe.sh lut | split
#     lut    1B Q4_0 verbose tiny load -- proves the LUT arena (hard gate)
#     split  the 27B split cell (item 1)
# A MOCK attestation, a missing hlthunk attestation or a device fault voids the
# arm; a fault stops the lane (0 faults budgeted).
set -u

[ -d /mnt/build_gaudi ] || { echo "h579: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error|llama-cli: error'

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

lut_arm() {
    local log="$OUT/h579_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h579 LUT proof (1B Q4_0 verbose tiny load) rev $REV log: $log ==="
    ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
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

split_arm() {
    local log="$OUT/h579_split.$REV.log" csv="$OUT/h579_lpre.$REV.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h579 l_pre split cell (27B tg16, -p 0 -n 16 -ngl 99 -nkvo 1 -r 3) rev $REV ==="
    echo "  log: $log"
    echo "  split csv: $csv"
    echo "  lib sha256: $(sha256sum ./libggml-gaudi.so | cut -d' ' -f1)"
    echo "  carrier: BATCH=${GGML_GAUDI_BATCH:-<default>} (shipped batch ON)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_LPRE_SPLIT="$csv" GGML_GAUDI_PROFILE="$csv.prof" \
        ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /' || true
    echo "  --- h579 split row (us/op) ---"
    grep -E '^#h579|^seg,' "$csv" 2>/dev/null | sed 's/^/    /' || \
        grep -E '^#h579|^seg,' "$log" | sed 's/^/    /'
    echo "  --- item-1 verdict (bar 0.58 us/op) ---"
    awk -F, '
        /^seg,ALL/ {
            # columns after seg,op,n: deps, idx, plan, total
            d=$4; i=$5; p=$6; t=$7
            printf "    l_pre_deps %.3f  l_pre_idx %.3f  l_pre_plan %.3f  sum %.3f  total %.3f  cover %.1f%%\n",
                   d, i, p, d+i+p, t, (t>0? 100.0*(d+i+p)/t : 0)
            bar=0.58; win="NONE (CLOSE: l_pre is a spread)"
            if (d>=bar && d>=i && d>=p) win="l_pre_deps"
            else if (i>=bar && i>=d && i>=p) win="l_pre_idx"
            else if (p>=bar && p>=d && p>=i) win="l_pre_plan"
            printf "    WINNER: %s\n", win
        }
    ' "$csv" 2>/dev/null || true
}

cell_ts() { # $1 = log, $2 = test; the row ends "| <test> | <mean> ± <sd> |"
    awk -F'|' -v t="$2" '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == t { v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", v); split(v, a, " "); print a[1]; exit }
    ' "$1"
}

tg_arm() { # $1 = arm tag (shipped|edited); token cell WITHOUT the split knob
    local arm="${1:-arm}" log="$OUT/h579_tg_$1.$REV.log" rc ts
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h579 tg16 token arm $arm (no knob) rev $REV ==="
    echo "  log: $log"
    echo "  lib sha256: $(sha256sum ./libggml-gaudi.so | cut -d' ' -f1)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    ts="$(cell_ts "$log" tg16)"
    [ -n "$ts" ] || { echo "  !! no tg16 row" >&2; tail -8 "$log" | sed 's/^/    /' >&2; return 4; }
    echo "  RESULT arm=$arm t/s=$ts ms_per_token=$(awk -v t="$ts" 'BEGIN{printf "%.4f",1000/t}')"
}

text_arm() { # $1 = arm tag; 32-token greedy text hash (the seam gate)
    local arm="${1:-arm}" log="$OUT/h579_text_$1.$REV.log" rc h
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h579 32-token greedy text arm $arm rev $REV ==="
    echo "  log: $log"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-cli -m "$M27" -c 512 -p France -n 32 -ngl 99 -nkvo -st --temp 0 > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    h="$(sed -n '/^> France$/,/^\[ Prompt:/p' "$log" | grep -v '^\[ Prompt:' | tr -d '[:space:]' | sha256sum | cut -d' ' -f1)"
    echo "  text sha256 $arm: $h"
    if [ -z "$h" ] || [ "$h" = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ]; then
        echo "  RESULT: text EMPTY" >&2; return 5
    fi
    echo "  RESULT arm=$arm text_sha256=$h"
}

lut_gate
case "${1:-}" in
    lut)   lut_arm ;;
    split) split_arm ;;
    tg)    tg_arm "$2" ;;
    text)  text_arm "$2" ;;
    *) echo "usage: $0 lut | split | tg <tag> | text <tag>" >&2; exit 2 ;;
esac
