#!/bin/bash
# h557 -- decode d2h non-response: post-ship census + the bounce A/B.
#
# ONE instrumented build (build_gaudi_h557, a3ddffae0 + docker-gaudi/h545_devret.patch,
# -DGGML_GAUDI_PROFILING=on). Two questions on that one binary:
#
#   cell   post-ship per-token d2h census: the h545 decode cell
#          (-p 32 -n 32 -ngl 99 -nkvo 1 -r 1) with GGML_GAUDI_PROFILE=<csv>.
#          Only the base profiler is armed (copy/token/gap rows); the h545
#          DEV_RET device-clock instrument is NOT armed -- the census does not
#          need it, and leaving it off keeps the perturbation at the base level.
#          Compare the in-token-span size families to the pre-ship CSV.
#
#   ba/ab  the bounce A/B: 27B Q4_0 tg16 (the shipped carrier, BATCH default),
#          arm A = default (bounce ON), arm B = GGML_GAUDI_BOUNCE=0 (OFF).
#          kill switch gaudi-hlthunk-session.cpp: bounce_enabled() = "v==nullptr
#          || v[0]==0 || strcmp(v,"0")!=0" -> unset/empty ON, literal "0" OFF.
#          The profiler is NOT armed for the cells (ggml-prof.h: compiled in but
#          inert without GGML_GAUDI_PROFILE); the build's constant is the same
#          in both arms and cancels. Cell: -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio.
#          Order: `ba` = B then A, `ab` = A then B (4 arm-cells = 4 x 27B loads).
#
# A MOCK attestation, a missing hlthunk attestation or a device fault voids the
# arm; a fault stops the lane (0 faults budgeted).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h557_probe.sh lut | cell | item1 | ba | ab     (item1 = lut then cell)
set -u

[ -d /mnt/build_gaudi ] || { echo "h557: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

# ------------------------------------------------------------------ gates --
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

# ---------------------------------------------------------------- arms ----
lut_arm() {
    local log="$OUT/h557_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h557 LUT proof (1B Q4_0 verbose tiny load) rev $REV log: $log ==="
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

# our d2h copies are ~240/token, all <= 48,128 B warm -- the census classifies
# them. Copy families are identical whatever the transport; the ship changes the
# PATH, not the size/count. The csv is the artifact.
cell_arm() {
    local log="$OUT/h557_cell.$REV.log" csv="$OUT/h557_cell.$REV.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h557 post-ship census (27B, -p 32 -n 32 -ngl 99 -nkvo 1 -r 1) rev $REV ==="
    echo "  log: $log"
    echo "  csv: $csv"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_PROFILE="$csv" \
        ./llama-bench -m "$M27" -p 32 -n 32 -ngl 99 -nkvo 1 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    echo "  csv rows: $(wc -l < "$csv" 2>/dev/null || echo 0)"
    for k in copy token gap pass op; do
        printf '    %-8s %s\n' "$k" "$(awk -F, -v k="$k" '$1==k{n++} END{print n+0}' "$csv" 2>/dev/null)"
    done
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /' || true
}

cell_ts() { # $1 = log, $2 = test; the row ends "| <test> | <mean> ± <sd> |"
    awk -F'|' -v t="$2" '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == t { v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", v); split(v, a, " "); print a[1]; exit }
    ' "$1"
}

ab_arm() { # $1 = tag (A default | B bounce=0), $2 = order tag
    local tag="$1" ord="$2" log rc ts
    local name="A"; [ "$tag" = B ] && name="B"
    log="$OUT/h557_ab$name.$ord.$REV.log"
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h557 A/B arm $name (bounce $([ "$tag" = B ] && echo OFF=GGML_GAUDI_BOUNCE=0 || echo ON=default)) order $ord rev $REV ==="
    echo "  log: $log"
    echo "  lib sha256: $(sha256sum ./libggml-gaudi.so | cut -d' ' -f1)"
    echo "  carrier: BATCH=${GGML_GAUDI_BATCH:-<default>} (shipped batch ON)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    if [ "$tag" = B ]; then
        GGML_GAUDI_BOUNCE=0 ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
    else
        ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
    fi
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    ts="$(cell_ts "$log" tg16)"
    [ -n "$ts" ] || { echo "  !! no tg16 row" >&2; tail -8 "$log" | sed 's/^/    /' >&2; return 4; }
    echo "  RESULT ord=$ord arm=$name t/s=$ts ms_per_token=$(awk -v t="$ts" 'BEGIN{printf "%.4f",1000/t}')"
}

# ------------------------------------------------------------- dispatch ---
lut_gate   # hard gate: no model load without the LUT arena on the mounted tree
case "${1:-}" in
    lut)  lut_arm ;;
    cell) cell_arm ;;
    item1) lut_arm || { echo "### LUT proof FAILED -- no 27B load" >&2; exit 1; }
           echo; cell_arm ;;
    ba)   ab_arm B ba || exit $?; echo; ab_arm A ba ;;
    ab)   ab_arm A ab || exit $?; echo; ab_arm B ab ;;
    *) echo "usage: $0 lut | cell | item1 | ba | ab" >&2; exit 2 ;;
esac
