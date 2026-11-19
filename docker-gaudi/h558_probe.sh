#!/bin/bash
# h558 -- the un-itemised preamble: the segment timer and the two-knob ablation.
#
# TWO builds, one arm each:
#   build_gaudi_h558_timer  : a3ddffae0 + the h558 segment timer (gaudi-ops.cpp
#                             segments + the launcher l_pre/l_build/l_copy/l_tail
#                             split).  GGML_GAUDI_PREAMBLE=csv -> stderr CSV at
#                             exit; GGML_GAUDI_PROFILE=<csv> for the op span;
#                             GGML_GAUDI_LAUNCH_TIMING=1 for the build/stage/
#                             compute buckets.  The timer build's LEVEL is never
#                             a cell -- only its shares.
#   build_gaudi_h558_ablate : the same tree + two default-ON knobs,
#                             GGML_GAUDI_PREAMBLE_MAPCHK and
#                             GGML_GAUDI_PREAMBLE_OPSIG; literal "0" ablates
#                             (the knobs test == "0", not env_on's presence
#                             rule).  One 27B load per arm, -r 3.
#
# Carrier: 27B Q4_0 tg16, `-p 0 -n 16 -ngl 99 -nkvo 1`, shipped BATCH (ON).
#
# Usage (inside the device container, cwd /mnt/build_gaudi):
#   ./h558_probe.sh lut | timer | ab | ba | det
#     lut   1B Q4_0 verbose tiny load -- proves the LUT arena (hard gate)
#     timer the one timer cell (item 1)
#     ab    ablation control then ablated (order 1)
#     ba    ablation ablated then control (order 2)
#     det   1B text pair control-vs-ablated (the kill gate, cheap)
# A MOCK attestation, a missing hlthunk attestation or a device fault voids the
# arm; a fault stops the lane (0 faults budgeted).
set -u

[ -d /mnt/build_gaudi ] || { echo "h558: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error|llama-cli: error'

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
    local log="$OUT/h558_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h558 LUT proof (1B Q4_0 verbose tiny load) rev $REV log: $log ==="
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

timer_arm() {
    local log="$OUT/h558_timer.$REV.log" csv="$OUT/h558_timer.$REV.prof.csv" rc
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    rm -f "$csv"
    echo "=== h558 timer cell (27B, -p 0 -n 16 -ngl 99 -nkvo 1 -r 1) rev $REV ==="
    echo "  log: $log"
    echo "  prof csv: $csv"
    echo "  lib sha256: $(sha256sum ./libggml-gaudi.so | cut -d' ' -f1)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_PREAMBLE=csv GGML_GAUDI_LAUNCH_TIMING=1 \
        ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    echo "  prof rows: $(wc -l < "$csv" 2>/dev/null || echo 0)"
    echo "  timer rows: $(grep -c '^seg,' "$log" 2>/dev/null || echo 0)"
    grep -E '^seg,' "$log" | sed 's/^/    /'
    grep -E '^\[gaudi-timing\]' "$log" | sed 's/^/    /' || true
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /' || true
}

ab_arm() { # $1 = A (control) | B (ablated), $2 = order tag
    local tag="$1" ord="$2" log rc ts
    local name="A"; [ "$tag" = B ] && name="B"
    log="$OUT/h558_ab$name.$ord.$REV.log"
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h558 ablation arm $name ($([ "$tag" = B ] && echo 'ablated: MAPCHK=0 OPSIG=0' || echo 'control: both ON')) order $ord rev $REV ==="
    echo "  log: $log"
    echo "  lib sha256: $(sha256sum ./libggml-gaudi.so | cut -d' ' -f1)"
    echo "  carrier: BATCH=${GGML_GAUDI_BATCH:-<default>} (shipped batch ON)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    if [ "$tag" = B ]; then
        GGML_GAUDI_PREAMBLE_MAPCHK=0 GGML_GAUDI_PREAMBLE_OPSIG=0 \
            ./llama-bench -m "$M27" -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 -lm dio > "$log" 2>&1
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

cell_ts() { # $1 = log, $2 = test; the row ends "| <test> | <mean> ± <sd> |"
    awk -F'|' -v t="$2" '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == t { v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", v); split(v, a, " "); print a[1]; exit }
    ' "$1"
}

det_arm() {
    local la="$OUT/h558_det_ctl.$REV.log" lb="$OUT/h558_det_abl.$REV.log" ra rb
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h558 1B text pair (greedy) rev $REV ==="
    ./llama-cli -m "$MQ0" -c 256 -p France -n 16 -ngl 99 -nkvo -st --temp 0 > "$la" 2>&1
    ra=$?
    GGML_GAUDI_PREAMBLE_MAPCHK=0 GGML_GAUDI_PREAMBLE_OPSIG=0 \
        ./llama-cli -m "$MQ0" -c 256 -p France -n 16 -ngl 99 -nkvo -st --temp 0 > "$lb" 2>&1
    rb=$?
    echo "  exits: control $ra / ablated $rb   logs: $la | $lb"
    attest "$la" || return 1
    fault_gate "$la" "$ra" || return $?
    fault_gate "$lb" "$rb" || return $?
    local ha hb
    # The generated text only: the log also carries the per-run
    # "[ Prompt: … t/s ]" line, which differs between any two runs.
    ha="$(sed -n '/^> France$/,/^\[ Prompt:/p' "$la" | grep -v '^\[ Prompt:' | tr -d '[:space:]' | sha256sum | cut -d' ' -f1)"
    hb="$(sed -n '/^> France$/,/^\[ Prompt:/p' "$lb" | grep -v '^\[ Prompt:' | tr -d '[:space:]' | sha256sum | cut -d' ' -f1)"
    echo "  text sha256 control $ha"
    echo "  text sha256 ablated $hb"
    if [ -z "$ha" ] || [ "$ha" != "$hb" ] || [ "$ha" = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ]; then
        echo "  RESULT: text DIFFERS (or empty)" >&2
        return 5
    fi
    echo "  RESULT: text IDENTICAL"
    # Knob liveness: with the timer armed, the ablated arm's sig/mapchk must
    # collapse to ~0. Without this the A/B could be two control runs.
    local lc="$OUT/h558_det_preamble_ctl.$REV.log" ld="$OUT/h558_det_preamble_abl.$REV.log"
    GGML_GAUDI_PREAMBLE=csv ./llama-bench -m "$MQ0" -p 0 -n 8 -ngl 99 -nkvo 1 -r 1 -lm dio > "$lc" 2>&1
    GGML_GAUDI_PREAMBLE_MAPCHK=0 GGML_GAUDI_PREAMBLE_OPSIG=0 GGML_GAUDI_PREAMBLE=csv \
        ./llama-bench -m "$MQ0" -p 0 -n 8 -ngl 99 -nkvo 1 -r 1 -lm dio > "$ld" 2>&1
    echo "  timer ALL (seg,op,n,sig_us,mapchk_us) control: $(grep '^seg,ALL' "$lc" | cut -d, -f1-3,7,8)"
    echo "  timer ALL (seg,op,n,sig_us,mapchk_us) ablated: $(grep '^seg,ALL' "$ld" | cut -d, -f1-3,7,8)"
}

# ------------------------------------------------------------- dispatch ---
lut_gate   # hard gate: no model load without the LUT arena on the mounted tree
case "${1:-}" in
    lut)   lut_arm ;;
    timer) timer_arm ;;
    ab)    ab_arm A ab || exit $?; echo; ab_arm B ab ;;
    ba)    ab_arm B ba || exit $?; echo; ab_arm A ba ;;
    det)   det_arm ;;
    *) echo "usage: $0 lut | timer | ab | ba | det" >&2; exit 2 ;;
esac
