#!/bin/bash
# h555 -- re-base the four anchors at the shipped tip a3ddffae0 (h552's
# copy_stage_max 4 -> 32 MiB) on a CLEAN (PROFILING-off) build.
#
# WHAT THIS SETTLES
#   h552 shipped one line (ggml/src/ggml-gaudi/gaudi-hlthunk-session.cpp:481,
#   copy_stage_max 4 -> 32 MiB) and every PREFILL absolute moved. The four
#   anchors were measured pre-ship at 0a1a2e02f: 27B tg16 111.235 ms, pp512
#   4,910.33 ms, 1B Q4_0 109.90-110.05, Q4_K_M 104.08-104.79, determinism
#   8/8 2288a932a8d7e10d. Nothing was measured at the ship except h552's own
#   A/B arms -- and those ran on a PROFILING build (pp512 4947.8 -> 4745.6).
#   Does decode stay flat, does a CLEAN pp512 land inside 3.3 % of 4,745.6 ms
#   in the -4.1 % direction, do the 1B rows stay in their 1.63 % spread, and
#   does the hash reproduce 8/8?
#
# IDENTITY (verify before running)
#   binary  build_rev.txt = a3ddffae0; fresh --output build_gaudi_h555
#   card    chraac@192.168.1.115, HL-225, real device (hlthunk launcher)
#   models  27B Qwen3.8-27B-q4.gguf; 1B Q4_K_M / Q4_0 / bf16-Q8_0
#
# BANDS  27B 3.3 %; 1B 1.63 % (the measured order spread). A within-band row
#   "reproduces"; it is not a delta. The clean-vs-profiling difference is NOT
#   the ship.
#
# LUT GATE (h525): a fresh --output tree has no kernels/tpc_func_lut*.bin and
# faults the card (CS 176 tpc_hbw_rresp_err). The `lut` arm is a tiny 1B
# verbose load that must print the runtime arena line before any anchor runs.
#
# ARMS (one container each on the card)
#   lut      1B Q4_0 -p 0 -n 2 -r 1 -v  -> the `TPC function LUT arena` line
#   a27b     tg16 (-p 0 -n 16 -nkvo 1 -r 3) then pp512 (-p 512 -n 0 -r 2)
#            two 27B loads, one container (Item-1 forward order)
#   a27b_rev pp512 then tg16 (Item-1 reversed order, second container)
#   b1b      lut + fwd (Q4_K_M, Q4_0) + rev (Q4_0, Q4_K_M) + det (Q8_0 8/8)
#            1B -nkvo 0, GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1
#
# A MOCK line or a missing hlthunk attestation voids a run. A device fault is
# recorded verbatim and the arm STOPS (0 faults tolerated).
# Usage: ./h555_probe.sh lut | a27b | a27b_rev | b1b | tg16 | pp512 | fwd | rev | det
set -u

[ -d /mnt/build_gaudi ] || { echo "h555: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MKM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error'

# ------------------------------------------------------------------ gates --
lut_gate() {
    local a=/mnt/build_gaudi/kernels/tpc_func_lut.bin b=/mnt/build_gaudi/kernels/tpc_func_lut32.bin
    echo "  LUT: $(ls /mnt/build_gaudi/kernels/tpc_func_lut*.bin 2>/dev/null | tr '\n' ' ')"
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

# mean t/s of the llama-bench row whose test column equals $2 (e.g. tg16)
ts_of() { # $1 = log, $2 = test; the row ends "| <test> | <mean> ± <sd> |"
    awk -F'|' -v t="$2" '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == t { v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", v); split(v, a, " "); print a[1]; exit }
    ' "$1"
}

# ---------------------------------------------------------------- arms ----
lut_arm() {
    local log="$OUT/h555_lut.$REV.log" rc
    [ -f "$MQ0" ] || { echo "  !! model missing: $MQ0" >&2; return 1; }
    echo "=== h555 lut proof (1B Q4_0, verbose tiny load) rev $REV log: $log ==="
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench -v -m "$MQ0" -p 0 -n 2 -ngl 99 -nkvo 0 -r 1 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if grep -q 'TPC function LUT arena' "$log"; then
        grep -m1 'TPC function LUT arena' "$log" | sed 's/^/  LUT RUN: /'
    elif grep -q 'no TPC function LUTs' "$log"; then
        echo "  !! runtime reports NO LUTs -- refusing to run anchors (h525)" >&2
        return 1
    else
        echo "  !! no LUT arena line in the verbose run -- cannot prove the LUT" >&2
        return 1
    fi
}

one_27b() { # $1 = tag (tg16|pp512), $2.. = benchmark args
    local tag="$1"; shift
    local log="$OUT/h555_${tag}.${H555_ORDER:-fwd}.$REV.log" rc ts ms
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h555 $tag (27B, rev $REV) log: $log ==="
    echo "  cell: $* -lm dio"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench -m "$M27" "$@" -r "${H555_R:-3}" -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    ts="$(ts_of "$log" "$tag")"
    [ -n "$ts" ] || { echo "  !! no $tag row (empty run?)" >&2; tail -10 "$log" | sed 's/^/    /' >&2; return 4; }
    if [ "$tag" = tg16 ]; then ms="$(awk -v t="$ts" 'BEGIN{printf "%.3f", 1000.0/t}')"
    else ms="$(awk -v t="$ts" -v n="${H555_N:-512}" 'BEGIN{printf "%.2f", n*1000.0/t}')"; fi
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    echo "  MEASURED $tag: $ts t/s = $ms ms"
}

a27b_arm() {
    export H555_ORDER=fwd
    echo "### h555 27B anchors FWD (tg16 then pp512; two 27B loads) rev $REV start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    H555_R=3 H555_N=16 one_27b tg16 -p 0 -n 16 -ngl 99 -nkvo 1 \
        || { echo "### tg16 FAILED -- stopping before a second 27B load" >&2; return 1; }
    echo
    H555_R=2 H555_N=512 one_27b pp512 -p 512 -n 0 -ngl 99 -nkvo 1 \
        || { echo "### pp512 FAILED" >&2; return 1; }
    echo "### h555 27B anchors FWD end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

a27b_rev_arm() {
    export H555_ORDER=rev
    echo "### h555 27B anchors REV (pp512 then tg16; two 27B loads) rev $REV start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    H555_R=2 H555_N=512 one_27b pp512 -p 512 -n 0 -ngl 99 -nkvo 1 \
        || { echo "### pp512(rev) FAILED -- stopping before a second 27B load" >&2; return 1; }
    echo
    H555_R=3 H555_N=16 one_27b tg16 -p 0 -n 16 -ngl 99 -nkvo 1 \
        || { echo "### tg16(rev) FAILED" >&2; return 1; }
    echo "### h555 27B anchors REV end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

one_1b_order() { # $1 = tag (fwd|rev); remaining = model paths in order
    local tag="$1"; shift
    local log="$OUT/h555_${tag}.$REV.log" rc m
    local -a margs=()
    for m in "$@"; do margs+=(-m "$m"); done
    echo "=== h555 1B order $tag (rev $REV) log: $log ==="
    echo "  models (order): $*"
    for m in "$@"; do [ -f "$m" ] || { echo "  !! model missing: $m" >&2; return 1; }; done
    echo "  cell: -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio (CLAIM_EXTRA=1 CLAIM_DELTA=1; no CLAIM_OFF)"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
        ./llama-bench "${margs[@]}" -p 0 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if ! grep -Eq '^\| .*\| +tg16 +\|' "$log"; then
        echo "  !! no tg16 row (empty run?)" >&2; tail -10 "$log" | sed 's/^/    /' >&2; return 4
    fi
    grep -E '^\| .*\| +tg16 +\|' "$log" | sed 's/^/    /'
    echo "  MEASURED rows (in -m order):"
    awk -F'|' '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == "tg16" { m = $2; v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", m); gsub(/^[ \t]+|[ \t]+$/, "", v);
                       split(v, a, " "); printf "    %-24s %s t/s\n", m, a[1] }
    ' "$log"
}

fwd_arm() { one_1b_order fwd "$MKM" "$MQ0"; }
rev_arm() { one_1b_order rev "$MQ0" "$MKM"; }

det_arm() { # 1B Q8_0, -nkvo 1, claims off: the h543 hash cell
    local log="$OUT/h555_det.$REV.log" rc
    [ -f "$M1B" ] || { echo "  !! 1B model missing: $M1B" >&2; return 1; }
    echo "=== h555 determinism (1B Q8_0, -nkvo 1, claims off, 8 runs) rev $REV ==="
    echo "  log: $log  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 P1_NKVO=1 \
        bash ./p1_race.sh -c 512 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    echo "  end $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    grep -E 'determinism:|^run [0-9]+:' "$log" | sed 's/^/  /' || true
    return $rc
}

b1b_arm() {
    echo "### h555 1B anchors + det (one container) rev $REV start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    # prove the runtime LUT arena line BEFORE any anchor measurement (h525)
    lut_arm || { echo "### LUT proof FAILED -- no anchor runs" >&2; return 1; }
    echo
    fwd_arm || { echo "### fwd FAILED" >&2; return 1; }
    echo
    rev_arm || { echo "### rev FAILED" >&2; return 1; }
    echo
    det_arm || { echo "### det FAILED" >&2; return 1; }
    echo "### h555 1B end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

# ------------------------------------------------------------- dispatch ---
lut_gate   # hard gate: no model load without the LUT arena on the mounted tree
case "${1:-}" in
    lut)      lut_arm ;;
    a27b)     a27b_arm ;;
    a27b_rev) a27b_rev_arm ;;
    b1b)      b1b_arm ;;
    tg16)     H555_R=3 H555_N=16 one_27b tg16 -p 0 -n 16 -ngl 99 -nkvo 1 ;;
    pp512)    H555_R=2 H555_N=512 one_27b pp512 -p 512 -n 0 -ngl 99 -nkvo 1 ;;
    fwd)      fwd_arm ;;
    rev)      rev_arm ;;
    det)      det_arm ;;
    *) echo "usage: $0 lut|a27b|a27b_rev|b1b|tg16|pp512|fwd|rev|det" >&2; exit 2 ;;
esac
