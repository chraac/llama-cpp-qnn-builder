#!/bin/bash
# h636 -- the reference re-baseline: the clean anchors at the tip, on a CLEAN
# (PROFILING-off) build, and the seam confirmed OFF.
#
# WHAT THIS SETTLES (plan: h636-reference-rebaseline-handover.md)
#   Every round share for two rounds has been divided by anchors measured at
#   a3ddffae0 (h555). The tip has moved through 6f0ba199a (h612 teardown),
#   111f2c34d (h624 kernel cache) and the h616/h627/h628 MME lanes, none of
#   which is claimed to touch a shipped model path. Do the anchors reproduce?
#     27B tg16 109.89-112.11 ms and pp512 4,777.01-4,788.18 ms (h555)
#     1B Q8_0 108.53 +/- 0.25 / 108.83 +/- 0.47 (h159 default, gate on)
#     1B Q4_K_M ~105.06-105.08 (h533)
#   A row outside +/-1 % of its band is a NEW DENOMINATOR -- the deliverable,
#   not a failure. The delta island is closed (h598) and is NOT re-run.
#
# IDENTITY
#   binary build_rev.txt = the dev tip at dispatch; clean tree (no probe commit)
#   card   chraac@192.168.1.115, HL-225, real device (hlthunk attestation)
#   models 27B Qwen3.8-27B-q4.gguf; 1B bf16-Q8_0 / Q4_K_M
#   seam   GGML_GAUDI_MME_* all empty (Item 0 PASS, card-free); nothing set here
#
# ARMS (one container each; 27B is ~2 loads per container -- never re-load)
#   smi       hl-smi before/after (numeric csv); no model
#   a27b      tg16 (r3) then pp512 (r2) -- forward order, 2 27B loads
#   a27b_rev  pp512 (r2) then tg16 (r3) -- reverse order, 2 27B loads
#   b1b       1B Q8_0 + Q4_K_M pp32/tg16, both orders, default knobs (the
#             h159 cell: -nkvo 0, no CLAIM_* overrides), then det 8/8
#   det       1B Q8_0 -nkvo 1, claims off, 8 runs -- the re-baselined hash
# MUL_MAT 532/532 is the ordinary `run_device.sh --ops MUL_MAT` path, not here.
#
# A MOCK line or a missing hlthunk attestation voids a run. A device fault is
# printed verbatim and the arm STOPS (0 faults tolerated).
# Usage: ./h636_probe.sh smi | a27b | a27b_rev | b1b | det | tg16 | pp512
set -u

[ -d /mnt/build_gaudi ] || { echo "h636: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1

M27=models/Qwen3.8-27B-q4.gguf
MKM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M1B=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|llama_bench: error|MME.*fault'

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

smi_dump() { # $1 = label
    if command -v hl-smi >/dev/null 2>&1; then
        echo "  hl-smi[$1]: $(hl-smi -Q index,memory.used --format csv,noheader 2>&1 | tr '\n' ' ')"
    else
        echo "  hl-smi[$1]: not in container"
    fi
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
        grep -nE "$FAULT_RE" "$1" | sed 's/^/    /'
        return 3
    fi
    if [ "$2" -ne 0 ]; then
        echo "  RESULT: FAIL (exit $2, not a known fault). Tail:" >&2
        tail -20 "$1" | sed 's/^/    /' >&2
        return "$2"
    fi
    return 0
}

ts_of() { # $1 = log, $2 = test; the row ends "| <test> | <mean> ± <sd> |"
    awk -F'|' -v t="$2" '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && tc == t { v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", v); split(v, a, " "); print a[1]; exit }
    ' "$1"
}

# print "ms" for a t/s row: tg16 = 1000/t (per-token), ppN = N*1000/t (total)
ms_of() { # $1 = t/s, $2 = tag
    awk -v t="$1" -v tag="$2" 'BEGIN{
        n = 1; if (tag ~ /^pp/) n = substr(tag, 3) + 0;
        printf "%.3f", n*1000.0/t }'
}

band_line() { # $1 = tag, $2 = ms, $3 = lo, $4 = hi
    awk -v tag="$1" -v ms="$2" -v lo="$3" -v hi="$4" 'BEGIN{
        mid = (lo+hi)/2.0; d = (ms-mid)/mid*100.0;
        inb = (ms >= lo && ms <= hi) ? "INSIDE" : (ms < lo ? "BELOW" : "ABOVE");
        printf "  BAND %-6s %10.3f ms  vs [%.2f..%.2f]  %+.2f %%  %s\n", tag, ms, lo, hi, d, inb }'
}

# ---------------------------------------------------------------- arms ----
one_27b() { # $1 = tag, $2 = order, rest = bench args
    local tag="$1" order="$2"; shift 2
    local log="$OUT/h636_${tag}.${order}.$REV.log" rc ts ms
    [ -f "$M27" ] || { echo "  !! model missing: $M27" >&2; return 1; }
    echo "=== h636 $tag ($order, 27B, rev $REV) log: $log ==="
    echo "  cell: $* -lm dio"
    smi_dump "pre-$tag-$order"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench -m "$M27" "$@" -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    smi_dump "post-$tag-$order"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    ts="$(ts_of "$log" "$tag")"
    [ -n "$ts" ] || { echo "  !! no $tag row (empty run?)" >&2; tail -10 "$log" | sed 's/^/    /' >&2; return 4; }
    grep -E '^\| (qwen|Qwen)' "$log" | sed 's/^/    /'
    ms="$(ms_of "$ts" "$tag")"
    echo "  MEASURED $tag: $ts t/s = $ms ms"
    case "$tag" in
        tg16)  band_line tg16 "$ms" 109.89 112.11 ;;
        pp512) band_line pp512 "$ms" 4777.01 4788.18 ;;
    esac
}

a27b_arm() {
    echo "### h636 27B anchors FWD (tg16 then pp512; two 27B loads) rev $REV start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    H636_R=3 one_27b tg16 fwd -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 \
        || { echo "### tg16 FAILED -- stopping before a second 27B load" >&2; return 1; }
    echo
    one_27b pp512 fwd -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 \
        || { echo "### pp512 FAILED" >&2; return 1; }
    echo "### h636 27B anchors FWD end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

a27b_rev_arm() {
    echo "### h636 27B anchors REV (pp512 then tg16; two 27B loads) rev $REV start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    one_27b pp512 rev -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 \
        || { echo "### pp512(rev) FAILED -- stopping before a second 27B load" >&2; return 1; }
    echo
    one_27b tg16 rev -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 \
        || { echo "### tg16(rev) FAILED" >&2; return 1; }
    echo "### h636 27B anchors REV end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

one_1b_order() { # $1 = fwd|rev; rest = models in order
    local tag="$1"; shift
    local log="$OUT/h636_b1b_${tag}.$REV.log" rc m
    local -a margs=()
    for m in "$@"; do margs+=(-m "$m"); done
    echo "=== h636 1B order $tag (rev $REV) log: $log ==="
    echo "  models (order): $*"
    for m in "$@"; do [ -f "$m" ] || { echo "  !! model missing: $m" >&2; return 1; }; done
    echo "  cell: -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio (default knobs, the h159 cell)"
    smi_dump "pre-1b-$tag"
    echo "  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    ./llama-bench "${margs[@]}" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio > "$log" 2>&1
    rc=$?
    echo "  end   $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    smi_dump "post-1b-$tag"
    attest "$log" || return 1
    fault_gate "$log" "$rc" || return $?
    if ! grep -Eq '^\| .*\| +tg16 +\|' "$log"; then
        echo "  !! no tg16 row (empty run?)" >&2; tail -10 "$log" | sed 's/^/    /' >&2; return 4
    fi
    echo "  MEASURED rows (in -m order):"
    awk -F'|' '
        NF >= 3 { tc = $(NF-2); gsub(/^[ \t]+|[ \t]+$/, "", tc) }
        NF >= 3 && (tc == "tg16" || tc ~ /^pp32/) { m = $2; v = $(NF-1); gsub(/^[ \t]+|[ \t]+$/, "", m); gsub(/^[ \t]+|[ \t]+$/, "", v);
                       split(v, a, " "); printf "    %-28s %-5s %8s t/s\n", m, tc, a[1] }
    ' "$log"
}

fwd_arm() { one_1b_order fwd "$M1B" "$MKM"; }
rev_arm() { one_1b_order rev "$MKM" "$M1B"; }

det_arm() { # 1B Q8_0, -nkvo 1, claims off: the h543/h555 determinism cell
    local log="$OUT/h636_det.$REV.log" rc
    [ -f "$M1B" ] || { echo "  !! 1B model missing: $M1B" >&2; return 1; }
    echo "=== h636 determinism (1B Q8_0, -nkvo 1, claims off, 8 runs) rev $REV ==="
    echo "  log: $log  start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    smi_dump "pre-det"
    P1_MODEL="$M1B" P1_RUNS=8 P1_TOK=64 P1_NKVO=1 \
        bash ./p1_race.sh -c 512 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    echo "  end $(date -u '+%Y-%m-%d %H:%M:%S') UTC  exit $rc"
    smi_dump "post-det"
    grep -E 'determinism:|^run [0-9]+:' "$log" | sed 's/^/  /' || true
    if grep -q 'e3b0c442' "$log"; then
        echo "  !! sha256(\"\") -- an EMPTY run; the hash is not a measurement" >&2
        return 5
    fi
    return $rc
}

b1b_arm() {
    echo "### h636 1B anchors + det (one container) rev $REV start $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
    lut_gate
    fwd_arm || { echo "### fwd FAILED" >&2; return 1; }
    echo
    rev_arm || { echo "### rev FAILED" >&2; return 1; }
    echo
    det_arm || { echo "### det FAILED" >&2; return 1; }
    echo "### h636 1B end $(date -u '+%Y-%m-%d %H:%M:%S') UTC"
}

smi_arm() {
    echo "=== h636 hl-smi (rev $REV) start $(date -u '+%Y-%m-%d %H:%M:%S') UTC ==="
    if command -v hl-smi >/dev/null 2>&1; then
        hl-smi -Q index,memory.used,memory.total --format csv 2>&1 | sed 's/^/  /'
    else
        echo "  hl-smi not in container (host gate applied)" >&2
    fi
    echo "=== h636 hl-smi end $(date -u '+%Y-%m-%d %H:%M:%S') UTC ==="
}

# ------------------------------------------------------------- dispatch ---
case "${1:-}" in
    smi)      smi_arm ;;
    a27b)     a27b_arm ;;
    a27b_rev) a27b_rev_arm ;;
    b1b)      b1b_arm ;;
    det)      lut_gate; det_arm ;;
    tg16)     lut_gate; one_27b tg16 solo -p 0 -n 16 -ngl 99 -nkvo 1 -r 3 ;;
    pp512)    lut_gate; one_27b pp512 solo -p 512 -n 0 -ngl 99 -nkvo 1 -r 2 ;;
    *) echo "usage: $0 smi|a27b|a27b_rev|b1b|det|tg16|pp512" >&2; exit 2 ;;
esac
