#!/bin/bash
# h862 A/B -- the build-skip cache on its new key (operand addresses + memcmp).
#
# Part 1 is the correctness gate, and it is the arm that matters: the MUL_MAT
# battery runs prefill shapes too, which is exactly where an address key aliases
# (one buffer at ne1 = 2/4/7/42). With the cache ON, a wrong CB shows up as a
# result mismatch, not a crash.
# Part 2 is the decode A/B in h541's form -- on/off/off/on inside ONE container,
# the repeated arms being the in-container control. Expect ~0: h541 says the
# emission is overlapped. What the run decides is (a) no wrong CBs, (b) the hit
# rate holds near 99 %, (c) no regression on the token.
#
# Usage: ./h862_ab.sh            (from /mnt/build_gaudi in the device container)
set -u
[ -d /mnt/build_gaudi ] || { echo "h862: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h862_ab.$REV.log"
: > "$LOG"
M27=models/Qwen3.8-27B-q4.gguf
MQ0=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED'

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin; do
    [ -f "$f" ] || { echo "  !! LUT arena incomplete ($f) -- refusing (h525)" >&2; exit 1; }
done
echo "  LUT: present, rev $REV"

attest() {
    grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
        echo "  !! NO DEVICE ATTESTATION -- not a Gaudi2 run ($1)" >&2; return 1; }
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK LAUNCHER -- nothing was computed ($1)" >&2; return 1
    fi
    return 0
}
fault_gate() {
    if grep -Eq "$FAULT_RE" "$1"; then
        echo "  !! FAULT in $1:" >&2; grep -Em3 "$FAULT_RE" "$1" | sed 's/^/    /' >&2; return 1
    fi
    return 0
}
cache_report() { # $1 = log
    local first coll last
    first="$(grep -c '\[gaudi-build-cache\] first hit' "$1")"
    coll="$(grep -c 'COLLISION' "$1")"
    last="$(grep '\[gaudi-build-cache\]' "$1" | grep 'lookups' | tail -1)"
    echo "  cache: first_hit=$first collisions=$coll" | tee -a "$LOG"
    [ -n "$last" ] && echo "  cache: $last" | tee -a "$LOG"
}

# run arm: $1 tag, $2 on|off, rest command
run_arm() {
    local tag="$1" mode="$2"; shift 2
    local log="$OUT/h862_${tag}.$REV.log"
    echo "-- $tag (cache=$mode)  log=$log" | tee -a "$LOG"
    if [ "$mode" = on ]; then
        GGML_GAUDI_BUILD_CACHE=1 "$@" > "$log" 2>&1
    else
        GGML_GAUDI_BUILD_CACHE= "$@" > "$log" 2>&1
    fi
    local rc=$?
    echo "   rc=$rc" | tee -a "$LOG"
    attest "$log" || return 1
    fault_gate "$log" || return 1
    if [ "$mode" = on ]; then
        grep -q '\[gaudi-build-cache\] first hit' "$log" || {
            echo "  !! cache ON but never hit -- this arm is the control" >&2; return 1; }
        cache_report "$log"
    fi
    return 0
}

bench_row() { # $1 = log
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" | grep -E '^\| [A-Za-z]' | tail -1 \
        | awk -F'|' '{gsub(/^ +| +$/, "", $2); printf "   %-28s %s\n", $2, $(NF-1)}' | tee -a "$LOG"
}

# ---- 1. correctness with the cache ON ------------------------------------
echo "== 1. MUL_MAT battery, cache ON ==" | tee -a "$LOG"
run_arm tbops_on on ./test-backend-ops -b GAUDI0 -o MUL_MAT || exit 1
grep -E 'tests passed|tests failed|FAIL' "$OUT/h862_tbops_on.$REV.log" | tail -3 | sed 's/^/   /' | tee -a "$LOG"

# ---- 2a. 27B decode: on, off, off, on ------------------------------------
bench_27() { # $1 tag, $2 mode
    run_arm "$1" "$2" ./llama-bench -m "$M27" -p 0 -n 64 -r 3 -ngl 99 -nkvo 1 -lm dio || exit 1
    bench_row "$OUT/h862_$1.$REV.log"
}
echo "== 2a. 27B tg64 decode, 12 parts ==" | tee -a "$LOG"
bench_27 27b_a1 on
bench_27 27b_b1 off
bench_27 27b_b2 off
bench_27 27b_a2 on

# ---- 2b. the 1B control --------------------------------------------------
bench_1b() { # $1 tag, $2 mode
    run_arm "$1" "$2" ./llama-bench -m "$MQ0" -p 0 -n 64 -r 3 -ngl 99 -lm dio || exit 1
    bench_row "$OUT/h862_$1.$REV.log"
}
echo "== 2b. 1B tg64 decode ==" | tee -a "$LOG"
bench_1b 1b_on  on
bench_1b 1b_off off

echo "[h862_ab] done"
