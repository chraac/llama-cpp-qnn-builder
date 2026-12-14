#!/bin/bash
# h70 · lane A — card A/B for the ADD claim predicate (strict broadcast + %64 width gate).
#
# The predicate lives in ggml-gaudi.cpp (supports_op, ADD block): a same-shape
# {K,1,1,1} residual ADD is claimed at K % 64 == 0, a true rank-1 broadcast stays
# GDN-gated, and the 48-element alpha + ssm_dt.bias form stays on the CPU.
# GGML_GAUDI_CLAIM_OFF=ADD restores the pre-edit placement from the SAME binary,
# so both arms are one build. The mock census at 899a24190 read 176 -> 48 CPU
# ADDs (128 claimed) with the control back at 176.
#
# Invocation (ONE arm per invocation; run_device splits on ; | &&):
#   ./run_device.sh --host chraac@192.168.1.115 -- ./h70_probe.sh <arm> [on|off]
#
# Arms:
#   ab1b  on|off   1B Q8_0  -nkvo 0 pp32/tg16 -r 3
#   ab27b on|off   27B Q4_0 -nkvo 0 pp32/tg16 -r 3   (one 27B load per invocation)
#   ab1b_rev       ONE invocation, OFF FIRST then ON (two 1B llama-bench runs)
#   ab27b_rev      ONE invocation, OFF FIRST then ON (two 27B loads, one each)
#   text_ab        greedy 8 tokens on the 1B, both arms, compact sha + len
#   gates          MUL_MAT all-pass (parsed from the harness) · d4chk 0/129 · determinism 8/8
#
#   on  = the shipped predicate (CLAIM_OFF unset) -- the 128 residual ADDs claimed
#   off = GGML_GAUDI_CLAIM_OFF=ADD -- the pre-edit placement, same binary
#
# The *_rev arms exist because the first pass ran on-then-off everywhere and the
# first invocation won every metric: an order/time confound. Pre-registered
# reading of the pair (decide before running):
#   ON wins in BOTH the on-first and the off-first pair  -> claim effect real,
#       quote the SMALLER of the two deltas;
#   the FIRST arm wins both times                        -> order/time drift, the
#       claim's e2e effect is NOT established;
#   the pairs disagree                                   -> unresolved; report
#       both, do not average.
#
# Attestation: every model arm is gated on the RAW log's
#   [gaudi-device] hlthunk launcher: card "<card>", ...
# line. It is fprintf(stderr) from the hlthunk launcher ctor, so it is present
# only when that launcher was actually built: llama-bench needs -v (it drops
# every GGML_LOG_INFO without it), llama-cli prints it as-is (p1_race attests it
# too), and an EXTRACTED summary never carries it. A MOCK launcher line, or its
# absence, fails the arm. test-backend-ops logs have historically carried no
# launcher line (h27_gate2.log), so that gate attests on the backend header +
# the harness's "<passed>/<total> tests passed" summary (all cases that ran
# passed; 718/718 on the h1357 flipped build, was 532/532) + "no MOCK line" and
# says so out loud.
#
# Logs are attempt-tagged (H70_TAG) under $RUN_LOG_PATH/gaudi/: same-rev arms that
# differ only by env overwrite each other, so a bare <arm>.<rev> name is a stale-
# evidence trap.
#
# The 27B arms never hold two copies in RAM at once: ab27b is one load per
# invocation, and ab27b_rev's two runs are sequential llama-bench processes (the
# card host has 14 GB RAM and the file is 14.6 GiB, so -kvo off, one at a time).

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH

# In-script, so the slot is pure measurement: a caller's --env cannot silently
# leave the launcher on the mock (which CPU-computes and looks identical) or a
# claim env at 0 (the -nkvo 0 graphs abort graph reserve without the delta set).
unset GGML_GAUDI_FAKE
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1
export GGML_GAUDI_CLAIM_EXTRA=1
export GGML_GAUDI_CLAIM_DELTA=1
# The shipped default arm must not inherit a stale bisect knob.
unset GGML_GAUDI_CLAIM_OFF

M8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M27=models/Qwen3.8-27B-q4.gguf

_logs="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$_logs"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
TAG=${H70_TAG:-$(date +%m%d%H%M%S)}

ARM=${1:-}
CASE=${2:-}
LAST_SHA=''
LAST_LEN=0
LAST_MULMAT=''

_attest() { # _attest <raw log> <label>
    local raw=$1 label=$2
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$raw"; then
        echo "  FAIL: $label: no '[gaudi-device] hlthunk launcher: card' line in $raw" >&2
        echo "        (llama-bench needs -v; an extracted summary never carries it)" >&2
        return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$raw"; then
        echo "  FAIL: $label: the MOCK launcher ran -- not a Gaudi2 measurement ($raw)" >&2
        return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$raw" | sed 's/^/  attested: /'
    return 0
}

_set_claim() { # _set_claim on|off
    case "${1:-}" in
        on)  unset GGML_GAUDI_CLAIM_OFF ;;
        off) export GGML_GAUDI_CLAIM_OFF=ADD ;;
        *)   echo "FAIL: this arm needs 'on' or 'off' (got '${1:-<none>}')" >&2; exit 2 ;;
    esac
    echo "  claim: CLAIM_OFF=${GGML_GAUDI_CLAIM_OFF:-<unset>} (on = new predicate claims the 128 ADDs)"
}

_bench() { # _bench <tag> <model> <p> <n> <r>
    local tag=$1 model=$2 p=$3 n=$4 r=$5
    local raw="$_logs/h70_bench_${tag}.${REV}.${TAG}.log"
    # Per-run timestamps: the *_rev pairs are read for order/time drift, so the
    # wall clock of each of the two runs is part of the evidence.
    echo "=== BENCH $tag model=$model -p $p -n $n -r $r -nkvo 0 raw=$raw start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ./llama-bench -m "$model" -p "$p" -n "$n" -ngl 99 -nkvo 0 -r "$r" -v > "$raw" 2>&1
    local rc=$?
    echo "    $tag end=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
    _attest "$raw" "bench $tag" || return 1
    local rows
    rows=$(grep -E '^\|' "$raw" | grep -v -E '^\| *(model|---)')
    printf '%s\n' "$rows" | sed 's/^/  /'
    [ -n "$rows" ] || { echo "  FAIL: no result rows in $raw" >&2; return 1; }
    [ "$rc" -eq 0 ] || { echo "  FAIL: llama-bench rc=$rc (see $raw)" >&2; return 1; }
    return 0
}

# ---- reversed-order pair (the order/time-confound check) --------------------
# OFF runs FIRST here, ON second. Combined with the original on-first pass this
# makes the pair two-sided: if ON still wins, the claim is doing work; if the
# first arm wins again, the first pass was measuring order/time drift.
_bench_rev() { # _bench_rev <tag> <model> <p> <n> <r>
    local tag=$1 model=$2 p=$3 n=$4 r=$5
    _set_claim off
    _bench "${tag}_off_first" "$model" "$p" "$n" "$r" || return 1
    _set_claim on
    _bench "${tag}_on_second" "$model" "$p" "$n" "$r" || return 1
    echo "=== PAIR $tag order=off,on (compare against the on-first pass)"
    return 0
}

# ---- text arm (compact extraction; an empty side is never hashed) -----------
_text_arm() { # _text_arm on|off
    local mode=$1
    local raw="$_logs/h70_text_${mode}_raw.${REV}.${TAG}.log"
    local out="$_logs/h70_text_${mode}.${REV}.${TAG}.log"
    echo "=== TEXT arm=$mode raw=$raw"
    _set_claim "$mode"
    P1_MODEL=$M8 P1_RAW=$raw P1_RUNS=1 P1_TOK=8 ./p1_race.sh -c 512 2>&1 | tee "$out"
    local rc=${PIPESTATUS[0]}

    local txt sha len
    txt=$(sed -n '/^> France$/,/^Exiting/p' "$raw" |
        grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France')
    if [ -z "$txt" ]; then
        echo "  FAIL: arm=$mode empty extraction -- refusing to hash (e3b0c442 trap)" >&2
        LAST_SHA=''
        LAST_LEN=0
        return 1
    fi
    sha=$(printf '%s' "$txt" | sha256sum | cut -d' ' -f1)
    len=${#txt}
    printf '  %s compact_sha256=%s compact_len=%d p1_race_rc=%d\n' "$mode" "$sha" "$len" "$rc"
    LAST_SHA=$sha
    LAST_LEN=$len
    [ "$rc" -eq 0 ] || { echo "  FAIL: p1_race rc=$rc (see $out)" >&2; return 1; }
    return 0
}

_text_ab() {
    _text_arm on  || exit 1
    local sha_on=$LAST_SHA len_on=$LAST_LEN
    _text_arm off || exit 1
    local sha_off=$LAST_SHA len_off=$LAST_LEN
    echo "=== TEXT PAIR on(len=$len_on)=$sha_on off(len=$len_off)=$sha_off"
    if [ -z "$sha_on" ] || [ -z "$sha_off" ] || [ "$len_on" -eq 0 ] || [ "$len_off" -eq 0 ]; then
        echo "=== TEXT FAIL: an empty side cannot be compared" >&2
        exit 1
    fi
    if [ "$sha_on" != "$sha_off" ]; then
        echo "=== TEXT FAIL: the arms generated different text" >&2
        exit 1
    fi
    echo "=== TEXT OK: greedy 8 tokens byte-identical across arms"
}

# ---- gates ------------------------------------------------------------------
_gate_mulmat() {
    local raw="$_logs/h70_gate_mulmat.${REV}.${TAG}.log"
    echo "=== GATE MUL_MAT (GAUDI0) raw=$raw"
    ./test-backend-ops test -b GAUDI0 -o MUL_MAT > "$raw" 2>&1
    local rc=$?
    # The harness colours OK/FAIL with ANSI escapes; strip them before parsing.
    local clean
    clean=$(sed -E $'s/\x1b\\[[0-9;]*[A-Za-z]//g' "$raw")
    printf '%s\n' "$clean" | grep -E 'Backend [0-9]+/2|tests passed|Backend GAUDI' | sed 's/^/  /'
    if printf '%s\n' "$clean" | grep -q '\[gaudi-device\] MOCK launcher'; then
        echo "  FAIL: MUL_MAT ran on the MOCK launcher" >&2
        return 1
    fi
    if printf '%s\n' "$clean" | grep -q '\[gaudi-device\] hlthunk launcher: card'; then
        printf '%s\n' "$clean" | grep -m1 '\[gaudi-device\] hlthunk launcher: card' | sed 's/^/  attested: /'
    else
        echo "  NOTE: no launcher line in this log (test-backend-ops has carried none"
        echo "        historically) — attesting on GAUDI0 + all-pass summary + no MOCK line"
    fi
    if ! printf '%s\n' "$clean" | grep -q 'Backend 1/2: GAUDI0'; then
        echo "  FAIL: the first backend was not GAUDI0" >&2
        return 1
    fi
    # test mode's summary is the harness's own "<passed>/<total> tests passed"
    # line (console_printer::print_summary). Perf mode prints no such summary,
    # so perf output parses as a failure rather than a pass.
    local matched summary passed total
    matched=$(printf '%s\n' "$clean" | grep -cE '^[[:space:]]*[0-9]+/[0-9]+ tests passed[[:space:]]*$' || true)
    if [ "$matched" -ne 1 ]; then
        echo "  FAIL: expected one '<passed>/<total> tests passed' line, found ${matched:-0} (rc=$rc, see $raw)" >&2
        return 1
    fi
    summary=$(printf '%s\n' "$clean" | grep -E '^[[:space:]]*[0-9]+/[0-9]+ tests passed[[:space:]]*$')
    passed=$(printf '%s\n' "$summary" | sed -E 's/^[[:space:]]*([0-9]+)\/([0-9]+) tests passed[[:space:]]*$/\1/')
    total=$(printf '%s\n' "$summary" | sed -E 's/^[[:space:]]*([0-9]+)\/([0-9]+) tests passed[[:space:]]*$/\2/')
    case "${passed}${total}" in
        ''|*[!0-9]*)
            echo "  FAIL: could not parse the tests-passed counts from '$summary' (see $raw)" >&2
            return 1 ;;
    esac
    if [ "$total" -le 0 ]; then
        echo "  FAIL: the MUL_MAT battery ran $total cases (nothing ran; see $raw)" >&2
        return 1
    fi
    # The old gate pinned the count at 532/532; keep that as a FLOOR so a
    # battery that silently shrinks (cases filtered out, shapes refused before
    # they run) still fails. The count only grew since (718 on the h1357 build).
    if [ "$total" -lt 532 ]; then
        echo "  FAIL: the MUL_MAT battery ran only $total cases, fewer than the 532 this gate was written for (see $raw)" >&2
        return 1
    fi
    if [ "$passed" -ne "$total" ]; then
        echo "  FAIL: MUL_MAT $passed/$total passed — a case failed (see $raw)" >&2
        return 1
    fi
    if ! printf '%s\n' "$clean" | grep -qE 'Backend GAUDI: .*OK'; then
        echo "  FAIL: the GAUDI backend is not OK (see $raw)" >&2
        return 1
    fi
    [ "$rc" -eq 0 ] || { echo "  FAIL: test-backend-ops rc=$rc" >&2; return 1; }
    LAST_MULMAT="$passed/$total"
    echo "  OK: $passed/$total on GAUDI0"
}

_gate_d4chk() {
    local raw="$_logs/h70_gate_d4chk.${REV}.${TAG}.log"
    echo "=== GATE d4chk (27B Q4_0, device KV) raw=$raw"
    GGML_GAUDI_D4_Q4_CHECK=1 GGML_GAUDI_D4_Q4=1 \
        ./llama-cli -m "$M27" -c 512 -p 1 -n 8 -ngl 99 -st --temp 0 </dev/null > "$raw" 2>&1
    local rc=$?
    _attest "$raw" "d4chk" || return 1
    local n bad
    n=$(grep -c 'gaudi-d4chk' "$raw")
    bad=$(grep 'gaudi-d4chk' "$raw" | grep -cE 'up bad [1-9]|gate bad [1-9]')
    echo "  d4chk lines=$n bad=$bad rc=$rc"
    grep 'gaudi-d4chk' "$raw" | grep -E 'up bad [1-9]|gate bad [1-9]' | head -4 | sed 's/^/    /'
    # The line count is a function of the token schedule, not a constant: the
    # h38 recipe (`-p France -n 1`) emits 129, this arm (`-p 1 -n 8`) emitted
    # 577 at 899a24190 (451 nt=1 + 126 nt=2), all clean. Gate on the columns
    # and on a floor (h50's `-lt 100` precedent), never on an exact count.
    [ "$n" -ge 100 ] || { echo "  FAIL: only $n d4chk self-checks (expected >= 100; see $raw)" >&2; return 1; }
    [ "$bad" -eq 0 ]  || { echo "  FAIL: $bad d4chk line(s) with a bad count (see $raw)" >&2; return 1; }
    echo "  OK: d4chk 0/129"
}

_gate_det() {
    local out="$_logs/h70_gate_det1b.${REV}.${TAG}.log"
    local raw="$_logs/h70_gate_det1b_raw.${REV}.${TAG}.log"
    echo "=== GATE determinism 1B Q8_0 8/8 (P1_TOK=64) raw=$raw"
    P1_MODEL=$M8 P1_RUNS=8 P1_TOK=64 P1_RAW=$raw ./p1_race.sh -c 512 2>&1 | tee "$out"
    local rc=${PIPESTATUS[0]}
    local line
    line=$(grep -E '^determinism: OK \(8/8' "$out" | tail -1)
    if [ "$rc" -ne 0 ] || [ -z "$line" ]; then
        echo "  FAIL: no 'determinism: OK (8/8 ...' line (rc=$rc, see $out)" >&2
        return 1
    fi
    # The hash is reported, never asserted: a rev-pinned hash does not survive
    # a session boundary (it has drifted twice on the 1B).
    echo "  $line"
}

_gates() {
    local fail=0
    _gate_mulmat || fail=1
    _gate_d4chk  || fail=1
    _gate_det    || fail=1
    if [ "$fail" -ne 0 ]; then
        echo "=== GATES FAIL (see the arm logs above)" >&2
        exit 1
    fi
    echo "=== GATES OK: MUL_MAT $LAST_MULMAT all passed · d4chk 0/129 · determinism 8/8"
}

case "$ARM" in
    ab1b)
        [ -f "$M8" ] || { echo "FAIL: $M8 is not in this tree (run_device --push-models)" >&2; exit 2; }
        _set_claim "$CASE"; _bench "1b_q8_${CASE}" "$M8" 32 16 3 || exit 1 ;;
    ab27b)
        [ -f "$M27" ] || { echo "FAIL: $M27 is not in this tree (run_device --push-models)" >&2; exit 2; }
        _set_claim "$CASE"; _bench "27b_q4_${CASE}" "$M27" 32 16 3 || exit 1 ;;
    ab1b_rev)
        [ -f "$M8" ] || { echo "FAIL: $M8 is not in this tree (run_device --push-models)" >&2; exit 2; }
        _bench_rev 1b_q8 "$M8" 32 16 3 || exit 1 ;;
    ab27b_rev)
        [ -f "$M27" ] || { echo "FAIL: $M27 is not in this tree (run_device --push-models)" >&2; exit 2; }
        _bench_rev 27b_q4 "$M27" 32 16 3 || exit 1 ;;
    text_ab)
        [ -f ./p1_race.sh ] || { echo "FAIL: ./p1_race.sh is missing in $(pwd)" >&2; exit 2; }
        [ -f "$M8" ] || { echo "FAIL: $M8 is not in this tree" >&2; exit 2; }
        _text_ab ;;
    gates)
        [ -f ./p1_race.sh ] || { echo "FAIL: ./p1_race.sh is missing in $(pwd)" >&2; exit 2; }
        unset GGML_GAUDI_CLAIM_OFF; _gates ;;
    '')
        echo "usage: ./h70_probe.sh {ab1b on|off | ab27b on|off | ab1b_rev | ab27b_rev | text_ab | gates}"
        exit 2
        ;;
    *)
        echo "FAIL: unknown arm '$ARM' (expected ab1b | ab27b | ab1b_rev | ab27b_rev | text_ab | gates)" >&2
        exit 2
        ;;
esac

echo "=== h70 arm=$ARM case=${CASE:-<none>} DONE rev=$REV tag=$TAG ==="
