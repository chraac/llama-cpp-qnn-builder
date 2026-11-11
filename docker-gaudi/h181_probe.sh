#!/bin/bash
# h181 -- the FA prefill claim: does the SHIPPED 2-chain body beat the CPU tower?
#
# The shipped FA body is flash_attn_ext_f32_chains2 (36 VRF, 0 VLM, 4 B SLM;
# main loop VPU 146/232 = 63 %, slot lower bound 1.59x). The recorded prefill
# negative (5.7-23 % slower, 2026-10-31, 1B/3B cars) predates it. This lane
# re-measures the claim at prefill on the 27B. No build.
#
# Pre-registered (h181 plan, corrected to the SHIPPED regime):
#   trace off           fattn reject at ggml-gaudi.cpp:1299, 0 FA launches
#   trace on            FA launches > 0 (the proof; the exit code is not)
#   pp512 (SHIP GATE)   -nkvo 0: on > off by >= +0.5 %  -> ship candidate
#   pp32  (SHIP GATE)   -nkvo 0: on not worse than off
#   diag-nkvo1          DIAGNOSTIC ONLY, never a ship gate
#
# ARMS (each = ONE run_device.sh container invocation):
#   trace-off  27B llama-cli, -nkvo 0, CLAIM_TRACE=1 Q8_TRACE=1, ATTN_D256=1,
#              ATTN_PREFILL EMPTY, -n 0 (prefill-only, no decode)      [1 load]
#   trace-on   same but ATTN_PREFILL=1                                 [1 load]
#   pp32       llama-bench -p 32  -n 0 -nkvo 0: off then on            [2 loads]
#   pp512      llama-bench -p 512 -n 0 -nkvo 0: on then off (reversed) [2 loads]
#   diag-nkvo1 llama-bench -p 512 -nkvo 1 FA-on (PREFILL=1 D256=1),
#              run TWICE: DIAGNOSTIC ONLY, never a ship gate           [2 loads]
#
# Load accounting: 4 ship-gate containers / 6 loads (trace-off 1, trace-on 1,
# pp32 2, pp512 2) + the optional diag-nkvo1 container / 2 loads = 5 / 8.
#
# Every arm sets BOTH claim knobs (CLAIM_EXTRA + CLAIM_DELTA); only
# ATTN_PREFILL differs inside a pair, and ATTN_D256=1 is on every arm that
# means to reach FA. llama-bench suppresses INFO, so engagement is proven by
# llama-cli -v + Q8_TRACE; the bench rows are the numbers.
#
# Traps (each one costs a run):
#  - FA is reachable in the SHIPPED regime: the claim gate is ATTN_PREFILL
#    (ggml-gaudi.cpp:1299), NOT -nkvo (host_buft_on() reads only
#    GGML_GAUDI_HOST_BUFT). The h113 note in gaudi-ops.cpp records FA running
#    at -nkvo 0. The old prefill negative was itself at -nkvo 0 (pre-2-chain).
#  - -nkvo 1 is a PROCESS-LAYOUT LOTTERY: it is DIAGNOSTIC ONLY here and is
#    repeated twice; never compare it to an earlier session's percentage.
#  - the 27B's head_dim is 256 (qwen35.attention.key_length = 256), so
#    GGML_GAUDI_ATTN_D256=1 is MANDATORY or the on arm rejects at the hd gate.
#  - both claim knobs are mandatory or the delta tower runs on the CPU.
#  - llama-cli -n 0 prefills the prompt and generates no token (the in-process
#    server's has_budget() is false), isolating PREFILL FA launches from decode
#    ones (decode FA is claimable under -nkvo 1 + D256 and would mask the signal).
#  - run_device.sh splits the `--` command on ';', '|', '&&': the in-container
#    work lives in a generated wrapper ($TREE/h181_arm.sh), one load pair per
#    container. Nothing is written to the container's /tmp.
#  - -nkvo is a BOOLEAN for llama-cli; the 27B needs -c 512.
#  - --env only forwards COMPOSE-LISTED names; the per-arm knobs are set inline
#    in the wrapper, so no allowlist is needed.
#
# Usage:
#   bash docker-gaudi/h181_probe.sh [--host H] [--build-dir TREE]
#        [--no-run] [--no-parse] <arm>...
#   <arm> = trace-off | trace-on | pp32 | pp512 | diag-nkvo1 | all
#   --no-run    parse already-fetched logs only
#   --no-parse  run the arms only
#   --help      this text
#
# Tree: build_gaudi_final/ (adafbd985, the shipped binary; no build).
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
TREE="${TREE:-$ROOT/build_gaudi_final}"
LOGDIR="$ROOT/run_logs/gaudi/device"
HOST="${GAUDI_HOST:-chraac@192.168.1.115}"
MODEL="models/Qwen3.8-27B-q4.gguf"
FA_KERNEL="ggml_flash_attn_ext_f32_chains2"

do_run=1
do_parse=1
ARMS=""

while [ $# -gt 0 ]; do
    case "$1" in
        --host)      HOST="$2"; shift 2 ;;
        --build-dir) TREE="$2"; shift 2 ;;
        --no-run)    do_run=0; shift ;;
        --no-parse)  do_parse=0; shift ;;
        -h|--help)   sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 0 ;;
        --)          shift; while [ $# -gt 0 ]; do ARMS="$ARMS $1"; shift; done ;;
        -*)          echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
        *)           ARMS="$ARMS $1"; shift ;;
    esac
done

case " $ARMS " in
    *" all "*) ARMS=" trace-off trace-on pp32 pp512 diag-nkvo1" ;;
esac
# normalise leading/trailing space
ARMS="${ARMS# }"
ARMS="${ARMS% }"
if [ -z "$ARMS" ]; then
    echo "no arm given (try --help); arms: trace-off trace-on pp32 pp512 diag-nkvo1 all" >&2
    exit 2
fi
for _a in $ARMS; do
    case "$_a" in
        trace-off|trace-on|pp32|pp512|diag-nkvo1) ;;
        *) echo "unknown arm: $_a (try --help)" >&2; exit 2 ;;
    esac
done

echo "h181 FA prefill claim lane: run=$do_run parse=$do_parse"
echo "  arms : $ARMS"
echo "  tree : $TREE"
echo "  host : $HOST"
echo "  logs : $LOGDIR"

# ---------------------------------------------------------------------------
# the in-container wrapper (generated into the synced tree, like h178)
# ---------------------------------------------------------------------------
make_wrapper() {
    local w="$TREE/h181_arm.sh"
    if [ ! -d "$TREE" ]; then
        echo "FAIL: build tree $TREE does not exist"
        return 1
    fi
    cat > "$w" <<'EOS'
#!/bin/bash
# h181 in-container arm worker (generated by h181_probe.sh; do not edit).
set -u
arm="${1:-}"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
REV=${REV:-unknown}
OUT=/mnt/run_logs/gaudi
M27=models/Qwen3.8-27B-q4.gguf
CLAIM="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
mkdir -p "$OUT" || exit 1
stamp() { echo "=== h181 ${1} exit ${2} rev ${REV} ==="; }

case "$arm" in
trace-off)
    # SHIPPED regime (llama-cli: omitting -nkvo = -nkvo 0). -n 0 = prompt
    # prefill only: the FA prefill candidate is considered, and no decode FA
    # launch can be mistaken for the prefill signal.
    env $CLAIM GGML_GAUDI_CLAIM_TRACE=1 GGML_GAUDI_Q8_TRACE=1 \
        GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL= \
      ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 0 \
        -ngl 99 -st --temp 0 -v \
      > "$OUT/h181_trace-off.${REV}.raw" 2> "$OUT/h181_trace-off.${REV}.log"
    stamp trace-off $?
    ;;
trace-on)
    env $CLAIM GGML_GAUDI_CLAIM_TRACE=1 GGML_GAUDI_Q8_TRACE=1 \
        GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL=1 \
      ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 0 \
        -ngl 99 -st --temp 0 -v \
      > "$OUT/h181_trace-on.${REV}.raw" 2> "$OUT/h181_trace-on.${REV}.log"
    stamp trace-on $?
    ;;
pp32)
    env $CLAIM GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL= \
      ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -lm dio -r 3 \
      > "$OUT/h181_pp32_off.${REV}.log" 2>&1
    stamp pp32_off $?
    env $CLAIM GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL=1 \
      ./llama-bench -m "$M27" -p 32 -n 0 -ngl 99 -nkvo 0 -lm dio -r 3 \
      > "$OUT/h181_pp32_on.${REV}.log" 2>&1
    stamp pp32_on $?
    ;;
pp512)
    # reversed order inside the pair: ON first, then OFF (the pp32 arm runs
    # OFF first), so an arm-order bias would show up between the two sizes.
    env $CLAIM GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL=1 \
      ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -lm dio -r 3 \
      > "$OUT/h181_pp512_on.${REV}.log" 2>&1
    stamp pp512_on $?
    env $CLAIM GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL= \
      ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 0 -lm dio -r 3 \
      > "$OUT/h181_pp512_off.${REV}.log" 2>&1
    stamp pp512_off $?
    ;;
diag-nkvo1)
    # DIAGNOSTIC ONLY -- never a ship gate. The old layout-lottery regime:
    # FA-on at -nkvo 1, run twice so the lottery spread is visible. Compare
    # to the pp512 on/off rows (shipped regime) after the fact.
    env $CLAIM GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL=1 \
      ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 1 -lm dio -r 3 \
      > "$OUT/h181_diag-nkvo1_r1.${REV}.log" 2>&1
    stamp diag-nkvo1_r1 $?
    env $CLAIM GGML_GAUDI_ATTN_D256=1 GGML_GAUDI_ATTN_PREFILL=1 \
      ./llama-bench -m "$M27" -p 512 -n 0 -ngl 99 -nkvo 1 -lm dio -r 3 \
      > "$OUT/h181_diag-nkvo1_r2.${REV}.log" 2>&1
    stamp diag-nkvo1_r2 $?
    ;;
*)
    echo "usage: $0 trace-off|trace-on|pp32|pp512|diag-nkvo1" >&2
    exit 2
    ;;
esac
exit 0
EOS
    if [ ! -s "$w" ]; then
        echo "FAIL: wrapper $w was not written"
        return 1
    fi
    chmod +x "$w" 2>/dev/null || true
    if grep -q $'\r' "$w"; then
        echo "FAIL: wrapper has CRLF line endings ($w)"
        return 1
    fi
    bash -n "$w" || { echo "FAIL: wrapper is not bash -n clean"; return 1; }
    echo "wrapper: $w"
}

# ---------------------------------------------------------------------------
# run one arm = one run_device.sh container invocation
# ---------------------------------------------------------------------------
run_arm() {
    local arm="$1"
    echo "=== RUN h181 arm $arm ==="
    bash "$ROOT/docker-gaudi/run_device.sh" \
        --host "$HOST" \
        --build-dir "$TREE" \
        -- ./h181_arm.sh "$arm" \
        || { echo "FAIL: run_device.sh exited $? for arm $arm"; return 1; }
    echo "--- arm $arm done; logs fetched into $LOGDIR ---"
    return 0
}

# ---------------------------------------------------------------------------
# parse helpers (run on the fetched logs)
# ---------------------------------------------------------------------------
latest() { # label -> newest fetched h181_<label>.<rev>.log, or empty
    ls -1t "$LOGDIR/h181_$1."*.log 2>/dev/null | head -n 1
}

attest_hard() { # log; llama-cli -v must show the Gaudi launcher
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK launcher -- not a Gaudi2 run" >&2
        return 1
    fi
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  !! no '[gaudi-device] hlthunk launcher: card' line" >&2
        return 1
    fi
    return 0
}

attest_soft() { # log; llama-bench without -v emits no launcher line
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! MOCK launcher -- not a Gaudi2 run: $1" >&2
        return 1
    fi
    if grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  attest: hlthunk launcher: card"
    else
        echo "  NOTE: no launcher line (llama-bench suppresses INFO;"
        echo "        run_device.sh forces GGML_GAUDI_LAUNCH=hlthunk)"
    fi
    return 0
}

ts_of() { # log, test-name -> t/s (column after the header's "test" column)
    # The column layout depends on the run: llama-bench adds an `nkvo` column
    # only when a row has -nkvo 1, so the test column index moves. Find it
    # from the header instead of hardcoding $8.
    awk -F'|' -v t="$2" '
        function trim(s) { gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
        !ti {
            for (i = 2; i < NF; i++) if (trim($i) == "test") { ti = i; break }
            next
        }
        {
            if (trim($ti) == t) {
                split(trim($(ti + 1)), a, " ");
                v = a[1];
            }
        }
        END { if (v == "") exit 1; print v }' "$1"
}

row_of() { # log, test-name -> the raw llama-bench row (for the record)
    grep -E "\\| +$2 +\\|" "$1" | tail -n 1
}

pct_delta() { # a, b -> (b - a) / a * 100
    awk -v a="$1" -v b="$2" 'BEGIN {
        if (a + 0 == 0) exit 1;
        printf "%.2f", (b + 0 - (a + 0)) / (a + 0) * 100.0 }'
}

cmp_ge() { awk -v d="$1" -v bar="$2" 'BEGIN { exit !((d + 0) >= (bar + 0)) }'; }

parse_trace_arm() { # trace-off | trace-on
    local arm="$1" log rej fa
    log="$(latest "$arm")"
    if [ -z "$log" ] || [ ! -f "$log" ]; then
        echo "FAIL: no fetched h181_$arm log under $LOGDIR" >&2
        return 1
    fi
    rej=$(grep -c 'fattn reject at line' "$log" || true)
    fa=$(grep -c "launch trace: $FA_KERNEL entry" "$log" || true)
    echo "--- $arm: $log"
    echo "    fattn reject lines            : $rej"
    if [ "$rej" -gt 0 ]; then
        grep -o 'fattn reject at line [0-9]*' "$log" | sort | uniq -c | sed 's/^/      /'
    fi
    echo "    FA launches ($FA_KERNEL): $fa"
    attest_hard "$log" || return 1
    if [ "$arm" = "trace-on" ]; then
        if [ "$fa" -gt 0 ]; then
            echo "    PASS: trace-on engaged ($fa $FA_KERNEL launches)"
            return 0
        fi
        echo "FAIL: trace-on FA launches = 0 -- the claim did not engage"
        echo "      (a surviving fattn reject line above names the gate)"
        return 1
    fi
    if [ "$rej" -le 0 ]; then
        echo "FAIL: trace-off saw no fattn reject -- the claim was not considered"
        return 1
    fi
    if [ "$fa" -eq 0 ]; then
        echo "    PASS: trace-off refused prefill and launched no FA"
    else
        echo "    WARN: trace-off FA launches = $fa (with -n 0 this should be 0;"
        echo "          check that the prompt was prefill-evaluated and not skipped)"
    fi
    return 0
}

parse_bench_arm() { # pp32 | pp512 | diag-nkvo1
    local arm="$1" test la lb name_a name_b ta tb d
    case "$arm" in
        pp32)  test=pp32;  name_a=pp32_off;  name_b=pp32_on ;;
        pp512) test=pp512; name_a=pp512_off; name_b=pp512_on ;;
        diag-nkvo1) test=pp512; name_a=diag-nkvo1_r1; name_b=diag-nkvo1_r2 ;;
        *) return 1 ;;
    esac
    la="$(latest "$name_a")"
    lb="$(latest "$name_b")"
    if [ -z "$la" ] || [ ! -f "$la" ] || [ -z "$lb" ] || [ ! -f "$lb" ]; then
        echo "FAIL: missing fetched log for arm $arm ($name_a / $name_b)" >&2
        return 1
    fi
    ta=$(ts_of "$la" "$test") || { echo "FAIL: no $test row in $la" >&2; return 1; }
    tb=$(ts_of "$lb" "$test") || { echo "FAIL: no $test row in $lb" >&2; return 1; }
    attest_soft "$la" || return 1
    attest_soft "$lb" || return 1
    d=$(pct_delta "$ta" "$tb") || { echo "FAIL: could not form the delta" >&2; return 1; }

    if [ "$arm" = "diag-nkvo1" ]; then
        echo "--- diag-nkvo1 ($test), t/s: DIAGNOSTIC, NOT A SHIP GATE"
    else
        echo "--- $arm within-regime ($test), t/s:"
    fi
    echo "    A $name_a : $ta"
    echo "    B $name_b : $tb"
    echo "    A row: $(row_of "$la" "$test")"
    echo "    B row: $(row_of "$lb" "$test")"
    echo "    B vs A  : ${d} %"
    case "$arm" in
        pp32)
            if cmp_ge "$d" 0; then
                echo "    PASS: pp32 not worse than off"
            else
                echo "    FAIL: pp32 on is worse than off (${d} %)"
                return 1
            fi
            ;;
        pp512)
            if cmp_ge "$d" 0.5; then
                echo "    SHIP CANDIDATE: pp512 on > off by >= +0.5 % (${d} %)"
            else
                echo "    CLOSED at this body: pp512 on did not clear +0.5 % (${d} %)"
            fi
            ;;
        diag-nkvo1)
            echo "    (DIAGNOSTIC, NOT A SHIP GATE: -nkvo 1 FA-on, repeated for"
            echo "     lottery spread; compare against the pp512 pair above.)"
            ;;
    esac
    return 0
}

parse_arm() {
    case "$1" in
        trace-off|trace-on) parse_trace_arm "$1" ;;
        pp32|pp512|diag-nkvo1) parse_bench_arm "$1" ;;
        *) echo "FAIL: unknown arm $1" >&2; return 1 ;;
    esac
}

# ---------------------------------------------------------------------------
if [ "$do_run" -eq 1 ]; then
    make_wrapper || exit 1
    for _a in $ARMS; do
        run_arm "$_a" || exit 1
    done
fi
if [ "$do_parse" -eq 1 ]; then
    rc=0
    for _a in $ARMS; do
        parse_arm "$_a" || rc=1
        echo
    done
    [ "$rc" -eq 0 ] || { echo "h181: one or more arms FAILED the gate"; exit 1; }
    echo "h181: all parsed arms passed their gate"
fi
exit 0
