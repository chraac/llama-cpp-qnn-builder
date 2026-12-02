#!/bin/bash
# ship_gate.sh -- h1243: THE ship gate for a ggml-gaudi lane.
#
# WHY THIS EXISTS
#   Every ship lane so far hand-rolled its own verdict (h1234, h1237, h1239):
#   the battery on both arms, the tg A/B in both orders, the pp512 guard, the
#   filtered text diff -- each re-derived by hand, each skippable by forgetting.
#   This wrapper runs ONE evaluator, docker-gaudi/tools/ship_gate_eval.py, which
#   encodes the rules so none can be skipped. The rules, the band and the exit
#   codes are documented at the top of that file; this header is the usage.
#
# WHAT IT READS
#   Logs that already exist under run_logs/gaudi/device/ (dry run: card-free,
#   build-free): the llama-bench pair per container (the token A/B in both
#   orders), the two test-backend-ops battery logs, the two greedy llama-cli
#   logs. Nothing is run, nothing is built, no log is modified (the selftest's
#   plants work on copies under a temp dir).
#
# EXIT (the evaluator's; this wrapper exec's it, so the code IS the python's)
#   0 SHIP     3 EQUAL     1 NO-SHIP     2 FAIL (battery / text / prefill /
#                                             missing input)
#   Read the code from ${PIPESTATUS[0]} after a pipe -- never from `$?` of a
#   pipe's tail (that is tail's 0). `ship_gate.sh --selftest` shows the trap:
#
#     bash docker-gaudi/ship_gate.sh --logs ... --prefix ... | tee gate.log
#     echo "gate rc=${PIPESTATUS[0]}"        # <- the gate's code
#
# USAGE
#   Dry run over existing logs (the card lanes call this after run_device.sh
#   fetched the logs; filenames follow the round drivers):
#     bash docker-gaudi/ship_gate.sh --logs run_logs/gaudi/device \
#          --prefix h1238d --baseline def --candidate p18 --rev <rev> \
#          [--orders A:B] [--battery-prefix <prefix>_battery] [--cli-prefix <prefix>_cli] \
#          [--cli-baseline <stored flagless-default cli log>] \
#          [--bar-percent 1.2] [--pp-guard 1.0] [--min-tests 1237] [--mode ship|equal]
#     bench   <logs>/<prefix>_bench_<CONTAINER>_<arm>.<rev>.log
#     battery <logs>/<prefix>_battery_<arm>.<rev>.log      (override: --battery-*)
#     cli     <logs>/<prefix>_cli_<arm>.<rev>.log           (override: --cli-*)
#     --orders A:B  order 1 = containers that ran baseline->candidate, order 2 =
#                   candidate->baseline (h1238d used A,A2:B,B2). Each order its
#                   own containers; delta = candidate / baseline - 1 per container.
#   bash docker-gaudi/ship_gate.sh --selftest [--logs DIR]
#         the plants on copies (swapped tg, tg regression, one text character,
#         pp -2 %, battery deleted, the 610/610 battery, MOCK, a misattributed
#         rev, NO-SHIP without a battery) + the real cases read in place + the
#         pipe trap; exit 0 = every plant moved only its pinned dimension and
#         flipped the verdict, and the piped code is the gate's.
#   bash docker-gaudi/ship_gate.sh --run --host <user@host> [--pass <pw>] \
#          --driver <round driver under docker-gaudi/> --arms "A A2 B B2 C" \
#          -- <the dry-run arguments above>
#         LIVE mode (not exercised in h1243): runs the driver's arms on the card
#         through run_device.sh one at a time (one card owner), then evaluates
#         the fetched logs. A driver arm that exits non-zero stops the run with
#         exit 2 and names the arm.
#
# ENV
#   PYTHON overrides the interpreter (else python3 / python, probed -- the
#   Store alias stub on Windows Git Bash exits non-zero on `-c`).
#   GAUDI_DEVICE_PASS is run_device.sh's password variable (--run mode).
#
# The evaluator reads untrusted logs under `python -I` (isolated mode).
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
_eval="$_script_dir/tools/ship_gate_eval.py"

_resolve_py() {
    if [ -n "${PYTHON:-}" ]; then
        printf '%s' "$PYTHON"
        return 0
    fi
    local cand
    for cand in python3 python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys" >/dev/null 2>&1; then
            printf '%s' "$cand"
            return 0
        fi
    done
    return 1
}

_usage() {
    sed -n '/^# USAGE$/,/^# ENV$/p' "$0" | sed 's/^# \{0,1\}//'
}

# The pipe trap, shown: the real gate piped into tail reports tail's 0 in $?
# and its own code in ${PIPESTATUS[0]}. One NO-SHIP plant and one FAIL plant.
# NOTE the second form of the trap: `rc=$?; ps0=${PIPESTATUS[0]}` is ALSO wrong
# -- the first assignment resets PIPESTATUS, so ps0 reads 0. The array must be
# captured in the statement right after the pipeline: ps=("${PIPESTATUS[@]}").
_pipe_trap_demo() { # $1 = python, $2 = the kept plants dir
    local py="$1" root="$2" planted want rc_after ps0 ps1 fails=0
    local ps=()
    for planted in p_a_swap p_b_text; do
        want=1; [ "$planted" = p_b_text ] && want=2
        "$py" -I "$_eval" --logs "$root/$planted" --prefix h1234_g3 --baseline off --candidate on \
            --rev 102644a76b --battery-prefix h1234b_g1_full 2>/dev/null | tail -1 >/dev/null
        ps=("${PIPESTATUS[@]}"); rc_after=${ps[1]}; ps0=${ps[0]}; ps1=${ps[1]}
        if [ "$ps0" -eq "$want" ] && [ "$rc_after" -eq 0 ] && [ "$ps1" -eq 0 ]; then
            printf '  OK   %-10s ship_gate | tail -1 :  $?=%s (tail)   ${PIPESTATUS[0]}=%s (the gate)   ${PIPESTATUS[1]}=%s   expected gate %s\n' \
                "$planted" "$rc_after" "$ps0" "$ps1" "$want"
        else
            printf '  FAIL %-10s $?=%s PIPESTATUS[0]=%s PIPESTATUS[1]=%s, expected gate %s\n' \
                "$planted" "$rc_after" "$ps0" "$ps1" "$want"
            fails=$((fails + 1))
        fi
    done
    # and the honest form a lane writes: the code captured, then echoed
    "$py" -I "$_eval" --logs "$root/p_b_text" --prefix h1234_g3 --baseline off --candidate on \
        --rev 102644a76b --battery-prefix h1234b_g1_full 2>/dev/null | tail -1 >/dev/null
    ps=("${PIPESTATUS[@]}"); ps0=${ps[0]}
    printf '  %s   %-10s | tee gate.log; rc=${PIPESTATUS[0]}  -> rc=%s (the VERDICT line above says exit 2)\n' \
        "$([ "$ps0" -eq 2 ] && echo OK || echo FAIL)" p_b_text "$ps0"
    [ "$ps0" -eq 2 ] || fails=$((fails + 1))
    return "$fails"
}

_selftest() { # $@ = [--logs DIR]
    local py rc tmp prc
    py="$(_resolve_py)" || { echo "ship_gate: no working python3/python on PATH (set PYTHON=...)" >&2; exit 2; }
    [ -f "$_eval" ] || { echo "ship_gate: $_eval not found" >&2; exit 2; }
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/ship_gate_pipe.XXXXXX")" || { echo "ship_gate: mktemp failed" >&2; exit 2; }
    "$py" -I "$_eval" --selftest --keep-plants "$tmp" "$@"
    rc=$?
    if [ "$rc" -eq 2 ]; then
        rm -rf "$tmp"
        exit 2   # the fixture is missing: the evaluator named it
    fi
    echo "-- the pipe trap (ship_gate ... | tail -1: \$? is tail's, \${PIPESTATUS[0]} is the gate's)"
    _pipe_trap_demo "$py" "$tmp"
    prc=$?
    rm -rf "$tmp"
    if [ "$rc" -ne 0 ]; then
        echo "selftest: FAIL (evaluator rc $rc)"
        exit "$rc"
    fi
    if [ "$prc" -ne 0 ]; then
        echo "selftest: FAIL (the pipe-trap rows)"
        exit 1
    fi
    echo "selftest: PASS"
    exit 0
}

_run_live() { # --run --host U@H [--pass P] --driver D --arms "A B" -- <eval args>
    local host="" pass="${GAUDI_DEVICE_PASS:-}" driver="" arms="" rc py arm
    while [ $# -gt 0 ]; do
        case "$1" in
            --host) host="$2"; shift 2 ;;
            --pass) pass="$2"; shift 2 ;;
            --driver) driver="$2"; shift 2 ;;
            --arms) arms="$2"; shift 2 ;;
            --) shift; break ;;
            *) echo "ship_gate --run: unknown option '$1'" >&2; exit 2 ;;
        esac
    done
    if [ -z "$host" ] || [ -z "$driver" ] || [ -z "$arms" ]; then
        echo "ship_gate --run: needs --host, --driver and --arms" >&2
        exit 2
    fi
    if [ ! -f "$_script_dir/$driver" ]; then
        echo "ship_gate --run: $_script_dir/$driver not found" >&2
        exit 2
    fi
    py="$(_resolve_py)" || { echo "ship_gate: no working python3/python on PATH (set PYTHON=...)" >&2; exit 2; }
    for arm in $arms; do
        echo "ship_gate --run: $driver $arm on $host"
        "$_script_dir/run_device.sh" --host "$host" ${pass:+--pass "$pass"} -- bash "./$driver" "$arm"
        rc=$?
        if [ "$rc" -ne 0 ]; then
            echo "ship_gate --run: driver $driver $arm exited $rc -- not evaluating" >&2
            exit 2
        fi
    done
    "$py" -I "$_eval" "$@"
    rc=$?
    exit "$rc"
}

case "${1:-}" in
    --selftest) shift; _selftest "$@" ;;
    --run) shift; _run_live "$@" ;;
    -h|--help) _usage; exit 0 ;;
    '') _usage >&2; exit 2 ;;
    *)
        py="$(_resolve_py)" || { echo "ship_gate: no working python3/python on PATH (set PYTHON=...)" >&2; exit 2; }
        [ -f "$_eval" ] || { echo "ship_gate: $_eval not found" >&2; exit 2; }
        # exec: the python's exit code becomes this script's -- nothing to read
        # from a pipe but PIPESTATUS[0] once a lane pipes this through tee/tail.
        exec "$py" -I "$_eval" "$@"
        ;;
esac
