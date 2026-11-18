#!/bin/bash
# check_gates.sh -- the card-free host gate set (h440, extended h463).
#
# These are the checks that must pass before a build is trusted. They run on
# the dev box (no card, no container) and read both repos:
#
#   probe_registry_check.py            the probe table, the ELF manifest, the
#                                      builder probe drivers and both compose
#                                      forwarding services agree
#   probe_registry_check.py --selftest the same checker, against planted drift:
#                                      it MUST exit 1, else the gate above is
#                                      vacuous
#   p1_race.sh --selftest              the determinism driver forwards the
#                                      recipe flags (kv + claims) and a planted
#                                      dropped flag is detected
#   check_recipe.sh --selftest         the regime preflight refuses a
#                                      prefill-dominant run and accepts a
#                                      decode-dominant one (h478/h483)
#   known_failures.def                 the pp1024 deployment ceiling is pinned:
#                                      the recorded failure still matches, and a
#                                      pp1024 success claim needs a GRANT row
#
# The pin's own selftest plants a changed failure message and a claim without a
# grant; either passing the gate is a failure of the gate.
#
# Exit: 0 = all gates pass, 1 = a gate failed, 2 = a gate could not run.
#
# Usage:
#   bash docker-gaudi/check_gates.sh [--dev <llama.cpp>] [--builder <dir>]
#
# Env: LLAMA_CPP_REPO overrides the dev repo (same variable the compile
# wrapper exports), PYTHON overrides the interpreter.

set -euo pipefail

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
_dev="$(cd "$_script_dir/../.." &>/dev/null && pwd)/llama.cpp"
_builder="$(cd "$_script_dir/.." &>/dev/null && pwd)"

while (($#)); do
    case "$1" in
        --dev) _dev="$2"; shift 2 ;;
        --builder) _builder="$2"; shift 2 ;;
        *) echo "check_gates: invalid option $1"; exit 1 ;;
    esac
done

if [ -n "${LLAMA_CPP_REPO:-}" ]; then
    _dev="$LLAMA_CPP_REPO"
fi

_py="${PYTHON:-}"
if [ -z "$_py" ]; then
    # `python3` on Windows Git Bash can be the Microsoft Store alias stub: it
    # exists on PATH but exits non-zero. Probe each candidate for real.
    for _cand in python3 python; do
        if command -v "$_cand" >/dev/null 2>&1 && "$_cand" -c "import sys" >/dev/null 2>&1; then
            _py="$_cand"
            break
        fi
    done
fi
if [ -z "$_py" ]; then
    echo "check_gates: no working python3/python on PATH (set PYTHON=...)"
    exit 2
fi

_check="$_builder/docker-gaudi/tools/probe_registry_check.py"
if [ ! -f "$_check" ]; then
    echo "check_gates: $_check not found"
    exit 2
fi
if [ ! -f "$_dev/ggml/src/ggml-gaudi/tests/probe_bodies.def" ]; then
    echo "check_gates: $_dev is not a ggml-gaudi tree (no probe_bodies.def)"
    exit 2
fi

# ── the pp1024 known-failure pin (h463 item 1) ───────────────────────────────
#
# Card-free by construction: it validates the pin file and the claim surface,
# never a run. A FAIL row is the deployment ceiling in force -- its evidence
# must still quote the recorded message, so re-recording is forced when the
# failure moves. A success claim in docker-gaudi/*.md is only licensed by a
# GRANT row that names a record.
_pin_check() { # <docker-gaudi dir>  -> 0 pinned-and-consistent, 1 drift
    local dir="$1" pin="$1/known_failures.def" rc=0 row arm state evidence record hit
    local fail_msg='scratch: 2228224 B alloc/map failed'
    if [ ! -f "$pin" ]; then
        echo "  FAIL    pin file not found: $pin"
        return 1
    fi
    row=$(grep -E '^[[:space:]]*27B-pp1024[[:space:]]*\|' "$pin" || true)
    if [ -z "$row" ]; then
        echo "  FAIL    no 27B-pp1024 row in $pin"
        return 1
    fi
    if [ "$(printf '%s\n' "$row" | wc -l)" -ne 1 ]; then
        echo "  FAIL    more than one 27B-pp1024 row in $pin"
        return 1
    fi
    IFS='|' read -r arm state evidence record <<< "$row"
    state=$(printf '%s' "$state" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    evidence=$(printf '%s' "$evidence" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    record=$(printf '%s' "$record" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    case "$state" in
        FAIL)
            if [[ "$evidence" != *"$fail_msg"* ]]; then
                echo "  FAIL    pp1024 FAIL evidence no longer quotes: $fail_msg"
                echo "          (the failure moved -- re-record the pin, do not edit the quote)"
                rc=1
            fi
            ;;
        GRANT)
            if [ -z "$record" ] || [ -z "$evidence" ]; then
                echo "  FAIL    pp1024 GRANT needs a non-empty evidence and record"
                rc=1
            fi
            ;;
        *)
            echo "  FAIL    pp1024 state '$state' is neither FAIL nor GRANT"
            rc=1
            ;;
    esac
    # A success claim in a record file is a failure unless a GRANT licenses it.
    # (The pin file itself is excluded: its header documents the rule.)
    if [ "$state" != GRANT ]; then
        hit=$(grep -HniE 'pp1024' "$dir"/*.md 2>/dev/null \
              | grep -iE 'pass|green|works|supported|succeeds|fixed|resolved' \
              | grep -viE 'fail|not |never|no |cannot|without|ceiling|refus|unsupport' || true)
        if [ -n "$hit" ]; then
            echo "  FAIL    pp1024 success claim with no GRANT row:"
            printf '          %s\n' "$hit"
            rc=1
        fi
    fi
    return "$rc"
}

_pin_selftest() { # proves the pin gate is not vacuous
    local tmp ok=0
    tmp=$(mktemp -d 2>/dev/null) || { echo "  FAIL    pin selftest: mktemp failed"; return 2; }
    mkdir -p "$tmp/base" "$tmp/msg" "$tmp/claim" "$tmp/grant"

    # SELF-FIXTURED FAIL baseline: the live row's state is not stable (h455
    # granted pp1024), so the gate's FAIL properties are proved against a
    # fixture this test owns, never against the live pin.
    cat > "$tmp/base/known_failures.def" <<'PIN'
# pin self-test fixture: a FAIL-baseline row, independent of the live pin
27B-pp1024 | FAIL | scratch: 2228224 B alloc/map failed | fixture (message-drift and no-grant plants)
PIN
    _pin_check "$tmp/base" >/dev/null 2>&1 \
        && echo "  OK      baseline FAIL pin passes" \
        || { echo "  FAIL    baseline FAIL pin did not pass"; ok=1; }

    # plant 1: the recorded message changed
    sed 's/scratch: 2228224 B/scratch: 4096 B/' "$tmp/base/known_failures.def" \
        > "$tmp/msg/known_failures.def"
    if _pin_check "$tmp/msg" >/dev/null 2>&1; then
        echo "  FAIL    a changed failure message still passed the pin"
        ok=1
    else
        echo "  OK      a changed failure message fails the pin"
    fi

    # plant 2: a pp1024 success claim with no grant
    cp "$tmp/base/known_failures.def" "$tmp/claim/"
    printf 'The 27B pp1024 cell passes at the new tip.\n' > "$tmp/claim/README.md"
    if _pin_check "$tmp/claim" >/dev/null 2>&1; then
        echo "  FAIL    a green pp1024 claim without a grant still passed"
        ok=1
    else
        echo "  OK      a green pp1024 claim without a grant fails the pin"
    fi

    # plant 3: the same claim WITH a grant row must pass (the grant direction)
    grep -v '^27B-pp1024' "$tmp/base/known_failures.def" > "$tmp/grant/known_failures.def"
    printf '27B-pp1024 | GRANT | h999 log: pp1024 68.0 t/s | h999 sweep record\n' \
        >> "$tmp/grant/known_failures.def"
    cp "$tmp/claim/README.md" "$tmp/grant/"
    _pin_check "$tmp/grant" >/dev/null 2>&1 \
        && echo "  OK      a grant row licenses the pp1024 claim" \
        || { echo "  FAIL    a valid GRANT row did not license the claim"; ok=1; }

    rm -rf "$tmp"
    if [ "$ok" -ne 0 ]; then
        echo "PIN SELFTEST FAIL: the pp1024 pin no longer catches drift"
        return 1
    fi
    echo "PIN SELFTEST OK: the ceiling cannot be claimed or silently changed"
    return 0
}

_status=0
echo "== gate: probe registry =="
"$_py" -I "$_check" --dev "$_dev" --builder "$_builder" || _status=$?
if [ "$_status" -eq 0 ]; then
    echo "== gate: probe registry self-test =="
    "$_py" -I "$_check" --dev "$_dev" --builder "$_builder" --selftest || _status=$?
fi

echo "== gate: p1_race recipe-flag self-test =="
_p1="$_builder/docker-gaudi/p1_race.sh"
if [ ! -f "$_p1" ]; then
    echo "check_gates: $_p1 not found"
    [ "$_status" -ne 0 ] || _status=2
else
    bash "$_p1" --selftest || _status=$?
fi

echo "== gate: check_recipe regime preflight self-test =="
_cr="$_builder/docker-gaudi/check_recipe.sh"
if [ ! -f "$_cr" ]; then
    echo "check_gates: $_cr not found"
    [ "$_status" -ne 0 ] || _status=2
else
    bash "$_cr" --selftest || _status=$?
fi

echo "== gate: pp1024 known-failure pin =="
if _pin_check "$_builder/docker-gaudi"; then
    echo "== gate: pp1024 pin self-test =="
    _pin_selftest || _status=$?
else
    _status=1
fi

if [ "$_status" -ne 0 ]; then
    echo "check_gates: FAILED (exit $_status)"
    exit "$_status"
fi
echo "check_gates: all gate(s) passed"
