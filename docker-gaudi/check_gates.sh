#!/bin/bash
# check_gates.sh -- the card-free host gate set (h440).
#
# These are the checks that must pass before a build is trusted. They run on
# the dev box (no card, no container) and read both repos:
#
#   probe_registry_check.py            the probe table, the ELF manifest and
#                                      both compose forwarding services agree
#   probe_registry_check.py --selftest the same checker, against a planted
#                                      bogus knob: it MUST exit 1, else the
#                                      gate above is vacuous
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

_status=0
echo "== gate: probe registry =="
"$_py" -I "$_check" --dev "$_dev" --builder "$_builder" || _status=$?
if [ "$_status" -eq 0 ]; then
    echo "== gate: probe registry self-test =="
    "$_py" -I "$_check" --dev "$_dev" --builder "$_builder" --selftest || _status=$?
fi

if [ "$_status" -ne 0 ]; then
    echo "check_gates: FAILED (exit $_status)"
    exit "$_status"
fi
echo "check_gates: all gate(s) passed"
