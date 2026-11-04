#!/bin/bash
# h59 probe -- price the DELTA family: one 27B Q4_0 decode measured with a
# GGML_SCHED_DEBUG=2 split dump and a GGML_GAUDI_PROFILE CSV from the SAME
# invocation, then delta_share.py (host ms and % token per op family) on the
# dev box. The sched dump supplies the split walk; the CSV supplies device
# time; delta_share.py charges the host gap between two graph spans to the
# following CPU split's family. The printed `delta` host ms is h57's gate
# quantity (DELTA host share >= 5 % of the decode token at -nkvo 0).
#
#   attest   H3 smoke rung: hlthunk open/count/hw_ip/version + NOP CB
#   measure  one 27B Q4_0 decode (llama-bench -p 1 -n 8, -nkvo 0) with the
#            sched dump and the profile CSV from one invocation; asserts the
#            CSV exists and is non-empty
#   closeout DEV BOX ONLY: delta_share.py over the fetched /mnt artifacts
#            (default run_logs/gaudi/device/h59_sched.log + h59_prof.csv)
#            H59_GRAPHS = the token window in delta_share's unit, GAUDI splits
#            per decode step (default 337 for the 27B). NOT 15: 15 was the
#            sched dump's llama-graph count, and a 15-split window is 4 % of a
#            token (5.5 ms), which makes the family percentages meaningless.
#
# Copy policy: run_device.sh syncs exactly ONE tree, named by --build-dir, and
# the container sees it under the fixed remote name build_gaudi/. There is
# deliberately NO second sync surface for probe scripts, so copy this file
# into the tree you are about to run. Full recipe, all from <builder>:
#
#   ./docker-gaudi/docker_compose_compile.sh --output ./build_gaudi_prof \
#       --cmake-options "-DGGML_GAUDI_PROFILING=on"
#   cp docker-gaudi/h59_probe.sh build_gaudi_prof/h59_probe.sh
#   ./docker-gaudi/run_device.sh --host <card> --build-dir ../build_gaudi_prof \
#       --env GGML_GAUDI_PROFILE=/mnt/run_logs/gaudi/h59_prof.csv \
#       -- ./h59_probe.sh measure
#
# The two path spellings are NOT interchangeable: docker_compose_compile.sh
# mkdir's --output BEFORE it cd's to docker-gaudi/, so --output is CWD-relative
# (./build_gaudi_prof from the builder root); run_device.sh resolves --build-dir
# against docker-gaudi/, so the same tree is ../build_gaudi_prof there. The
# shipped tree build_gaudi/ needs its own copy of this script too.
# `closeout` never runs in the container.
#
# The prof build is a full separate build (not the warm ~35 s rebuild) and
# needs -DGGML_GAUDI_PROFILING=on; a normal build emits no CSV. Its absolute
# t/s is not comparable to a non-prof build -- only the share is.
#
# Zero model loads in attest; measure loads the 27B once (the card host has
# ~2 loads per invocation). One arm per invocation.

_arm="${1:-}"

# Container arms: cwd is /mnt/build_gaudi (the only mount the device service
# has for scripts). closeout runs on the dev box and must not cd.
case "$_arm" in
    attest|measure)
        cd /mnt/build_gaudi || exit 1
        export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
        export GGML_GAUDI_LAUNCH="${GGML_GAUDI_LAUNCH:-hlthunk}"
        export GGML_GAUDI_KERNEL_PATH="${GGML_GAUDI_KERNEL_PATH:-/mnt/build_gaudi/kernels}"
        export GGML_GAUDI_REQUIRE_DEVICE="${GGML_GAUDI_REQUIRE_DEVICE:-1}"
        echo "=== h59 $_arm $(date -u +%Y-%m-%dT%H:%M:%SZ) rev $(cat /mnt/build_gaudi/build_rev.txt 2>/dev/null || echo n/a) ==="
        echo "--- device nodes ---"
        ls -l /dev/accel/ 2>&1 | sed 's/^/  /'
        ;;
esac

_run_logs="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
_sched_log="$_run_logs/h59_sched.log"
_prof_csv="${GGML_GAUDI_PROFILE:-$_run_logs/h59_prof.csv}"
_model='models/Qwen3.8-27B-q4.gguf'

arm_attest() {
    echo "=== smoke (pre-run canary) ==="
    ./gaudi-bringup smoke 2>&1 | sed 's/^/  /'
    return "${PIPESTATUS[0]}"
}

arm_measure() {
    local rev rc
    rev="$(cat /mnt/build_gaudi/build_rev.txt 2>/dev/null || echo unknown)"
    mkdir -p "$_run_logs"
    echo "--- measure ---"
    echo "rev        : $rev"
    echo "model      : /mnt/build_gaudi/$_model"
    echo "profile csv: $_prof_csv (GGML_GAUDI_PROFILE)"
    echo "sched log  : $_sched_log"
    echo "argv       : GGML_SCHED_DEBUG=2 ./llama-bench -m $_model -p 1 -n 8 -r 1 -ngl 99 -v -nkvo 0"
    if [ ! -f "$_model" ]; then
        echo "FAIL: model $_model is not in this tree — push it with --push-models once"
        return 1
    fi
    # Refuse a stale CSV: a pre-existing non-empty file would satisfy the
    # assertion below without this run having written anything. Move it aside.
    if [ -s "$_prof_csv" ]; then
        echo "FAIL: $_prof_csv already exists and is non-empty — stale evidence."
        echo "      move it aside (or set GGML_GAUDI_PROFILE) and rerun"
        return 1
    fi
    export GGML_GAUDI_PROFILE="$_prof_csv"
    GGML_SCHED_DEBUG=2 ./llama-bench -m "$_model" -p 1 -n 8 -r 1 -ngl 99 -v -nkvo 0 \
        2>&1 | tee "$_sched_log"
    rc=${PIPESTATUS[0]}
    echo "=== llama-bench rc=$rc ==="
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: llama-bench exited $rc"
        return "$rc"
    fi
    if [ ! -s "$_prof_csv" ]; then
        echo "FAIL: profile csv $_prof_csv missing or empty."
        echo "      A GGML_GAUDI_PROFILE CSV needs -DGGML_GAUDI_PROFILING=on;"
        echo "      a normal build emits none (this run produced no attribution)."
        return 1
    fi
    echo "profile csv: $(wc -l < "$_prof_csv") line(s), first rows:"
    head -n 3 "$_prof_csv" | sed 's/^/  /'
    if [ ! -s "$_sched_log" ]; then
        echo "FAIL: sched log $_sched_log is empty"
        return 1
    fi
    echo "sched log  : $(wc -l < "$_sched_log") line(s), split headers: $(grep -c '## SPLIT' "$_sched_log")"
}

arm_closeout() {
    # Dev box: the fetched sched dump and CSV live under run_logs/gaudi/device/
    # (run_device.sh fetches ~/gaudi-device*/run_logs/gaudi/ there). The
    # prof tree is a separate build; nothing here touches the card.
    local csv="${1:-run_logs/gaudi/device/h59_prof.csv}"
    local sched="${2:-run_logs/gaudi/device/h59_sched.log}"
    local root py out
    root="$(cd "$(dirname "$0")/.." && pwd)"
    cd "$root" || exit 1
    if [ ! -f docker-gaudi/tools/delta_share.py ]; then
        echo "closeout: docker-gaudi/tools/delta_share.py not found under $root — run from the builder checkout"
        exit 1
    fi
    for _f in "$sched" "$csv"; do
        if [ ! -f "$_f" ]; then
            echo "closeout: missing input $_f"
            exit 1
        fi
        if [ ! -s "$_f" ]; then
            echo "closeout: input $_f is empty"
            exit 1
        fi
    done
    if command -v python >/dev/null 2>&1; then
        py=python
    elif command -v python3 >/dev/null 2>&1; then
        py=python3
    else
        echo "closeout: no python on PATH"
        exit 1
    fi
    mkdir -p run_logs/gaudi/device
    out=run_logs/gaudi/device/h59_delta_share.log
    graphs="${H59_GRAPHS:-337}"
    echo "=== h59 closeout sched=$sched csv=$csv graphs=$graphs ($py -I) ==="
    "$py" -I docker-gaudi/tools/delta_share.py "$sched" "$csv" --graphs "$graphs" 2>&1 | tee "$out"
    local rc=${PIPESTATUS[0]}
    echo "=== delta_share rc=$rc (log: $out) ==="
    return "$rc"
}

case "$_arm" in
    attest)   arm_attest ;;
    measure)  arm_measure ;;
    closeout) arm_closeout "${2:-}" "${3:-}" ;;
    *)
        echo "usage: $0 {attest|measure|closeout [profile.csv] [sched.log]}" >&2
        exit 2
        ;;
esac
exit $?
