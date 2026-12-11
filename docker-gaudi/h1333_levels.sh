#!/bin/bash
# h1333 wave 1 -- the three-level baseline at the new default (dev ece5e20dd9):
#   op-internal : the operand_bw gemv rung (one real decode GEMV launch)
#   op          : test-backend-ops perf, MUL_MAT
#   model       : llama-bench 27B / 1B, flagless against the opt-out, interleaved
# plus the correctness gates that were not run at the default (opt-out suite,
# the four text gates) and the per-pass trace census.
#
# Run INSIDE the device container, ONE arm per invocation, from <builder>:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       -- ./h1333_levels.sh <arm> [round]
# run_device.sh does NOT ship scripts out of docker-gaudi/: this file is copied
# into build_gaudi/ by hand (the tree is mounted at /mnt/build_gaudi).
#
# Routes. FLAGLESS = no GGML_GAUDI_SCAL_* / GGML_GAUDI_TPC_LAUNCH_FORM set at all
# (since h1332 that is the scal pass + vendor_init). OPT-OUT = GGML_GAUDI_SCAL_PASS=0
# (the shipped route). A form is never named here.
#
# Wave 2 (the chain ladder, needs the rung controls of dev h1333):
#   obw <flagless|optout> <N> <chain> [proof]
#     ./gaudi-bringup operand_bw gemv with GAUDI_OBW_N=<N> and
#     GAUDI_OBW_CHAIN=<chain>. `proof` adds GAUDI_OBW_SAMPLES=1 and the route's
#     per-pass trace knob (GGML_GAUDI_SCAL_PASS_TRACE=1 on the pass,
#     GGML_GAUDI_BATCH_TRACE=1 on the legacy route) so the number of passes per
#     timed sample can be counted between the sample markers. A proof run's
#     timings are NOT a measurement (the trace prints inside the timed loop).
#
# Every arm writes $RUN_LOG_PATH/gaudi/h1333/<arm>[_<args>].log and ends with a
# `build:` line carrying the rev and the exit code of the measured command.

set -u
ARM="${1:-}"
RND="${2:-1}"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1333"
mkdir -p "$OUT"
LOG="$OUT/$(printf '%s' "$ARM${*:+_$*}" | tr ' ' '_').log"

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
M27=/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf
M1=/mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

# no route knob is inherited: every arm starts from the flagless default
unset GGML_GAUDI_SCAL_PASS GGML_GAUDI_SCAL_OPERANDS GGML_GAUDI_SCAL_COPY \
      GGML_GAUDI_SCAL_PASS_ROUTE GGML_GAUDI_TPC_LAUNCH_FORM

route() {  # route <flagless|optout>  -- both directions: the knob never leaks
    if [ "$1" = optout ]; then
        export GGML_GAUDI_SCAL_PASS=0
    else
        unset GGML_GAUDI_SCAL_PASS GGML_GAUDI_SCAL_OPERANDS GGML_GAUDI_SCAL_COPY \
              GGML_GAUDI_SCAL_PASS_ROUTE GGML_GAUDI_TPC_LAUNCH_FORM
    fi
    # the environment the measured process will inherit, printed as evidence
    echo "[h1333] arm=$ARM round=$RND route=$1 env=[$(env | grep -E '^GGML_GAUDI_(SCAL_PASS|SCAL_OPERANDS|SCAL_COPY|SCAL_PASS_ROUTE|TPC_LAUNCH_FORM)=' | tr '\n' ' ')]"
}

run() {  # run <timeout_s> <label> <cmd...>   -- rc is echoed, never swallowed
    local t="$1" label="$2"; shift 2
    echo "[h1333] BEGIN $label: $*"
    timeout "$t" "$@"
    local rc=$?
    echo "[h1333] END   $label rc=$rc"
    return $rc
}

bench() {  # bench <model> <label>
    run 1800 "$1" ./llama-bench -m "$2" -p 512 -n 16,64,256 -r 3 -ngl 99 -lm dio
}

{
case "$ARM" in
canary)
    route flagless
    run 600 canary ./gaudi-bringup smoke
    ;;
suite0)
    route optout
    run 1800 suite0 ./test-backend-ops -b GAUDI0
    ;;
obw_pass|obw_legacy)
    if [ "$ARM" = obw_legacy ]; then route optout; else route flagless; fi
    run 600 "$ARM" ./gaudi-bringup operand_bw gemv
    ;;
perf_pass|perf_legacy)
    if [ "$ARM" = perf_legacy ]; then route optout; else route flagless; fi
    run 1800 "$ARM" ./test-backend-ops perf -b GAUDI0 -o MUL_MAT
    ;;
obw)  # obw <flagless|optout> <N> <chain> [timed|proof] [form] [merge]   ($1 is the arm word `obw`)
    O_ROUTE="${2:-}" O_N="${3:-}" O_CHAIN="${4:-}" O_MODE="${5:-timed}" O_FORM="${6:-}" O_MERGE="${7:-}"
    # `merge` may be given in the form position (an empty argument does not
    # survive the transport): "obw flagless 17408 13 timed merge".
    if [ "$O_FORM" = merge ] && [ -z "$O_MERGE" ]; then O_MERGE=merge; O_FORM=""; fi
    if [ $# -lt 4 ] || { [ "$O_ROUTE" != flagless ] && [ "$O_ROUTE" != optout ]; } \
       || ! [[ "$O_N" =~ ^[0-9]+$ ]] || ! [[ "$O_CHAIN" =~ ^[0-9]+$ ]] \
       || { [ "$O_MODE" != timed ] && [ "$O_MODE" != proof ]; } \
       || { [ -n "$O_FORM" ] && [ "$O_FORM" != vendor ] && [ "$O_FORM" != vendor_op ] && [ "$O_FORM" != vendor_wait ]; } \
       || { [ -n "$O_MERGE" ] && [ "$O_MERGE" != merge ]; } \
       || { [ -n "$O_FORM$O_MERGE" ] && [ "$O_ROUTE" != flagless ]; }; then
        echo "usage: $0 obw <flagless|optout> <N> <chain> [timed|proof] [vendor|vendor_op|vendor_wait] [merge]" >&2
        echo "  a form or merge is accepted only on the flagless (pass) route; 'default' is never accepted" >&2
        exit 2
    fi
    route "$O_ROUTE"
    export GAUDI_OBW_N="$O_N" GAUDI_OBW_CHAIN="$O_CHAIN"
    [ -n "$O_FORM" ] && export GGML_GAUDI_TPC_LAUNCH_FORM="$O_FORM"
    [ -n "$O_MERGE" ] && export GGML_GAUDI_SCAL_PASS_ROUNDING="$O_MERGE"
    echo "[h1333] obw N=$O_N chain=$O_CHAIN mode=$O_MODE form=${O_FORM:-default} merge=${O_MERGE:-off} env=[$(env | grep -E '^GAUDI_OBW_|^GGML_GAUDI_TPC_LAUNCH_FORM=|^GGML_GAUDI_SCAL_PASS_ROUNDING=' | tr '\n' ' ')]"
    if [ "$O_MODE" = proof ]; then
        export GAUDI_OBW_SAMPLES=1
        if [ "$O_ROUTE" = optout ]; then export GGML_GAUDI_BATCH_TRACE=1; else export GGML_GAUDI_SCAL_PASS_TRACE=1; fi
    fi
    run 900 "obw-$O_ROUTE-N$O_N-c$O_CHAIN-$O_MODE${O_FORM:+-$O_FORM}${O_MERGE:+-$O_MERGE}" ./gaudi-bringup operand_bw gemv
    ;;
m27x|m1x)  # one interleave round: both routes, order alternating with the round
    if [ "$ARM" = m27x ]; then M="$M27"; else M="$M1"; fi
    if [ $((RND % 2)) -eq 1 ]; then order="flagless optout"; else order="optout flagless"; fi
    for r in $order; do
        route "$r"
        bench "$ARM-$r" "$M"
    done
    ;;
text1b|text1b0|text27b|text270)
    case "$ARM" in text1b) M="$M1"; route flagless ;; text1b0) M="$M1"; route optout ;;
                 text27b) M="$M27"; route flagless ;; text270) M="$M27"; route optout ;; esac
    run 900 "$ARM" ./llama-cli -m "$M" -c 512 -p France -n 64 -ngl 99 --temp 0 -st -kvo
    ;;
trace27)  # the per-pass census on the product carrier, flagless (Item 2's input)
    route flagless
    export GGML_GAUDI_SCAL_PASS_TRACE=1
    run 900 trace27 ./llama-bench -m "$M27" -p 0 -n 64 -r 1 -ngl 99 -lm dio -v
    ;;
*)
    echo "usage: $0 <canary|suite0|obw_pass|obw_legacy|perf_pass|perf_legacy|m1x|m27x|text1b|text1b0|text27b|text270|trace27> [round]" >&2
    echo "       $0 obw <flagless|optout> <N> <chain> [proof]" >&2
    exit 2
    ;;
esac
rc=$?
echo "build: $(cat build_rev.txt 2>/dev/null || echo unknown) arm=$ARM round=$RND rc=$rc"
exit $rc
} 2>&1 | tee "$LOG"
