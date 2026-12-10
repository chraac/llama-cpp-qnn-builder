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
# Every arm writes $RUN_LOG_PATH/gaudi/h1333/<arm>[_r<N>].log and ends with a
# `build:` line carrying the rev and the exit code of the measured command.

set -u
ARM="${1:-}"
RND="${2:-1}"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1333"
mkdir -p "$OUT"
LOG="$OUT/${ARM}${2:+_r$RND}.log"

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
M27=/mnt/build_gaudi/models/Qwen3.8-27B-q4.gguf
M1=/mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf

# no route knob is inherited: every arm starts from the flagless default
unset GGML_GAUDI_SCAL_PASS GGML_GAUDI_SCAL_OPERANDS GGML_GAUDI_SCAL_COPY \
      GGML_GAUDI_SCAL_PASS_ROUTE GGML_GAUDI_TPC_LAUNCH_FORM

route() {  # route <flagless|optout>
    if [ "$1" = optout ]; then export GGML_GAUDI_SCAL_PASS=0; fi
    echo "[h1333] arm=$ARM round=$RND route=$1"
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
    exit 2
    ;;
esac
rc=$?
echo "build: $(cat build_rev.txt 2>/dev/null || echo unknown) arm=$ARM round=$RND rc=$rc"
exit $rc
} 2>&1 | tee "$LOG"
