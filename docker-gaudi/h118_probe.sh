#!/bin/bash
# h118 probe: M9 — does a prefill body's column re-read get faster when the
# weight plane is SRAM-resident?
#
# The vehicle is rung `q8_perf`, NOT the launcher: it already stages the two
# q8 weight planes in SRAM (GAUDI_Q8_W_SRAM), already takes an arbitrary body
# name (GAUDI_Q8_KERNEL) and already understands split-K. h118 added
# GAUDI_Q8_TOK so it can also express the column count the prefill route sends
# (index_space[1] = n_tok). With TOK=1 this is the P3/decode arm that measured
# +8-19 %; the question here is only whether TOK>=2 moves that.
#
# The timed region is the launch alone, so the staging cost is NOT in these
# numbers; add it analytically (plane / 641 GB/s at 47 MiB, or / 119.7 GB/s at
# the 3-4 MiB class h114 measured) before comparing to a 25 % op-time bar.
#
#   sweep        every tok x {dram,sram} at the default shape   <- the session
#   a<T>         one DRAM arm at tok T   (e.g. a512)
#   s<T>         one SRAM arm at tok T   (e.g. s512)
#   closeout     the MUL_MAT gate on the same build
#
# Shape: K=14336 N=2048 -> plane (w_q 29.4 MB + w_d 1.8 MB) = 31.2 MB, i.e.
# the largest 27B-fitting class (attention planes are 17-35 MB). The 27B's
# FFN planes are 50.1 MB and do NOT fit 48 MiB SRAM, so they cannot be staged
# whole at any offset.
#
# The body is the SHIPPED q8 prefill default for n_pad < 8192:
# ggml_gemv_q8_0_lanes_splitk4_tok2_adiet (split-K 4 x 2-column tile).
#
# Logs go under $RUN_LOG_PATH/gaudi/ so run_device fetches them back.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH

unset GGML_GAUDI_FAKE
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

_logs="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$_logs"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)

K=${H118_K:-14336}
N=${H118_N:-2048}
RUNS=${H118_RUNS:-30}
KERNEL=${H118_KERNEL:-ggml_gemv_q8_0_lanes_splitk4_tok2_adiet}
TILE=${H118_TILE:-2}

ARM=${1:-sweep}

_q8() { # _q8 <tok> <sram 0|1>
    local tok=$1 sram=$2
    echo "=== ARM tok=$tok sram=$sram K=$K N=$N runs=$RUNS kernel=$KERNEL ==="
    GAUDI_Q8_K="$K" GAUDI_Q8_N="$N" GAUDI_Q8_RUNS="$RUNS" GAUDI_Q8_TOK="$tok" \
    GAUDI_Q8_TILE="$TILE" GAUDI_Q8_SPLITK=4 GAUDI_Q8_W_SRAM="$sram" \
    GAUDI_Q8_KERNEL="$KERNEL" \
        ./gaudi-bringup q8_perf
    echo "=== rc=$? tok=$tok sram=$sram ==="
}

case "$ARM" in
sweep)
    for tok in 4 8 32 128 512; do
        for sram in 0 1; do
            _q8 "$tok" "$sram"
        done
    done
    ;;
a*|s*)
    tok=${ARM#?}
    case "$ARM" in a*) sram=0 ;; s*) sram=1 ;; esac
    case "$tok" in ''|*[!0-9]*) echo "bad arm '$ARM'"; exit 2 ;; esac
    _q8 "$tok" "$sram"
    ;;
closeout)
    # the standing gate: the rung edit must not have moved the op surface
    GGML_GAUDI_BATCH=0 ./test-backend-ops test -o MUL_MAT -b GAUDI0
    ;;
*)
    echo "usage: $0 {sweep|a<tok>|s<tok>|closeout}"
    exit 2
    ;;
esac
