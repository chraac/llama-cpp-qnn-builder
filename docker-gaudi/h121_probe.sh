#!/bin/bash
# h121 probe: where does a 27B pp32 prefill token go?
#
# One profiling build (-DGGML_GAUDI_PROFILING=on, a separate output tree) and two
# model loads: the 27B Q4_0 (the question) and the 1B Q8_0 (the control). Each
# arm runs `-p 32 -n 0` so only the prefill graph is exercised, with
# GGML_GAUDI_PROFILE=<csv> and GGML_SCHED_DEBUG=2 so delta_share.py can pair the
# device bus time with the scheduler splits. -r 3 keeps the pp32 t/s row usable
# as a same-container anchor (the profiler is on for it -- say so in the record).
#
#   prof27   27B Q4_0 pp32 profile + sched dump        <- the question
#   prof1b   1B Q8_0 pp32 profile + sched dump         <- the control
#   both     prof27 then prof1b (default; 2 loads)
#
# Logs and CSVs go under $RUN_LOG_PATH/gaudi/ so run_device.sh fetches them.

cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH

unset GGML_GAUDI_FAKE
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1

# the anchor regime (history §7): claim extra + delta, -nkvo 0
export GGML_GAUDI_CLAIM_EXTRA=1
export GGML_GAUDI_CLAIM_DELTA=1

M27=models/Qwen3.8-27B-q4.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf

_logs="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$_logs"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)

_prof() { # _prof <tag> <model> <pp> <nkvo>
    local tag=$1 model=$2 pp=$3 nkvo=$4
    local csv="$_logs/h121_prof_${tag}.${REV}.csv"
    local sched="$_logs/h121_sched_${tag}.${REV}.log"
    rm -f "$csv"
    echo "=== ARM $tag model=$model pp=$pp nkvo=$nkvo rev=$REV ==="
    GGML_GAUDI_PROFILE="$csv" GGML_SCHED_DEBUG=2 \
        ./llama-bench -m "$model" -p "$pp" -n 0 -ngl 99 -nkvo "$nkvo" -r 3 -lm dio -v \
        2>&1 | tee "$sched"
    local rc=${PIPESTATUS[0]}
    echo "=== rc=$rc tag=$tag ==="
    if [ ! -s "$csv" ]; then
        echo "FAIL: profile csv missing or empty: $csv"
        echo "      a profiler CSV needs -DGGML_GAUDI_PROFILING=on;"
        echo "      this tree's build_rev=$REV"
        return 1
    fi
    echo "profile csv: $csv ($(wc -l < "$csv") rows)"
    echo "sched log  : $sched ($(grep -c '## SPLIT' "$sched" 2>/dev/null || echo 0) split headers)"
}

ARM=${1:-both}
case "$ARM" in
prof27) _prof 27b_pp32 "$M27" 32 0 ;;
prof1b) _prof 1b_pp32 "$M1" 32 0 ;;
both)
    _prof 27b_pp32 "$M27" 32 0
    _prof 1b_pp32 "$M1" 32 0
    ;;
*) echo "usage: $0 {prof27|prof1b|both}"; exit 2 ;;
esac
