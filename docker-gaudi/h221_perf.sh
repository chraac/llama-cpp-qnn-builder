#!/bin/bash
# h221 -- the e2e A/B for the two shipped body changes, through the real
# dispatch path (GGML_GAUDI_Q4_KERNEL -> kernels/<name>.o, gaudi-ops.cpp:3708).
#
#   *_epi_base : gemv_q4_0_epix2_base = pre-h209 (old epilogue AND old unpack)
#   *_u4_base  : gemv_q4_0_u4cvt_base = post-h209, pre-h221
#   *_shipped  : unset = the shipped body (both changes)
#
# 1B first (three arms, 771 MB loads), then the 27B (two arms -- the host has
# 14 GB RAM against a 14.63 GiB model, so ~2 loads is the budget).
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi; mkdir -p "$OUT"

arm() {
    local m="$1" label="$2"; shift 2
    echo "===== $label ($m) ====="
    env "$@" ./llama-bench -m "$m" -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 -lm dio \
        2>&1 | tee "$OUT/h221_perf_${label}.${REV}.log" | grep -E '^\| *pp32|^\| *tg16'
}

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
arm $M1 1b_shipped
arm $M1 1b_epi_base GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_epix2_base
arm $M1 1b_u4_base  GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_u4cvt_base

M27=models/Qwen3.8-27B-q4.gguf
arm $M27 27b_epi_base GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_epix2_base
arm $M27 27b_shipped
echo "===== H221 PERF DONE"
