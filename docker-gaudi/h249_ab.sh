#!/bin/bash
# h249 -- FA head_dim 256 dot chain as the x2 form.
#
# The shipped FA 256 body accumulates the row dot as one v_f32_mul_b followed by
# three dependent v_f32_mac_b (4 ops on one 64-lane vector), then one
# v_f32_reduce_add. The candidate pairs the four q chunks and the two K chunks
# into 128-lane float128 registers and folds each half with one x2 op:
#   dotv2  = v_f32_mul_x2_b(q01, kk0.v1, kk0.v2)
#   dotv2  = v_f32_mac_x2_b(q23, kk1.v1, kk1.v2, dotv2)
#   dot    = v_f32_reduce_add(v_f32_add_b(dotv2.v1, dotv2.v2))
# Static gate (card-free, whole-kernel dump): 1504 -> 1502 words, dot chain
# 4 -> 2, 0 VLM / 0 SLM, mov counts unchanged (no pairing movs).
#
# CAUTION: the SPMU FA fixture defaults to GAUDI_FA_DK=64, which runs the 64
# single-chain body -- not the code this change touches. Every arm below pins
# GAUDI_FA_DK=256 so the 256 body is the one measured.
#
#   shipped     ggml_flash_attn_ext_f32            (the dispatch default)
#   x2dot_base  the probe at X2DOT=0 -- the A/A control: a probe-body copy of
#               the shipped chain, so its numbers must reproduce `shipped`
#   x2dot       the probe at X2DOT=1 -- the candidate
#
#   bash docker-gaudi/run_device.sh --host <card-host> -- ./h249_ab.sh
#   (the container cwd is /mnt/build_gaudi; stage this script there first, the
#   same way every h*_probe/h*_ab arm is staged -- build_gaudi/ is not touched
#   by this file.)
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

fa() {
    local label="$1"; shift
    local log="$OUT/h249_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_STIM=fa GAUDI_FA_DK=256 GAUDI_FA_KV=4096 GAUDI_FA_NHK=8 \
        GAUDI_FA_GQA=1 GAUDI_FA_NT=1 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_WARMUP=3 \
        "$@" ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "fa stimulus: kernel=|fa (PASS|FAIL)\] sanity|\[SPMU\] event\[|\[SPMU\] wall|\[SPMU (PASS|FAIL)\]" \
        "$log" | head -10
    echo "exit $rc (log $log)"
}

fa shipped     GAUDI_SPMU_FA_KERNEL=ggml_flash_attn_ext_f32
fa x2dot_base  GAUDI_SPMU_FA_KERNEL=ggml_flash_attn_ext_f32_x2dot_base
fa x2dot       GAUDI_SPMU_FA_KERNEL=ggml_flash_attn_ext_f32_x2dot
echo "===== H249 X2DOT AB DONE"
