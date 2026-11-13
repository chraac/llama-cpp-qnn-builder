#!/bin/bash
# h256 -- FA head_dim 256 V accumulator as one x2 pair per 128-lane V load.
#
# The shipped 256 body keeps four 64-lane accumulators and pays 8 VPU ops per
# row on them (4 mul + 4 mac). The candidate pairs the two halves of each
# 128-lane V load into one float128 and folds them with two x2 ops per row:
#   pv0 = v_f32_mul_x2_b(vv0, p, p); pv1 = v_f32_mul_x2_b(vv1, p, p)
#   acc01 = v_f32_mac_x2_b(acc01, alpha, alpha, pv0)
#   acc23 = v_f32_mac_x2_b(acc23, alpha, alpha, pv1)
# The shipped per-lane order (p*v formed before the MAC) is preserved, so the
# card check is expected to be bit-exact against the control. Static gate
# (card-free, chains2 ELF dump): .LBB0_24 212 -> <=210 cw, 0 VLM, VRF <= 40.
#
# CAUTION: the SPMU FA fixture defaults to GAUDI_FA_DK=64, which runs the 64
# single-chain/tile body -- not the code this change touches. Every arm below
# pins GAUDI_FA_DK=256 so the 256 body is the one measured.
#
#   chains2  ggml_flash_attn_ext_f32_chains2       (the deployed dispatch
#            default; the A/B control by ELF name)
#   accx2    ggml_flash_attn_ext_f32_chains2_accx2 (the candidate; the loader
#            strips "ggml_" and opens flash_attn_ext_f32_chains2_accx2_gaudi2.o)
#
#   bash docker-gaudi/run_device.sh --host <card-host> -- ./h256_ab.sh
#   (the container cwd is /mnt/build_gaudi; stage this script there first, the
#   same way every h*_probe/h*_ab arm is staged -- build_gaudi/ is not touched
#   by this file.)
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

fa() {
    local label="$1"; shift
    local log="$OUT/h256_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_STIM=fa GAUDI_FA_DK=256 GAUDI_FA_KV=4096 GAUDI_FA_NHK=8 \
        GAUDI_FA_GQA=1 GAUDI_FA_NT=1 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_WARMUP=3 \
        "$@" ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "fa stimulus: kernel=|fa (PASS|FAIL)\] sanity|\[SPMU\] event\[|\[SPMU\] wall|\[SPMU (PASS|FAIL)\]" \
        "$log" | head -10
    echo "exit $rc (log $log)"
}

# h256 (card phase): the numeric gate. The SPMU fa stimulus is a delivery /
# sanity check by construction (its own comment says rung_fattn_kv owns NMSE),
# so each arm also runs the fattn_kv rung at the SAME pinned shape with the
# same ELF named through its dispatch seam. verify is on (kv 4096 <= 16384)
# and the gate is NMSE < 5e-4 in double over every output element.
kv() {
    local label="$1"; shift
    local log="$OUT/h256_${label}_nmse.${REV}.log"
    echo "===== $label nmse ====="
    env GAUDI_FA_DK=256 GAUDI_FA_KV=4096 GAUDI_FA_NHK=8 \
        GAUDI_FA_GQA=1 GAUDI_FA_NT=1 GAUDI_FA_VERIFY=1 \
        "$@" ./gaudi-bringup fattn_kv > "$log" 2>&1
    local rc=$?
    grep -E "^\[FA KV\]|\[FA KV FAIL\]" "$log" | head -4
    echo "exit $rc (log $log)"
}

fa chains2 GAUDI_SPMU_FA_KERNEL=ggml_flash_attn_ext_f32_chains2
kv chains2 GGML_GAUDI_FA_KERNEL=ggml_flash_attn_ext_f32_chains2
fa accx2   GAUDI_SPMU_FA_KERNEL=ggml_flash_attn_ext_f32_chains2_accx2
kv accx2   GGML_GAUDI_FA_KERNEL=ggml_flash_attn_ext_f32_chains2_accx2
echo "===== H256 ACCX2 AB DONE"
