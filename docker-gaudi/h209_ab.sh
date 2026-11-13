#!/bin/bash
# h209 -- the q4_0 zp decode epilogue in the x2 f32 form.
#
# wright's syn_qmm.c (a peer Gaudi2 engine on the same tpc-clang 2.7.33) writes
# its per-group epilogue as v_f32_mul_x2_b / v_f32_mac_x2_b: one instruction
# scales 128 lanes by a scalar PAIR (one scalar per 64-lane half) and one MACs
# them. Our shipped body does the same arithmetic as four v_f32_mul_b +
# four v_f32_mac_b. The swap is exact -- no reassociation -- so the fixture
# spot-check must pass on both arms (no NOSCHECK).
#
# Built census (our tpc-clang, same source):   100 -> 98 cycle-words,
#   VPU 81 -> 78 (mul.f32 x2 x2 + mac.f32 x2 x2 replace 4 + 4; no repack movs)
# Card prediction: the inner loop is ~92.7 % of the body (h160), so ~2 % on the
# body is the honest expectation -- this arm is near the noise floor and is
# measured, not assumed.
#
#   zp_base    shipped int32+zp body (GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp)
#   epi_base   the probe source with EPI_X2=0 (the control: proves the probe
#              source reproduces the shipped body, so epi_x2's delta is the
#              epilogue and nothing else)
#   epi_x2     the probe source with EPI_X2=1 (the candidate)
#
# Run inside the device container with cwd = the build tree:
#   bash run_device.sh --build-dir ../build_gaudi -- ./h209_ab.sh
set -u
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/mnt/run_logs/gaudi
mkdir -p "$OUT" || exit 1

q4() {
    local label="$1"; shift
    local log="$OUT/h209_${label}.${REV}.log"
    echo "===== $label ====="
    env GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_STIM=q4x \
        GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 "$@" \
        ./gaudi-bringup spmu_probe > "$log" 2>&1
    local rc=$?
    grep -E "sweep +7 \||stimulus: kernel|spot-check|spot FAIL" "$log" | head -8
    echo "exit $rc (log $log)"
}

q4 zp_base   GAUDI_SPMU_Q4X_BODY=q4_0_zp
q4 epi_base  GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_epix2_base
q4 epi_x2    GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_epix2
echo "===== H209 EPI X2 AB DONE"
