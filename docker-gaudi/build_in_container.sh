#!/bin/bash
# In-container build driver for the ggml-gaudi backend (HLTHUNK route).
# Mirrors docker/build_in_container.sh conventions, minus QNN/Hexagon/Android.
# The container is the canonical build env (design-notes §9): host backend +
# (later) TPC kernels via tpc-clang compile from this one image.

# ninja -j. Defaults to nproc, but a kernel-header change re-cross-compiles
# every TPC kernel and that burst OOM-kills the container (exit 137) on a
# many-core host, so BUILD_JOBS throttles it.
_cpu_count="${BUILD_JOBS:-$(nproc)}"

LOCAL_BUILD_DIR='/llama_cpp_build'
LOCAL_REPO_DIR='/mnt/llama_cpp_mount'

echo "LOCAL_BUILD_DIR: $LOCAL_BUILD_DIR"
echo "LOCAL_REPO_DIR: $LOCAL_REPO_DIR"
echo "BUILD_TYPE: $BUILD_TYPE"
echo "BUILD_TARGETS: $BUILD_TARGETS"
echo "GGML_GAUDI: $GGML_GAUDI"
echo "SHOULD_REBUILD: $SHOULD_REBUILD"
echo "CPU_COUNT: $_cpu_count"
echo "CMAKE_EXTRA_BUILD_OPTIONS: $CMAKE_EXTRA_BUILD_OPTIONS"

if [ ! -d "$LOCAL_REPO_DIR" ]; then
    echo "LOCAL_REPO_DIR '$LOCAL_REPO_DIR' does not exist"
    exit 1
fi

git config --global --add safe.directory "$LOCAL_REPO_DIR"
_repo_rev="$(git -C "$LOCAL_REPO_DIR" rev-parse --short HEAD)"
echo "compiling git revision: $_repo_rev"

if [ "${SHOULD_REBUILD:-0}" -eq 1 ]; then
    echo "Performing a clean rebuild"
    rm -rf "${LOCAL_BUILD_DIR}"
fi

mkdir -p "${LOCAL_BUILD_DIR}"
cd "${LOCAL_BUILD_DIR}"
set -e

_extra_options="$CMAKE_EXTRA_BUILD_OPTIONS"
# Portable CPU code: the artifacts built here run on the CARD HOST, not on the
# build machine. llama.cpp defaults GGML_NATIVE=ON (-march=native), so a build
# on one CPU can emit instructions the card host lacks — the card here is a
# Zen 4 Ryzen 5 7600 while the build box is a Zen 5 Ryzen 9 9950X with
# avx512_vp2intersect, and the first CPU-side Q8_0 reference MUL_MAT died with
# "trap invalid opcode ... in libggml-cpu.so". Keep the CPU backend generic.
_extra_options="${_extra_options} -DGGML_NATIVE=OFF"
# Skip the embedded Web UI: llama.cpp's LLAMA_USE_PREBUILT_UI defaults ON, which
# downloads dist.tar.gz from the ggml-org HF bucket, verifies it, gzips it and
# embeds 70 assets into llama-server on *every* configure — minutes of network
# time for something nothing in this repo's tests or benchmarks uses (they run
# llama-cli / llama-bench / test-backend-ops). GAUDI_UI=1 opts back in.
if [ "${GAUDI_UI:-0}" -eq 1 ]; then
    echo "Web UI: embedded (GAUDI_UI=1)"
else
    _extra_options="${_extra_options} -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF"
    echo "Web UI: skipped (GAUDI_UI=1 to embed it)"
fi
if [ "${GGML_GAUDI:-0}" -eq 1 ]; then
    echo "Enabling ggml-gaudi backend"
    _extra_options="${_extra_options} -DGGML_GAUDI=on"
    # the hlthunk test stub is not a dependency of any default target — build
    # it explicitly so it gets staged for the GAUDI* run-container tests
    BUILD_TARGETS="${BUILD_TARGETS} ggml-gaudi-stub"
    # H2: TPC kernels + sim gtests + CB golden-byte tests. GAUDI_KERNELS=0
    # skips the habanatools-dependent targets (plain backend/stub build).
    if [ "${GAUDI_KERNELS:-1}" -eq 1 ] && command -v tpc-clang >/dev/null 2>&1; then
        echo "Enabling gaudi kernels + sim/CB tests (GAUDI_KERNELS=1)"
        _extra_options="${_extra_options} -DGGML_GAUDI_KERNELS=on -DGGML_GAUDI_TESTS=on"
        # gemv_row/gemv_kdim are probe ELFs with no dependent target — build
        # them explicitly so they stage for gemv_probe on the card host
        BUILD_TARGETS="${BUILD_TARGETS} test-gaudi-cb test-gaudi-tpc-desc test-gaudi-q8-repack test-gaudi-arc-cmds test-gaudi-ecb-list test-gaudi-scal-stream test-gaudi-scal-init test-gaudi-scal-sync test-gaudi-shim-cs test-gaudi-host-map test-gaudi-session test-gaudi-launch-hlthunk gaudi-bringup ggml_gaudi_kernels_glue gemv_row-elf gemv_kdim-elf gemv_wsel-elf gemv_flat-elf gemv_lddump-elf gemv_stream-elf gemv_lanes-elf stream_load-elf stream_load_stride-elf stream_triad-elf gemv_q8_0_k14_xhoist-elf gemv_q8_0_k14_split-elf gemv_q8_0_k14_both-elf gemv_q8_0_splitk2-elf gemv_q8_0_splitk4-elf gemv_q8_0_splitk8-elf gemv_q8_0_splitk16-elf gemv_q8_0_lanes_splitk4-elf gemv_q8_0_lanes_splitk4_rolled-elf gemv_q8_0_lanes_splitk4_tok1-elf gemv_q8_0_lanes_splitk4_tok2-elf gemv_q8_0_lanes_splitk4_tok2_diet-elf gemv_q8_0_lanes_splitk4_tok2_adiet-elf gemv_q8_0_k2_u1-elf gemv_q8_0_k2_u2-elf gemv_q8_0_k2_u4-elf gemv_q8_0_k2_u8-elf gemv_q8_0_k2_u16-elf gemv_q8_0_k2_c2-elf gemv_q8_0_k2_c4-elf gemv_q8_0_k2_c8-elf gemv_q8_0_k2_noact-elf gemv_q8_0_k2_noact_c4-elf gemv_q8_0_k2_noact_c8-elf gemv_q8_0_k2_noact_u8-elf gemv_q8_0_k2_noact_u16-elf gemv_q8_0_k2_nowts-elf gemv_q8_0_k2_noact_nowts-elf gemv_q8_0_k2_nomac-elf gemv_q4_0_abl_wts-elf gemv_q4_0_abl_act-elf gemv_q4_0_abl_unp-elf gemv_q4_0_abl_mac-elf gemv_q4_0_abl_c2-elf gemv_q4_0_abl_c4-elf gemv_q4_0_abl_gone-elf gemv_f32_abl_wts-elf gemv_f32_abl_act-elf gemv_f32_abl_mac-elf gemv_mxfp4_abl_wts-elf gemv_mxfp4_abl_act-elf gemv_mxfp4_abl_idx-elf gemv_mxfp4_abl_lut-elf gemv_mxfp4_abl_mac-elf flash_attn_ext_f32_abl_kv-elf flash_attn_ext_f32_abl_red-elf flash_attn_ext_f32_abl_soft-elf gemv_q4_0_acc16c2-elf gemv_q4_0_acc16c2_u2-elf gemv_q4_0_acc16c2_u4-elf gemv_q4_0_acc16c2_u8-elf gemv_f32_abl_gone-elf gemv_q4_0_k2_pipe0-elf gemv_q4_0_k2_pipe1-elf gemv_q4_0_k2_pipe2-elf gemv_q4_0_k2_pipe4-elf gemv_mxfp4_lanes_tok4-elf gemv_mxfp4_tok1_uj16-elf gemv_mxfp4_tok2_uj4-elf gemv_mxfp4_tok4_uj2-elf gemv_q8_0_lanes_tok4-elf gemv_q8_0_tok4_uj2-elf gemv_q8_0_tok4_uj8-elf gemv_q8_0_tok2_uj4-elf gemv_q4_0_xhoist-elf gemv_q4_0_zp-elf gemv_q4_0_lanes_tok_zw4-elf gemv_q4_0_lanes_tok_zw4_csplit-elf gemv_q4_0_pdpd-elf gemv_q4_0_pf4-elf gemv_q4_0_lshr-elf gemv_q4_0_lanes_tok4-elf ld_probe-elf k35_probe-elf get_rows_f32-elf copy_f32-elf copy_packed_f32-elf concat_f32-elf shuffle_transpose_f32-elf gated_delta_net_f32-elf gated_delta_net_f32_uj8-elf gated_delta_net_f32_daddr-elf gated_delta_net_f32_rb4-elf gated_delta_net_f32_rb16-elf gdn_red_x2q-elf gdn_red_x2q_rb4-elf gdn_abl_load-elf gdn_abl_state-elf gdn_abl_attn-elf gdn_abl_reduce-elf gdn_abl_skeleton-elf gated_delta_net_f32_rb2-elf gated_delta_net_f32_rb1-elf gdn_red_x2q_rb2-elf gdn_red_x2q_rb1-elf gdn_block_f32-elf gemv_q6_k_lanes-elf gemv_q6_k_lanes_pre_k21-elf gemv_q6_k_lanes_hoist-elf gemv_q6_k_lanes_tok2-elf gemv_q6_k_tok4_uj4-elf gemv_q6_k_tok4_uj2-elf gemv_q6_k_tok4_uj8-elf gemv_q6_k_tok4_uj2_diet-elf gemv_q4_k_lanes-elf gemv_q4_k_lanes_tok4-elf gemv_q4_k_lanes_gu-elf gemv_q5_k_lanes_gu-elf gemv_q4_k_tok4_uj2-elf gemv_q4_k_tok2_uj4-elf gemv_q4_k_tok4_uj8-elf gemv_q4_k_tok2_uj2-elf gemv_q5_k_lanes-elf gemv_q5_k_lanes_tok4-elf gemv_q5_k_tok4_uj2-elf gemv_q5_k_tok2_uj4-elf gemv_q5_k_tok4_uj8-elf gemv_iq4_xs_lanes-elf gemv_iq4_xs_lanes_tok4-elf gemv_iq4_xs_tok2_uj4-elf quantize_q8_1s-elf gemv_q4_0_tok1_uj16-elf gemv_q4_0_tok2_uj16-elf gemv_q4_0_tok4_uj8-elf gemv_q4_0_tok2_uj4-elf gemv_bf16-elf gemv_f16-elf gemv_bf16a-elf gemv_f16a-elf gemm_f16_wide_tok-elf sim-gemm_f16_wide_tok cast_f32_to_bf16-elf cast_f32_to_f16-elf gemv_q8_0_lanes-elf gemv_q8_0_lanes_bc-elf gemv_q8_0_lanes_tok4_bc-elf sim-bc_probe gemv_q8_0_lanes_gu-elf gemv_q8_0_lanes_gu_hoist-elf gemv_q4_0_lanes_gu-elf gemv_q4_0_gu1-elf gemv_q4_0_lanes_guw-elf gemv_q4_0_lanes_gu4-elf gemv_q4_0_lanes_gu2-elf gemv_q4_0_lanes_gu1p-elf gemv_q4_0_lanes-elf gemv_mxfp4_lanes-elf mul_f32-elf add_bcast_f32-elf rms_norm_f32-elf rms_norm_f32_strided-elf swiglu_f32-elf scale_f32-elf unary_silu-elf unary_sigmoid-elf unary_softplus-elf quantize_q8_1-elf imac_probe-elf gemv_f32_r2-elf gemv_f32_r4-elf gemv_f32_r8-elf gemv_f32_r16-elf sim-add_f32 sim-gemv_f32 sim-gemv_bf16 sim-gemv_f16 sim-gemv_block_f32 sim-quantize_q8_1 sim-gemv_q4_0 sim-s4_probe sim-ld_probe sim-k35_probe sim-get_rows_f32 sim-copy_f32 sim-copy_packed_f32 sim-concat_f32 sim-shuffle_transpose_f32 sim-gated_delta_net_f32 sim-gated_delta_net_f32_uj8 sim-gemv_q8_0 sim-gemv_q8_0_lanes_bc sim-gemv_q8_0_lanes_tok4_bc sim-gemv_q6_k sim-gemv_q4_k sim-gemv_q5_k sim-gemv_iq4_xs sim-quantize_q8_1s sim-gemv_mxfp4 sim-gemv_q8_splitk sim-mul_f32 sim-rms_norm_f32 sim-swiglu_f32 sim-scale_f32 sim-unary_f32 sim-rope_f32 sim-set_rows_f16 sim-set_rows_f32 sim-shuf_probe sim-flash_attn_ext_f32 sim-x2_probe sim-unpack_probe sim-bf16_probe rope_f32-elf set_rows_f16-elf set_rows_f32-elf wait_so-elf wait_idx-elf wait_nop-elf signal-elf flash_attn_ext_f32-elf flash_attn_ext_f32_cephes-elf flash_attn_ext_f32_chains2-elf add_f32_tail-elf bf16_probe-elf s4_probe-elf unpack_probe-elf pad_probe-elf x2_zp_probe-elf shuf_probe-elf x2_probe-elf gemv_f32_tok2-elf gemv_f32_tok4-elf test-tpc-elf-extract gated_delta_net_f32_skel2-elf gated_delta_net_f32_noflush2-elf gated_delta_net_f32_abl2_load-elf gated_delta_net_f32_abl2_state-elf gated_delta_net_f32_abl2_attn-elf gated_delta_net_f32_abl2_reduce-elf gated_delta_net_f32_abl2_qk-elf gated_delta_net_f32_abl2_kq-elf gated_delta_net_f32_pipe-elf gated_delta_net_f32_abl2_pro-elf gated_delta_net_f32_cephes-elf gemv_q4_0_acc16c2zp_u8-elf gemv_q4_0_acc16c2zp_u4-elf gemv_q4_0_acc16c2zp_u8_abl_mac-elf gemv_q4_0_acc16c2zp_u8_abl_skel-elf gemv_q4_0_epix2-elf gemv_q4_0_epix2_base-elf gemv_q4_0_u4cvt-elf gemv_q4_0_u4cvt_base-elf gemv_q4_0_blk128shuf-elf gemv_q4_0_blk128c4-elf flash_attn_ext_f32_maskscalar-elf flash_attn_ext_f32_maskscalar_base-elf gemv_q4_k_u4cvt-elf gemv_q4_k_u4cvt_base-elf gemv_q4_k_u4cvt_epix2-elf gemv_q4_k_epix2-elf gemv_q4_k_lanes_gu_u4cvt-elf gemv_q4_k_lanes_gu_u4cvt_base-elf gemv_q4_k_lanes_gu_u4cvt_epix2-elf gemv_q4_k_lanes_gu_epix2-elf flash_attn_ext_f32_x2dot-elf flash_attn_ext_f32_x2dot_base-elf flash_attn_ext_f32_chains2_accx2-elf i8_pack_blk128-elf quantize_q8_1_pack-elf quantize_q8_1_pack_base-elf gemv_q4_0_lanes_tok_blk128probe-elf copy_packed_f32_sqz0probe-elf add_f32-elf"
    else
        echo "gaudi kernels disabled (GAUDI_KERNELS=${GAUDI_KERNELS:-1}, tpc-clang: $(command -v tpc-clang || echo missing))"
    fi
else
    echo "ggml-gaudi backend disabled (toolchain/CPU smoke build)"
fi

# h312: ASAN sim gate. Two halves, both fail-closed:
#   (a) every registered sim binary under ASAN exits 0;
#   (b) a whole-index-space partial-store call MUST abort with the h306 trace.
# The ggml subtree has its OWN sanitizer option — LLAMA_SANITIZE_ADDRESS alone
# does not reach kernels/tests — so both defines are required here, and each
# binary is checked for libasan before it runs: a green run without the
# instrumentation would be vacuous. Only the sim targets are built; the gate
# exits after its two halves (no card artifacts are staged).
if [ "${GAUDI_ASAN_SIMS:-0}" -eq 1 ]; then
    echo "h312: ASAN sim gate (LLAMA_SANITIZE_ADDRESS + GGML_SANITIZE_ADDRESS)"
    _extra_options="${_extra_options} -DLLAMA_SANITIZE_ADDRESS=ON -DGGML_SANITIZE_ADDRESS=ON"
    # every sim-${t} from kernels/CMakeLists.txt's sim foreach, INCLUDING
    # copy_packed_f32 (the one sim the normal CI loop never runs).
    _asan_sims='add_f32 mul_f32 scale_f32 rms_norm_f32 swiglu_f32 rope_f32 set_rows_f16 set_rows_f32 shuf_probe x2_probe bc_probe unpack_probe bf16_probe s4_probe ld_probe k35_probe get_rows_f32 copy_f32 copy_packed_f32 concat_f32 shuffle_transpose_f32 gated_delta_net_f32 gated_delta_net_f32_uj8 flash_attn_ext_f32 gemv_f32 gemv_bf16 gemv_f16 gemv_block_f32 quantize_q8_1 quantize_q8_1s gemv_q4_0 gemv_q8_0 gemv_q8_0_lanes_bc gemv_q8_0_lanes_tok4_bc gemv_mxfp4 gemv_q6_k gemv_q4_k gemv_q5_k gemv_iq4_xs gemv_q8_splitk unary_f32 gemm_f16_wide_tok'
    _asan_targets='ggml_gaudi_kernels_glue'
    for _s in ${_asan_sims}; do
        _asan_targets="${_asan_targets} sim-${_s}"
    done
    BUILD_TARGETS="${_asan_targets}"
fi

cmake -S "${LOCAL_REPO_DIR}" -B "${LOCAL_BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    ${_extra_options}

# Force the gaudi backend to recompile every build. Two ways a source edit can
# silently miss the binary, and neither is visible in the artifact: ninja can
# decide a freshly written source is "up to date" (container/host clock skew),
# and ccache can return an object built from older preprocessed input. Both
# leave libggml-gaudi.so identical to a stale build, so a content gate cannot
# detect them -- the "my patch did nothing" afternoons of 2026-10-30. ~20-40
# translation units, tens of seconds; everything else stays incremental.
if [ -d "${LOCAL_BUILD_DIR}/ggml/src/ggml-gaudi" ]; then
    find "${LOCAL_BUILD_DIR}/ggml/src/ggml-gaudi" -name '*.o' -delete
fi

cmake --build "${LOCAL_BUILD_DIR}" --target ${BUILD_TARGETS} -- -j"$_cpu_count"

# h312: run the two halves of the ASAN sim gate (configured above). Exits here:
# the normal gtest loop and artifact staging below expect card targets this
# build does not produce.
if [ "${GAUDI_ASAN_SIMS:-0}" -eq 1 ]; then
    mkdir -p "$OUTPUT_DIR/logs"
    echo "$_repo_rev" > "$OUTPUT_DIR/build_rev.txt"
    echo "h312: cmake options: ${_extra_options}"
    # h322: the expected-red set. h315 measured exactly these nine red at
    # SIM_ACT_SLACK=0; h319 showed the red is a sim-fidelity gap (the device
    # rounds every allocation to 768 MiB, so the 255-B activation-tail
    # over-read lands inside the allocation), not a device defect. The gate is
    # honest only while the set is EXACT, so the verdict is "the observed red
    # set must EQUAL the expected set". Derived name-for-name from the
    # run_logs/gaudi/asan/h315_slack0/ artifact (the nine asan-sim-*.log files
    # carrying "AddressSanitizer"); never add a name to silence a new red.
    _asan_expected_red='gemm_f16_wide_tok gemv_iq4_xs gemv_mxfp4 gemv_q4_0 gemv_q4_k gemv_q5_k gemv_q6_k gemv_q8_0 gemv_q8_splitk'
    _asan_failed=0
    _asan_green=0
    _asan_red_observed=''
    for _s in ${_asan_sims}; do
        _t="sim-${_s}"
        if [ ! -f "./bin/$_t" ]; then
            echo "h312: ./bin/$_t missing — build incomplete"
            _asan_failed=1
            continue
        fi
        # engagement proof: without libasan the run proves nothing
        _asan_lib=$(ldd "./bin/$_t" 2>/dev/null | grep -o 'libasan\.so[^ ]*' | head -1)
        if [ -z "$_asan_lib" ]; then
            echo "h312: ./bin/$_t is NOT ASAN-instrumented (no libasan) — gate is vacuous"
            _asan_failed=1
            continue
        fi
        echo "=== asan gtest: $_t ($_asan_lib) ==="
        if ASAN_OPTIONS=detect_leaks=0 "./bin/$_t" > "$OUTPUT_DIR/logs/asan-$_t.log" 2>&1; then
            _asan_green=$((_asan_green + 1))
            tail -n 3 "$OUTPUT_DIR/logs/asan-$_t.log"
        else
            case " ${_asan_expected_red} " in
                *" $_s "*)
                    # expected red: keep the log as evidence, do not fail here
                    echo "h322: asan gtest $_t RED (expected) — $(grep -m1 'ERROR: AddressSanitizer' "$OUTPUT_DIR/logs/asan-$_t.log" || echo 'no AddressSanitizer line')"
                    _asan_red_observed="${_asan_red_observed} ${_s}"
                    ;;
                *)
                    # a red outside the set is a new defect: the set is exact
                    cat "$OUTPUT_DIR/logs/asan-$_t.log"
                    echo "h322: asan gtest $_t FAILED — unexpected red (not in the expected-red set)"
                    _asan_failed=1
                    ;;
            esac
        fi
    done

    # h322: every expected name must actually have gone red. A name that is now
    # green (or never ran) means the expected set no longer describes the tree;
    # that is a failure, not a silently narrower gate.
    _asan_red_missing=''
    for _s in ${_asan_expected_red}; do
        case " ${_asan_red_observed} " in
            *" $_s "*) ;;
            *) _asan_red_missing="${_asan_red_missing} ${_s}" ;;
        esac
    done
    if [ -n "$_asan_red_missing" ]; then
        echo "h322: expected red not observed:${_asan_red_missing} — the expected set no longer matches the build"
        _asan_failed=1
    fi
    _asan_red_count=$(echo ${_asan_red_observed} | wc -w)
    echo "h322: asan sims: ${_asan_green} green, ${_asan_red_count} expected red (${_asan_expected_red})"

    # (b) negative half: the DISABLED_ documentation case in the existing
    # sim-copy_packed_f32 binary must abort with the h306 trace. A filter that
    # matches nothing exits 0, so rc=0 is rejected explicitly.
    _neg_log="$OUTPUT_DIR/logs/asan-negative.log"
    set +e
    ASAN_OPTIONS=detect_leaks=0 ./bin/sim-copy_packed_f32 \
        --gtest_also_run_disabled_tests \
        --gtest_filter='CopyPackedF32Gaudi2.DISABLED_WholeIndexSpaceOverrun' \
        > "$_neg_log" 2>&1
    _neg_rc=$?
    set -e
    _neg_ok=1
    if [ "$_neg_rc" -eq 0 ]; then
        echo "h312: negative case exited 0 (overrun no longer reproduces, or the filter matched nothing)"
        _neg_ok=0
    fi
    grep -q 'RUN      ] CopyPackedF32Gaudi2.DISABLED_WholeIndexSpaceOverrun' "$_neg_log" \
        || { echo "h312: negative case did not run (filter matched nothing)"; _neg_ok=0; }
    grep -q 'ERROR: AddressSanitizer: heap-buffer-overflow' "$_neg_log" \
        || { echo "h312: no ASAN heap-buffer-overflow"; _neg_ok=0; }
    grep -q 'WRITE of size 192' "$_neg_log" \
        || { echo "h312: no WRITE of size 192"; _neg_ok=0; }
    grep -q 'StoreSlotGen4' "$_neg_log" \
        || { echo "h312: no StoreSlotGen4 frame"; _neg_ok=0; }
    grep -q '576-byte region' "$_neg_log" \
        || { echo "h312: no 576-byte region"; _neg_ok=0; }
    [ "$_neg_ok" -eq 1 ] || _asan_failed=1
    echo "h312: negative case rc=$_neg_rc (expected 1); trace checks $( [ "$_neg_ok" -eq 1 ] && echo PASS || echo FAIL )"

    chmod -R u+rw "$OUTPUT_DIR/logs" 2>/dev/null || true
    if [ "$_asan_failed" -ne 0 ]; then
        echo "h312: ASAN sim gate FAILED — see $OUTPUT_DIR/logs/"
        exit 1
    fi
    echo "h322: ASAN sim gate GREEN (${_asan_green} green, ${_asan_red_count} expected red; overrun reproduced)"
    exit 0
fi

# h93: run the kernel gate selftests under ctest. The build dir is
# container-local and only artifacts are copied out, so a ctest entry in the
# kernels subdirectory is unreachable from the host; run it here when asked.
# Scoped to the script-only gate tests: the word/byte budget gates re-derive
# from the built artifacts, while the top-level suite expects a fully
# configured tree. h294 adds word_count_gate (registered at h280 but never run
# here) and ecb_bytes_gate; a gate missing from this regex is vacuous in CI.
#
# h303: --no-tests=error makes a regex that matches NOTHING a failure. Without
# it ctest exits 0 ("No tests were found!!!"), so a configure where Python3 is
# absent (elf/fd/ecb unregistered) passed CI while running zero gates. This
# flag is CMake 3.20+; the build image is CMake 3.28 (ubuntu:24.04).
if [ "${GAUDI_CTEST:-0}" -eq 1 ]; then
    echo "h93: running the kernel gate selftests under ctest"
    # h354: capture the block verbatim for the round log, and keep its exit
    # status (a pipe alone would test tee, not ctest).
    mkdir -p "$OUTPUT_DIR/logs"
    ctest --test-dir "${LOCAL_BUILD_DIR}/ggml/src/ggml-gaudi/kernels" \
          --no-tests=error \
          -R "vlm_gate_selftest|spill_gate_selftest|elf_manifest_drift|fd_globals_gate|word_count_gate|ecb_bytes_gate" --output-on-failure \
          2>&1 | tee "$OUTPUT_DIR/logs/h354-ctest.log"
    _ctest_rc=${PIPESTATUS[0]}
    if [ "$_ctest_rc" -ne 0 ]; then
        echo "h354: ctest block FAILED (rc=$_ctest_rc)"
        exit 1
    fi
fi

# Copy the output files to the output directory
chmod -R u+rw "$OUTPUT_DIR"

# revision attribution for the run-container's commit-named logs (run container
# does not mount the repo — this file is the source of truth)
echo "$_repo_rev" > "$OUTPUT_DIR/build_rev.txt"

# A narrow --targets list is legitimate (a probe build may want only
# llama-bench); an unconditional rsync of a binary that was not built aborts
# the whole copy-out with rsync's code 23 and leaves the previous artifacts in
# place, which looks like a successful build.
if [ -f ./bin/llama-cli ]; then
    rsync -avc ./bin/llama-cli "$OUTPUT_DIR"
fi
if [ -f ./bin/test-backend-ops ]; then
    rsync -avc ./bin/test-backend-ops "$OUTPUT_DIR"
fi
# N3: e2e benchmark binary (llama-bench) ships with the artifacts too
if [ -f ./bin/llama-bench ]; then
    rsync -avc ./bin/llama-bench "$OUTPUT_DIR"
    chmod +x "$OUTPUT_DIR/llama-bench" 2>/dev/null || true
fi
# h110: the CPU quantizer ships too, so a Q5_K_M (or any) e2e vehicle can be
# produced on the card host without a second build tree. Not a default target;
# build it with --targets "llama-quantize".
if [ -f ./bin/llama-quantize ]; then
    rsync -avc ./bin/llama-quantize "$OUTPUT_DIR"
    chmod +x "$OUTPUT_DIR/llama-quantize" 2>/dev/null || true
fi
# H3: the bring-up ladder ships with the artifacts (run_device.sh runs it on
# the card host); built only when the kernels gate is on
if [ -f ./bin/gaudi-bringup ]; then
    rsync -avc ./bin/gaudi-bringup "$OUTPUT_DIR"
    chmod +x "$OUTPUT_DIR/gaudi-bringup" 2>/dev/null || true
fi
# bind mounts (Docker Desktop/Windows) can drop the executable bit — force it back
chmod +x "$OUTPUT_DIR/llama-cli" "$OUTPUT_DIR/test-backend-ops" 2>/dev/null || true
# shared ggml/llama libs (versioned files + symlinks; -L dereferences so no
# dangling links land on the Windows bind mount) — newer llama.cpp puts them in
# bin/, older in ggml/src/, so try both.
#
# --checksum, not the default size+mtime: the container clock and the host
# clock disagree by a few seconds, and rsync -a then decides a freshly linked
# library is "up to date". That silently left a stale libggml-gaudi.so in the
# output dir while the .o had been rebuilt (2026-10-30) -- every card run was
# measuring an older backend than the source. Content decides now.
for _lib_dir in ./bin ./ggml/src; do
    if ls "${_lib_dir}"/libggml*.so* >/dev/null 2>&1; then
        rsync -avcL "${_lib_dir}"/libggml*.so* "$OUTPUT_DIR"
    fi
    if ls "${_lib_dir}"/libllama*.so* >/dev/null 2>&1; then
        rsync -avcL "${_lib_dir}"/libllama*.so* "$OUTPUT_DIR"
    fi
    # llama-cli links libmtmd since the multimodal split; without it the staged
    # binary dies at startup ("libmtmd.so.0: cannot open shared object file")
    if ls "${_lib_dir}"/libmtmd*.so* >/dev/null 2>&1; then
        rsync -avcL "${_lib_dir}"/libmtmd*.so* "$OUTPUT_DIR"
    fi
done

# Gate the stage on content, not on rsync's opinion: a stale gaudi backend in
# the output dir invalidates every measurement made through it, and it looks
# exactly like a code change that "did nothing".
for _lib in libggml-gaudi.so libggml-base.so; do
    if [ -f "./bin/$_lib" ] && ! cmp -s "./bin/$_lib" "$OUTPUT_DIR/$_lib"; then
        echo "FATAL: $_lib in $OUTPUT_DIR does not match the freshly linked one" >&2
        exit 1
    fi
done

# H2 stage: kernels artifacts + run every gaudi gtest in-container; a failing
# test fails the build. GAUDI_CB_GOLDEN_OUT (regen mode) maps to the output dir
# so regeneration never touches the read-only source mount.
if [ "${GGML_GAUDI:-0}" -eq 1 ] && [ "${GAUDI_KERNELS:-1}" -eq 1 ] && [ -d ./ggml/src/ggml-gaudi/kernels ]; then
    _kernels_dir="./ggml/src/ggml-gaudi/kernels"
    mkdir -p "$OUTPUT_DIR/kernels" "$OUTPUT_DIR/logs"
    rsync -avcL "${_kernels_dir}"/*_gaudi2.o "$OUTPUT_DIR/kernels/" 2>/dev/null || true
    rsync -avcL "${_kernels_dir}"/*.tpcasm "$OUTPUT_DIR/kernels/" 2>/dev/null || true
    # h39: the captured tpc-clang output. The LUT-cache overflow warning is the
    # only signal for that failure class, and the card probe reads it from here.
    rsync -avcL "${_kernels_dir}"/*.compile.txt "$OUTPUT_DIR/kernels/" 2>/dev/null || true
    # h90: tpc-clang's own register/spill report, one per kernel object
    rsync -avcL "${_kernels_dir}"/*.spill.txt "$OUTPUT_DIR/kernels/" 2>/dev/null || true
    if ls "${_kernels_dir}"/libggml_gaudi_kernels_glue.so* >/dev/null 2>&1; then
        rsync -avL "${_kernels_dir}"/libggml_gaudi_kernels_glue.so* "$OUTPUT_DIR/kernels/"
    fi
    if ls ./bin/libggml_gaudi_kernels_glue.so* >/dev/null 2>&1; then
        rsync -avL ./bin/libggml_gaudi_kernels_glue.so* "$OUTPUT_DIR/kernels/"
    fi

    # regen mode (intentional emitter change): GAUDI_CB_GOLDEN_REGEN=1 makes
    # test-gaudi-cb write the vectors to the output dir instead of comparing
    # — copy them over the repo's tests/cb_golden/ on the host and commit
    if [ "${GAUDI_CB_GOLDEN_REGEN:-0}" -eq 1 ]; then
        export GAUDI_CB_GOLDEN_OUT="$OUTPUT_DIR/logs/cb_golden_regen"
        mkdir -p "$GAUDI_CB_GOLDEN_OUT"
        echo "CB golden REGEN mode: vectors land in $GAUDI_CB_GOLDEN_OUT"
    fi
    _gtest_failed=0
    for _t in test-gaudi-cb test-gaudi-tpc-desc test-gaudi-q8-repack test-gaudi-arc-cmds test-gaudi-ecb-list test-gaudi-scal-stream test-gaudi-scal-init test-gaudi-scal-sync test-gaudi-shim-cs test-gaudi-host-map test-gaudi-session test-gaudi-launch-hlthunk test-tpc-elf-extract sim-add_f32 sim-gemv_f32 sim-gemv_bf16 sim-gemv_f16 sim-gemv_block_f32 sim-quantize_q8_1 sim-gemv_q4_0 sim-s4_probe sim-ld_probe sim-k35_probe sim-get_rows_f32 sim-copy_f32 sim-concat_f32 sim-shuffle_transpose_f32 sim-gated_delta_net_f32 sim-gated_delta_net_f32_uj8 sim-gemv_q8_0 sim-gemv_q8_0_lanes_bc sim-gemv_q8_0_lanes_tok4_bc sim-gemv_q6_k sim-gemv_q4_k sim-gemv_q5_k sim-gemv_iq4_xs sim-quantize_q8_1s sim-gemv_mxfp4 sim-gemv_q8_splitk sim-mul_f32 sim-rms_norm_f32 sim-swiglu_f32 sim-scale_f32 sim-unary_f32 sim-rope_f32 sim-set_rows_f16 sim-set_rows_f32 sim-shuf_probe sim-flash_attn_ext_f32 sim-x2_probe sim-bc_probe sim-unpack_probe sim-bf16_probe sim-gemm_f16_wide_tok; do
        if [ ! -f "./bin/$_t" ]; then
            echo "gtest binary ./bin/$_t missing — build incomplete"
            _gtest_failed=1
            continue
        fi
        # ./bin is container-local (no bind-mount exec-bit issue); the sim
        # tests find libggml_gaudi_kernels_glue.so + habanatools libs beside
        # them / via LD_LIBRARY_PATH. NOTE: run to a log file and cat it —
        # `if ! bin | tee log` would test tee's exit status, silently
        # passing failing gtests.
        echo "=== gtest: $_t ==="
        if "./bin/$_t" > "$OUTPUT_DIR/logs/$_t.log" 2>&1; then
            tail -n 3 "$OUTPUT_DIR/logs/$_t.log"
        else
            cat "$OUTPUT_DIR/logs/$_t.log"
            echo "gtest $_t FAILED"
            _gtest_failed=1
        fi
    done
    if [ "$_gtest_failed" -ne 0 ]; then
        echo "gaudi gtests failed — see $OUTPUT_DIR/logs/"
        exit 1
    fi
    echo "gaudi gtests all green (logs in $OUTPUT_DIR/logs/)"

    # h354: the seventeen new vlm_pair targets are dependencies of these ELF
    # targets (BUILD_TARGETS), so the build above ran each gate; the .vlm-ok
    # marker is the per-target pass line. Record it in the round log.
    echo "=== h354: the seventeen new vlm_pair gate targets ==="
    _vlm_failed=0
    _vlm_log="$OUTPUT_DIR/logs/h354-vlm-gates.log"
    : > "$_vlm_log"
    for _n in add_f32 add_bcast_f32 mul_f32 swiglu_f32 rms_norm_f32 scale_f32 rope_f32 \
              get_rows_f32 copy_f32 set_rows_f16 set_rows_f32 quantize_q8_1 quantize_q8_1s \
              quantize_q8_1_pack gemv_q4_0_blk128shuf gemv_f16 gemv_bf16; do
        if [ -f "$_kernels_dir/${_n}_gaudi2.vlm-ok" ]; then
            echo "h354: PASS ${_n}_vlm_check -> $_kernels_dir/${_n}_gaudi2.vlm-ok" | tee -a "$_vlm_log"
        else
            echo "h354: FAIL ${_n}_vlm_check -> no .vlm-ok" | tee -a "$_vlm_log"
            _vlm_failed=1
        fi
    done
    if [ "$_vlm_failed" -ne 0 ]; then
        echo "h354: a new vlm_pair gate target did not pass"
        exit 1
    fi

    # ------------------------------------------------------------------
    # h354: the stub guard. A handled kernel name must CPU-compute through the
    # mock (no "no CPU compute" warning) and an unknown canary must warn and
    # fail. The fourteen names h353's audit found without a mock handler are
    # driven by a DIRECT descriptor dispatch through create_launcher(AUTO),
    # whose mock is reachable because GGML_GAUDI_FAKE is set (the same
    # permitted proof h350 used for the packed copy). Every arm compares its
    # output against a CPU reference here, so a handler that only returns 0
    # FAILS: mismatches must be 0/N.
    # ------------------------------------------------------------------
    _srcdir="$LOCAL_REPO_DIR"
    _gaudi_libdir="$PWD/bin"
    if [ ! -f "$_gaudi_libdir/libggml-gaudi.so" ]; then
        _gaudi_libdir="$PWD/ggml/src"
    fi
    if [ -f "$_gaudi_libdir/libggml-gaudi.so" ]; then
        mkdir -p "$OUTPUT_DIR/logs"
        cat > /tmp/h354_stub_guard.cpp <<'H354_GUARD_EOF'
// h354 stub guard: direct launch-descriptor dispatch through the mock launcher.
#include "gaudi-launch.h"
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using ggml::gaudi::gaudi_launch_desc;
using ggml::gaudi::gaudi_tensor_view;

static ggml::gaudi::launcher * L = nullptr;

static gaudi_tensor_view tv(void * p, uint32_t d0, uint32_t d1, uint32_t es) {
    gaudi_tensor_view v = {};
    v.device_addr      = (uint64_t) p;
    v.dims[0]          = d0;
    v.dims[1]          = d1;
    v.element_size     = es;
    return v;
}
static gaudi_launch_desc mk(const char * n) {
    gaudi_launch_desc d = {};
    d.kernel_name       = n;
    return d;
}
struct R {
    int    rc;
    size_t bad;
    size_t n;
};
static void report(const char * name, const char * shape, const R & r) {
    printf("[H354 GUARD] kernel=%s %s compute_rc=%d mismatches=%zu/%zu -> %s\n", name, shape, r.rc, r.bad, r.n,
           (r.rc == 0 && r.bad == 0) ? "PASS" : "FAIL");
}
static bool fneq(float a, float b) { return memcmp(&a, &b, sizeof(float)) != 0; }

// --- 1. ggml_add_bcast_f32 ------------------------------------------------
static R g_add_bcast() {
    const uint32_t k = 8, rows = 3;
    std::vector<float> a(k * rows), b(k), o(k * rows, -999.0f);
    for (uint32_t i = 0; i < k * rows; i++) a[i] = (float) ((int) (i % 11) - 5) * 0.25f;
    for (uint32_t i = 0; i < k; i++) b[i] = (float) ((int) (i % 7) - 3) * 0.5f;
    auto d = mk("ggml_add_bcast_f32");
    d.index_space[0] = rows;
    d.tensors[0] = tv(a.data(), k, rows, 4);
    d.tensors[1] = tv(b.data(), k, 0, 4);
    d.tensors[2] = tv(o.data(), k, rows, 4);
    d.n_inputs = 2; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t i = 0; i < k; i++)
            if (fneq(o[r * k + i], a[r * k + i] + b[i])) bad++;
    R res{rc, bad, (size_t) k * rows};
    report(d.kernel_name, "K=8 rows=3", res);
    return res;
}

// --- 2. ggml_quantize_q8_1_pack -------------------------------------------
static R g_quant_pack() {
    const uint32_t k = 64, nb = k / 32;
    std::vector<float> x(k);
    for (uint32_t i = 0; i < k; i++) x[i] = std::sin((float) i * 0.7f) * 3.0f + (float) (i % 5) - 2.0f;
    std::vector<int8_t> q(k, 0);
    std::vector<float>  xd(nb, 0.0f);
    std::vector<uint8_t> pl((size_t) nb * 1024, 0xAA);
    auto d = mk("ggml_quantize_q8_1_pack");
    d.index_space[0] = (nb + 7) / 8; d.index_space[1] = 1;
    d.tensors[0] = tv(x.data(), k, 0, 4);
    d.tensors[1] = tv(q.data(), k, 0, 1);
    d.tensors[2] = tv(xd.data(), nb, 0, 4);
    d.tensors[3] = tv(pl.data(), nb * 1024, 0, 1);
    d.n_inputs = 1; d.n_outputs = 3;
    const int rc = L->launch(d);
    std::vector<int8_t> qr(k, 0);
    std::vector<float>  dr(nb, 0.0f);
    size_t bad = 0;
    for (uint32_t b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float scale = amax / 63.0f;
        const float id    = amax != 0.0f ? 1.0f / scale : 0.0f;
        for (uint32_t i = 0; i < 32; i++) {
            float v = x[b * 32 + i] * id;
            v = v > 63.0f ? 63.0f : (v < -63.0f ? -63.0f : v);
            qr[b * 32 + i] = (int8_t) roundf(v);
        }
        dr[b] = scale;
    }
    for (uint32_t i = 0; i < k; i++) if (q[i] != qr[i]) bad++;
    for (uint32_t b = 0; b < nb; b++) if (fneq(xd[b], dr[b])) bad++;
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t j = 0; j < 4; j++)
            for (uint32_t l = 0; l < 256; l++)
                if (pl[(size_t) b * 1024 + j * 256 + l] != (uint8_t) qr[b * 32 + 8 * j + (l & 7)]) bad++;
    R res{rc, bad, (size_t) k + nb + (size_t) nb * 1024};
    report(d.kernel_name, "K=64 nb=2", res);
    return res;
}

// --- 3. ggml_gemv_q4_0_blk128shuf -----------------------------------------
static R g_blk128() {
    const uint32_t k = 64, nb = k / 32, n = 8, n_pad = 512;
    // activation codes
    std::vector<int8_t> xq(k);
    for (uint32_t i = 0; i < k; i++) xq[i] = (int8_t) ((int) (i % 63) - 31);
    std::vector<float> xd(nb, 1.0f);
    xd[0] = 0.5f; xd[1] = 2.0f;
    // packed activation plane: byte l of vector j = code 8j+(l&7)
    std::vector<uint8_t> pl((size_t) nb * 1024, 0);
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t j = 0; j < 4; j++)
            for (uint32_t l = 0; l < 256; l++)
                pl[(size_t) b * 1024 + j * 256 + l] = (uint8_t) xq[b * 32 + 8 * j + (l & 7)];
    // weight codes and the 512-row-item plane; w_d = 1.0 (f16 0x3C00)
    const uint32_t nw = n_pad * (k / 2);
    std::vector<uint8_t>  wq(nw, 0);
    std::vector<uint16_t> wd((size_t) n_pad * nb, 0x3C00);
    std::vector<uint8_t> codes((size_t) n * k, 0);
    for (uint32_t row = 0; row < n; row++)
        for (uint32_t e = 0; e < k; e++) codes[(size_t) row * k + e] = (uint8_t) ((row * 7 + e * 3 + 1) & 0x0F);
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t item = row / 512, loc = row % 512, bi = loc / 128, r = loc % 128;
        for (uint32_t b = 0; b < nb; b++) {
            const size_t base = (size_t) item * (nb * 8192) + (size_t) b * 8192 + (size_t) bi * 2048;
            for (uint32_t cc = 0; cc < 8; cc++) {
                const size_t off = base + (size_t) cc * 256 + 2 * r;
                wq[off]     = (uint8_t) (codes[(size_t) row * k + 4 * cc] | (codes[(size_t) row * k + 4 * cc + 1] << 4));
                wq[off + 1] = (uint8_t) (codes[(size_t) row * k + 4 * cc + 2] |
                                         (codes[(size_t) row * k + 4 * cc + 3] << 4));
            }
        }
    }
    std::vector<float> o(n, -999.0f);
    auto d = mk("ggml_gemv_q4_0_blk128shuf");
    d.index_space[0] = n_pad / 512; d.index_space[1] = 1;
    d.tensors[0] = tv(pl.data(), nb * 1024, 0, 1);
    d.tensors[1] = tv(xd.data(), nb, 0, 4);
    d.tensors[2] = tv(wq.data(), nw, 0, 1);
    d.tensors[3] = tv(wd.data(), n_pad, nb, 2);
    d.tensors[4] = tv(o.data(), n, 0, 4);
    d.n_inputs = 4; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t row = 0; row < n; row++) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (uint32_t e = 0; e < 32; e++)
                isum += ((int) codes[(size_t) row * k + b * 32 + e] - 8) * (int) xq[b * 32 + e];
            acc += (float) isum * 1.0f * xd[b];
        }
        if (fneq(o[row], acc)) bad++;
    }
    R res{rc, bad, n};
    report(d.kernel_name, "K=64 n=8 n_pad=512", res);
    return res;
}

// --- 4. ggml_gemv_q4_0_lanes_tok_zw4_csplit -------------------------------
// natural Q4_0 repack plane, shared by the csplit single body and the pair.
static void build_q4_natural(uint32_t k, uint32_t n, uint32_t n_pad, uint32_t salt, std::vector<uint8_t> & wq,
                             std::vector<uint16_t> & wd, std::vector<uint8_t> & code) {
    const uint32_t nb = k / 32;
    wq.assign((size_t) n_pad * (k / 2), 0);
    wd.assign((size_t) n_pad * nb, 0x3C00);  // 1.0
    code.assign((size_t) n * k, 0);
    for (uint32_t row = 0; row < n; row++)
        for (uint32_t e = 0; e < k; e++) code[(size_t) row * k + e] = (uint8_t) ((row * 7 + e * 3 + salt) & 0x0F);
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256, loc = row % 256;
        const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
        for (uint32_t b = 0; b < nb; b++)
            for (uint32_t j = 0; j < 16; j++)
                wq[(size_t) (b * 16 + j) * n_pad + pos] = (uint8_t) (code[(size_t) row * k + b * 32 + j] |
                                                                     (code[(size_t) row * k + b * 32 + j + 16] << 4));
    }
}
static float dot_q4_natural(const uint8_t * code, const int8_t * xq, const float * xd, uint32_t k, uint32_t row,
                            uint32_t c) {
    const uint32_t nb = k / 32;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        int32_t isum = 0;
        for (uint32_t e = 0; e < 32; e++)
            isum += ((int) code[(size_t) row * k + b * 32 + e] - 8) * (int) xq[c * k + b * 32 + e];
        acc += (float) isum * 1.0f * xd[c * nb + b];
    }
    return acc;
}
static R g_csplit() {
    const uint32_t k = 64, n = 4, n_tok = 4, n_pad = 256;
    const uint32_t nb = k / 32;
    std::vector<uint8_t>  wq;
    std::vector<uint16_t> wd;
    std::vector<uint8_t>  code;
    build_q4_natural(k, n, n_pad, 1, wq, wd, code);
    std::vector<int8_t> xq(k * n_tok);
    std::vector<float>  xd(nb * n_tok);
    for (uint32_t c = 0; c < n_tok; c++) {
        for (uint32_t i = 0; i < k; i++) xq[c * k + i] = (int8_t) ((int) ((i * 3 + c) % 63) - 31);
        for (uint32_t b = 0; b < nb; b++) xd[c * nb + b] = 0.5f + 0.25f * (float) (b + c);
    }
    std::vector<float> o(n * n_tok, -999.0f);
    auto d = mk("ggml_gemv_q4_0_lanes_tok_zw4_csplit");
    d.index_space[0] = (n / 8) * ((n_tok + 3) / 4); d.index_space[1] = 1;
    d.tensors[0] = tv(xq.data(), k, n_tok, 1);
    d.tensors[1] = tv(xd.data(), nb, n_tok, 4);
    d.tensors[2] = tv(wq.data(), (uint32_t) wq.size(), 0, 1);
    d.tensors[3] = tv(wd.data(), n_pad, nb, 2);
    d.tensors[4] = tv(o.data(), n, n_tok, 4);
    d.n_inputs = 4; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t c = 0; c < n_tok; c++)
        for (uint32_t row = 0; row < n; row++)
            if (fneq(o[c * n + row], dot_q4_natural(code.data(), xq.data(), xd.data(), k, row, c))) bad++;
    R res{rc, bad, (size_t) n * n_tok};
    report(d.kernel_name, "K=64 n=4 n_tok=4", res);
    return res;
}

// --- 5/6. the Q4_0 / Q8_0 fused pairs -------------------------------------
static R g_pair_q4() {
    const uint32_t k = 64, n = 4, n_tok = 1, n_pad = 256;
    const uint32_t nb = k / 32;
    std::vector<uint8_t>  wqu, wqg;
    std::vector<uint16_t> wdu, wdg;
    std::vector<uint8_t>  cu, cg;
    build_q4_natural(k, n, n_pad, 1, wqu, wdu, cu);
    build_q4_natural(k, n, n_pad, 5, wqg, wdg, cg);
    std::vector<int8_t> xq(k);
    std::vector<float>  xd(nb);
    for (uint32_t i = 0; i < k; i++) xq[i] = (int8_t) ((int) (i % 63) - 31);
    xd[0] = 0.5f; xd[1] = 2.0f;
    std::vector<float> ou(n, -999.0f), og(n, -999.0f);
    auto d = mk("ggml_gemv_q4_0_lanes_gu");
    d.index_space[0] = 2 * (n / 8); d.index_space[1] = n_tok;
    d.tensors[0] = tv(xq.data(), k, n_tok, 1);
    d.tensors[1] = tv(xd.data(), nb, n_tok, 4);
    d.tensors[2] = tv(wqu.data(), (uint32_t) wqu.size(), 0, 1);
    d.tensors[3] = tv(wdu.data(), n_pad, nb, 2);
    d.tensors[4] = tv(wqg.data(), (uint32_t) wqg.size(), 0, 1);
    d.tensors[5] = tv(wdg.data(), n_pad, nb, 2);
    d.tensors[6] = tv(ou.data(), n, 0, 4);
    d.tensors[7] = tv(og.data(), n, 0, 4);
    d.n_inputs = 6; d.n_outputs = 2;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t row = 0; row < n; row++) {
        if (fneq(ou[row], dot_q4_natural(cu.data(), xq.data(), xd.data(), k, row, 0))) bad++;
        if (fneq(og[row], dot_q4_natural(cg.data(), xq.data(), xd.data(), k, row, 0))) bad++;
    }
    R res{rc, bad, (size_t) 2 * n};
    report(d.kernel_name, "K=64 n=4 fused", res);
    return res;
}
static void build_q8_natural(uint32_t k, uint32_t n, uint32_t n_pad, uint32_t salt, std::vector<int8_t> & wq,
                             std::vector<uint16_t> & wd, std::vector<int8_t> & code) {
    const uint32_t nb = k / 32;
    wq.assign((size_t) n_pad * k, 0);
    wd.assign((size_t) n_pad * nb, 0x3C00);
    code.assign((size_t) n * k, 0);
    for (uint32_t row = 0; row < n; row++)
        for (uint32_t e = 0; e < k; e++) code[(size_t) row * k + e] = (int8_t) ((int) ((row * 5 + e * 3 + salt) % 63) - 31);
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256, loc = row % 256;
        const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
        for (uint32_t b = 0; b < nb; b++)
            for (uint32_t kk = 0; kk < 32; kk++)
                wq[(size_t) (b * 32 + kk) * n_pad + pos] = code[(size_t) row * k + b * 32 + kk];
    }
}
static float dot_q8_natural(const int8_t * code, const int8_t * xq, const float * xd, uint32_t k, uint32_t row,
                            uint32_t c) {
    const uint32_t nb = k / 32;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        int32_t isum = 0;
        for (uint32_t kk = 0; kk < 32; kk++)
            isum += (int) code[(size_t) row * k + b * 32 + kk] * (int) xq[c * k + b * 32 + kk];
        acc += (float) isum * 1.0f * xd[c * nb + b];
    }
    return acc;
}
static R g_q8_bc() {
    const uint32_t k = 64, n = 4, n_tok = 1, n_pad = 256, nb = k / 32;
    std::vector<int8_t>   wq;
    std::vector<uint16_t> wd;
    std::vector<int8_t>   code;
    build_q8_natural(k, n, n_pad, 3, wq, wd, code);
    std::vector<int8_t> xq(k);
    std::vector<float>  xd(nb);
    for (uint32_t i = 0; i < k; i++) xq[i] = (int8_t) ((int) (i % 63) - 31);
    xd[0] = 0.5f; xd[1] = 2.0f;
    std::vector<float> o(n, -999.0f);
    auto d = mk("ggml_gemv_q8_0_lanes_bc");
    d.index_space[0] = n / 8; d.index_space[1] = n_tok;
    d.tensors[0] = tv(xq.data(), k / 4, n_tok, 4);  // the `_bc` 4-byte view
    d.tensors[1] = tv(xd.data(), nb, n_tok, 4);
    d.tensors[2] = tv(wq.data(), (uint32_t) wq.size(), 0, 1);
    d.tensors[3] = tv(wd.data(), n_pad, nb, 2);
    d.tensors[4] = tv(o.data(), n, 0, 4);
    d.n_inputs = 4; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t row = 0; row < n; row++)
        if (fneq(o[row], dot_q8_natural(code.data(), xq.data(), xd.data(), k, row, 0))) bad++;
    R res{rc, bad, n};
    report(d.kernel_name, "K=64 n=4 bc-view", res);
    return res;
}
static R g_pair_q8() {
    const uint32_t k = 64, n = 4, n_tok = 1, n_pad = 256, nb = k / 32;
    std::vector<int8_t>   wqu, wqg;
    std::vector<uint16_t> wdu, wdg;
    std::vector<int8_t>   cu, cg;
    build_q8_natural(k, n, n_pad, 3, wqu, wdu, cu);
    build_q8_natural(k, n, n_pad, 9, wqg, wdg, cg);
    std::vector<int8_t> xq(k);
    std::vector<float>  xd(nb);
    for (uint32_t i = 0; i < k; i++) xq[i] = (int8_t) ((int) (i % 63) - 31);
    xd[0] = 0.5f; xd[1] = 2.0f;
    std::vector<float> ou(n, -999.0f), og(n, -999.0f);
    auto d = mk("ggml_gemv_q8_0_lanes_gu");
    d.index_space[0] = 2 * (n / 8); d.index_space[1] = n_tok;
    d.tensors[0] = tv(xq.data(), k, n_tok, 1);
    d.tensors[1] = tv(xd.data(), nb, n_tok, 4);
    d.tensors[2] = tv(wqu.data(), (uint32_t) wqu.size(), 0, 1);
    d.tensors[3] = tv(wdu.data(), n_pad, nb, 2);
    d.tensors[4] = tv(wqg.data(), (uint32_t) wqg.size(), 0, 1);
    d.tensors[5] = tv(wdg.data(), n_pad, nb, 2);
    d.tensors[6] = tv(ou.data(), n, 0, 4);
    d.tensors[7] = tv(og.data(), n, 0, 4);
    d.n_inputs = 6; d.n_outputs = 2;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t row = 0; row < n; row++) {
        if (fneq(ou[row], dot_q8_natural(cu.data(), xq.data(), xd.data(), k, row, 0))) bad++;
        if (fneq(og[row], dot_q8_natural(cg.data(), xq.data(), xd.data(), k, row, 0))) bad++;
    }
    R res{rc, bad, (size_t) 2 * n};
    report(d.kernel_name, "K=64 n=4 fused", res);
    return res;
}

// --- 7/8. the affine Q4_K / Q5_K fused pairs ------------------------------
struct AffinePlane {
    std::vector<uint8_t>  wq;
    std::vector<uint16_t> wd, wm;
    std::vector<uint8_t>  code;
};
static AffinePlane build_affine(uint32_t k, uint32_t n, uint32_t n_pad, bool q5k, uint32_t salt) {
    const uint32_t nb = k / 32;
    AffinePlane a;
    a.wq.assign((size_t) n_pad * (q5k ? k : k / 2), 0);
    a.wd.assign((size_t) n_pad * nb, 0x3C00);  // 1.0
    a.wm.assign((size_t) n_pad * nb, 0x3800);  // 0.5
    a.code.assign((size_t) n * k, 0);
    for (uint32_t row = 0; row < n; row++)
        for (uint32_t e = 0; e < k; e++) a.code[(size_t) row * k + e] = (uint8_t) ((row * 5 + e * 3 + salt) % (q5k ? 32 : 16));
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256, loc = row % 256;
        const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
        for (uint32_t s = 0; s < nb; s++) {
            if (q5k) {
                for (uint32_t m = 0; m < 32; m++)
                    a.wq[(size_t) (s * 32 + m) * n_pad + pos] = a.code[(size_t) row * k + s * 32 + m];
            } else {
                for (uint32_t j = 0; j < 16; j++)
                    a.wq[(size_t) (s * 16 + j) * n_pad + pos] =
                        (uint8_t) (a.code[(size_t) row * k + s * 32 + j] | (a.code[(size_t) row * k + s * 32 + j + 16] << 4));
            }
        }
    }
    return a;
}
static float dot_affine(const AffinePlane & a, const int8_t * xq, const float * xd, const float * xs, uint32_t k,
                        uint32_t row, bool q5k) {
    (void) q5k;  // both bodies sum the full 32 code elements per sub-block
    const uint32_t nb = k / 32;
    float acc = 0.0f;
    for (uint32_t s = 0; s < nb; s++) {
        int32_t isum = 0;
        for (uint32_t m = 0; m < 32; m++)
            isum += (int) a.code[(size_t) row * k + s * 32 + m] * (int) xq[s * 32 + m];
        const float scale = 1.0f;
        const float mn    = 0.5f;
        acc += ((float) isum * scale - mn * xs[s]) * xd[s];
    }
    return acc;
}
static R g_pair_affine(bool q5k) {
    const uint32_t k = 64, n = 4, n_tok = 1, n_pad = 256, nb = k / 32;
    AffinePlane pu = build_affine(k, n, n_pad, q5k, 1);
    AffinePlane pg = build_affine(k, n, n_pad, q5k, 7);
    std::vector<int8_t> xq(k);
    std::vector<float>  xd(nb), xs(nb);
    for (uint32_t i = 0; i < k; i++) xq[i] = (int8_t) ((int) (i % 63) - 31);
    for (uint32_t b = 0; b < nb; b++) { xd[b] = 0.5f; xs[b] = 2.0f; }
    std::vector<float> ou(n, -999.0f), og(n, -999.0f);
    auto d = mk(q5k ? "ggml_gemv_q5_k_lanes_gu" : "ggml_gemv_q4_k_lanes_gu");
    d.index_space[0] = 2 * (n / 8); d.index_space[1] = n_tok;
    d.tensors[0] = tv(xq.data(), k, n_tok, 1);
    d.tensors[1] = tv(xd.data(), nb, n_tok, 4);
    d.tensors[2] = tv(xs.data(), nb, n_tok, 4);
    d.tensors[3] = tv(pu.wq.data(), (uint32_t) pu.wq.size(), 0, 1);
    d.tensors[4] = tv(pu.wd.data(), n_pad, nb, 2);
    d.tensors[5] = tv(pu.wm.data(), n_pad, nb, 2);
    d.tensors[6] = tv(pg.wq.data(), (uint32_t) pg.wq.size(), 0, 1);
    d.tensors[7] = tv(pg.wd.data(), n_pad, nb, 2);
    d.tensors[8] = tv(pg.wm.data(), n_pad, nb, 2);
    d.tensors[9] = tv(ou.data(), n, 0, 4);
    d.tensors[10] = tv(og.data(), n, 0, 4);
    d.n_inputs = 9; d.n_outputs = 2;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t row = 0; row < n; row++) {
        if (fneq(ou[row], dot_affine(pu, xq.data(), xd.data(), xs.data(), k, row, q5k))) bad++;
        if (fneq(og[row], dot_affine(pg, xq.data(), xd.data(), xs.data(), k, row, q5k))) bad++;
    }
    R res{rc, bad, (size_t) 2 * n};
    report(d.kernel_name, q5k ? "K=64 n=4 fused affine q5k" : "K=64 n=4 fused affine q4k", res);
    return res;
}

// --- 9. ggml_gemv_q6_k_tok4_uj2 -------------------------------------------
static R g_q6_tok4() {
    const uint32_t k = 64, n = 4, n_tok = 4, n_pad = 256;
    const uint32_t nb = k / 32, nsb = k / 16;
    std::vector<int8_t>   wq((size_t) n_pad * k, 0);
    std::vector<uint16_t> wd((size_t) n_pad * nsb, 0x3C00);  // 1.0
    std::vector<int8_t>   code((size_t) n * k, 0);
    for (uint32_t row = 0; row < n; row++)
        for (uint32_t e = 0; e < k; e++) code[(size_t) row * k + e] = (int8_t) (32 + (int) ((row * 3 + e) % 31));
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256, loc = row % 256;
        const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
        for (uint32_t sb = 0; sb < nsb; sb++)
            for (uint32_t kk = 0; kk < 16; kk++)
                wq[(size_t) (sb * 16 + kk) * n_pad + pos] = code[(size_t) row * k + sb * 16 + kk];
    }
    std::vector<int8_t> xq(k * n_tok);
    std::vector<float>  xd(nb * n_tok);
    for (uint32_t c = 0; c < n_tok; c++) {
        for (uint32_t i = 0; i < k; i++) xq[c * k + i] = (int8_t) ((int) ((i * 3 + c) % 63) - 31);
        for (uint32_t b = 0; b < nb; b++) xd[c * nb + b] = 0.5f;
    }
    std::vector<float> o(n * n_tok, -999.0f);
    auto d = mk("ggml_gemv_q6_k_tok4_uj2");
    d.index_space[0] = (n / 8) * (n_tok / 4); d.index_space[1] = 1;
    d.tensors[0] = tv(xq.data(), k, n_tok, 1);
    d.tensors[1] = tv(xd.data(), nb, n_tok, 4);
    d.tensors[2] = tv(wq.data(), (uint32_t) wq.size(), 0, 1);
    d.tensors[3] = tv(wd.data(), n_pad, nsb, 2);
    d.tensors[4] = tv(o.data(), n, n_tok, 4);
    d.n_inputs = 4; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t c = 0; c < n_tok; c++)
        for (uint32_t row = 0; row < n; row++) {
            float acc = 0.0f;
            for (uint32_t sb = 0; sb < nsb; sb++) {
                int32_t isum = 0;
                for (uint32_t kk = 0; kk < 16; kk++)
                    isum += ((int) code[(size_t) row * k + sb * 16 + kk] - 32) * (int) xq[c * k + sb * 16 + kk];
                acc += (float) isum * 1.0f * xd[c * nb + sb / 2];
            }
            if (fneq(o[c * n + row], acc)) bad++;
        }
    R res{rc, bad, (size_t) n * n_tok};
    report(d.kernel_name, "K=64 n=4 n_tok=4", res);
    return res;
}

// --- 10/11. casts and 16-bit-activation GEMVs -----------------------------
static R g_cast(bool bf16) {
    const uint32_t k = 16;
    std::vector<float> x(k);
    for (uint32_t i = 0; i < k; i++) x[i] = (float) ((int) (i % 9) - 4) * 0.5f;
    std::vector<uint16_t> o(k, 0xFFFF);
    auto d = mk(bf16 ? "ggml_cast_f32_to_bf16" : "ggml_cast_f32_to_f16");
    d.index_space[0] = (k + 127) / 128; d.index_space[1] = 1;
    d.tensors[0] = tv(x.data(), k, 1, 4);
    d.tensors[1] = tv(o.data(), k, 1, 2);
    d.n_inputs = 1; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t i = 0; i < k; i++) {
        const uint16_t want = bf16 ? GGML_FP32_TO_BF16(x[i]).bits : GGML_FP32_TO_FP16(x[i]);
        if (o[i] != want) bad++;
    }
    R res{rc, bad, k};
    report(d.kernel_name, "K=16", res);
    return res;
}
static R g_gemv_a(bool bf16) {
    const uint32_t k = 64, n = 4;
    std::vector<uint16_t> a(k), w((size_t) k * n);
    for (uint32_t i = 0; i < k; i++) {
        const float v = (float) ((int) (i % 9) - 4) * 0.5f;
        a[i] = bf16 ? GGML_FP32_TO_BF16(v).bits : GGML_FP32_TO_FP16(v);
    }
    for (uint32_t row = 0; row < n; row++)
        for (uint32_t i = 0; i < k; i++) {
            const float v = (float) ((int) ((row * 5 + i) % 11) - 5) * 0.25f;
            w[(size_t) row * k + i] = bf16 ? GGML_FP32_TO_BF16(v).bits : GGML_FP32_TO_FP16(v);
        }
    std::vector<float> o(n, -999.0f);
    auto d = mk(bf16 ? "ggml_gemv_bf16a" : "ggml_gemv_f16a");
    d.index_space[0] = n; d.index_space[1] = 1;
    d.tensors[0] = tv(a.data(), k, 1, 2);
    d.tensors[1] = tv(w.data(), k, n, 2);
    d.tensors[2] = tv(o.data(), n, 0, 4);
    d.n_inputs = 2; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t row = 0; row < n; row++) {
        float acc = 0.0f;
        for (uint32_t i = 0; i < k; i++) {
            const float av = bf16 ? GGML_BF16_TO_FP32(ggml_bf16_t{a[i]}) : GGML_FP16_TO_FP32(a[i]);
            const float wv = bf16 ? GGML_BF16_TO_FP32(ggml_bf16_t{w[(size_t) row * k + i]})
                                  : GGML_FP16_TO_FP32(w[(size_t) row * k + i]);
            acc += av * wv;
        }
        if (fneq(o[row], acc)) bad++;
    }
    R res{rc, bad, n};
    report(d.kernel_name, "K=64 n=4", res);
    return res;
}

// --- canary: an unknown name MUST warn and fail ---------------------------
static R g_canary() {
    const uint32_t k = 8;
    std::vector<float> a(k), o(k, -999.0f);
    for (uint32_t i = 0; i < k; i++) a[i] = (float) i;
    auto d = mk("ggml_h354_canary");
    d.index_space[0] = 1;
    d.tensors[0] = tv(a.data(), k, 0, 4);
    d.tensors[1] = tv(o.data(), k, 0, 4);
    d.n_inputs = 1; d.n_outputs = 1;
    const int rc = L->launch(d);
    size_t bad = 0;
    for (uint32_t i = 0; i < k; i++) if (fneq(o[i], a[i])) bad++;
    R res{rc, bad, k};
    report(d.kernel_name, "K=8 canary", res);
    return res;
}

int main() {
    L = ggml::gaudi::create_launcher(ggml::gaudi::launch_mode::AUTO, -1);
    if (L == nullptr) {
        printf("[H354 GUARD] create_launcher returned null\n");
        return 2;
    }
    int failed = 0;
    auto check = [&](const R & r) { if (!(r.rc == 0 && r.bad == 0)) failed = 1; };
    check(g_add_bcast());
    check(g_quant_pack());
    check(g_blk128());
    check(g_csplit());
    check(g_pair_q4());
    check(g_q8_bc());
    check(g_pair_q8());
    check(g_pair_affine(false));
    check(g_pair_affine(true));
    check(g_q6_tok4());
    check(g_cast(false));
    check(g_cast(true));
    check(g_gemv_a(false));
    check(g_gemv_a(true));
    // the canary must FAIL to compute (it is the gate's negative arm)
    const R canary = g_canary();
    if (canary.rc != 0 || canary.bad == 0) {
        printf("[H354 GUARD] canary did not fail as required (rc=%d bad=%zu)\n", canary.rc, canary.bad);
        failed = 1;
    }
    delete L;
    printf("[H354 GUARD] %s\n", failed ? "OVERALL FAIL" : "OVERALL PASS");
    return failed;
}
H354_GUARD_EOF
        if g++ -O2 -std=c++17 \
                -I"$_srcdir/ggml/include" -I"$_srcdir/ggml/src" -I"$_srcdir/ggml/src/ggml-gaudi" \
                -o /tmp/h354_stub_guard /tmp/h354_stub_guard.cpp \
                -L"$_gaudi_libdir" -Wl,-rpath,"$_gaudi_libdir" \
                -lggml-gaudi -lggml -lggml-base -ldl -lpthread; then
            echo "h354: stub guard driver built"
        else
            echo "h354: FAIL — the stub guard driver did not compile"
            exit 1
        fi
        # create_launcher(AUTO) is called directly (no backend factory), so the
        # only role of GGML_GAUDI_FAKE is to let require_device_or_die pass:
        # any non-empty value works and no stub .so is dlopened here.
        env -u GGML_GAUDI_LAUNCH \
            LD_LIBRARY_PATH="$_gaudi_libdir:$PWD/bin:$PWD/ggml/src" \
            GGML_GAUDI_FAKE=1 GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_DUMP_DESC=1 \
            /tmp/h354_stub_guard > "$OUTPUT_DIR/logs/h354-stub-guard.log" 2>&1
        _guard_rc=$?
        cat "$OUTPUT_DIR/logs/h354-stub-guard.log"

        _guard_failed=0
        for _n in ggml_add_bcast_f32 ggml_quantize_q8_1_pack ggml_gemv_q4_0_blk128shuf \
                  ggml_gemv_q4_0_lanes_tok_zw4_csplit ggml_gemv_q4_0_lanes_gu ggml_gemv_q8_0_lanes_bc \
                  ggml_gemv_q8_0_lanes_gu ggml_gemv_q4_k_lanes_gu ggml_gemv_q5_k_lanes_gu \
                  ggml_gemv_q6_k_tok4_uj2 ggml_cast_f32_to_f16 ggml_cast_f32_to_bf16 \
                  ggml_gemv_f16a ggml_gemv_bf16a; do
            if grep -q "gaudi-mock: no CPU compute for kernel $_n" "$OUTPUT_DIR/logs/h354-stub-guard.log"; then
                echo "h354: FAIL — the mock warned 'no CPU compute' for $_n"
                _guard_failed=1
            elif grep -q "\[H354 GUARD\] kernel=$_n .*mismatches=0/.* -> PASS" "$OUTPUT_DIR/logs/h354-stub-guard.log"; then
                echo "h354: PASS — $_n computed (mismatches=0/N)"
            else
                echo "h354: FAIL — $_n has no computing handler result"
                _guard_failed=1
            fi
        done
        if grep -q "gaudi-mock: no CPU compute for kernel ggml_h354_canary" "$OUTPUT_DIR/logs/h354-stub-guard.log"; then
            echo "h354: PASS — the canary warned through the same path"
        else
            echo "h354: FAIL — the unknown-name canary did not warn (the absence gate is vacuous)"
            _guard_failed=1
        fi
        if grep -qE "\[H354 GUARD\] kernel=ggml_h354_canary .*mismatches=[1-9][0-9]*/[0-9]+ -> FAIL" "$OUTPUT_DIR/logs/h354-stub-guard.log"; then
            echo "h354: PASS — the canary output is N/N mismatches (handler not reached)"
        else
            echo "h354: FAIL — the canary did not report an N/N mismatch"
            _guard_failed=1
        fi
        # h365: copy_ab is EXEMPT from this mock guard, and the exemption is
        # exact. rung_copy_ab() opens the device (open_device_retry, 90 s of
        # hlthunk_open retries) and constructs the hlthunk launcher over that
        # fd; its operands are hlthunk DRAM allocs and its input a direct h2d
        # copy, so there is no mock-reachable path and no rung-local edit can
        # give it one. h365's probe measured it: under GGML_GAUDI_FAKE=1 the
        # rung prints "[COPY AB FAIL] open" after the retry loop — no compute
        # line. The source check below fails the guard if the construction
        # disappears, so the exemption cannot outlive its reason.
        _copy_ab_rung="$_srcdir/ggml/src/ggml-gaudi/tests/gaudi-bringup.cpp"
        _copy_ab_body="$(awk '/^int rung_copy_ab\(\) \{/{f=1} f && /^\}/{print; exit} f' "$_copy_ab_rung")"
        if printf '%s\n' "$_copy_ab_body" | grep -q "open_device_retry" && \
           printf '%s\n' "$_copy_ab_body" | grep -q "create_hlthunk_launcher"; then
            echo "copy_ab: EXEMPT (constructs the hlthunk launcher; real device required)"
        else
            echo "h365: FAIL — the copy_ab exemption is stale: rung_copy_ab no longer opens the device / constructs the hlthunk launcher (re-audit the stub guard)"
            _guard_failed=1
        fi
        if [ "$_guard_rc" -ne 0 ]; then
            echo "h354: FAIL — the stub guard driver exited rc=$_guard_rc"
            _guard_failed=1
        fi
        if [ "$_guard_failed" -ne 0 ]; then
            echo "h354: stub guard FAILED — see $OUTPUT_DIR/logs/h354-stub-guard.log"
            exit 1
        fi
        echo "h354: stub guard GREEN (14 handled names compute; canary warns and fails; copy_ab exempt — device-only rung)"
    else
        echo "h354: no libggml-gaudi.so in the build tree — stub guard skipped (backend/full build off?)"
    fi

    # H3 A7: the bring-up ladder end-to-end against the stub (structure-only
    # pass/fail; the same binary runs the real card host via run_device.sh)
    echo "=== gaudi-bringup full (stub) ==="
    if GGML_GAUDI_FAKE="$PWD/bin/libggml-gaudi-stub.so" \
       GGML_GAUDI_KERNEL_PATH="$PWD/ggml/src/ggml-gaudi/kernels" \
       ./bin/gaudi-bringup full > "$OUTPUT_DIR/logs/gaudi-bringup-stub.log" 2>&1; then
        tail -n 8 "$OUTPUT_DIR/logs/gaudi-bringup-stub.log"
    else
        cat "$OUTPUT_DIR/logs/gaudi-bringup-stub.log"
        echo "gaudi-bringup (stub) FAILED"
        exit 1
    fi

    # §H4 M4: the SM environment (dcore3: monitor -> SOB -> CQ counter) and
    # the combined FW bring-up against the stub's stepped ARC model; P1a's
    # host-map rung (identity mapping on the stub, launch journaled)
    for _rung in fw_sm_config fw_bringup host_map pdma_bw; do
        echo "=== gaudi-bringup $_rung (stub) ==="
        if GGML_GAUDI_FAKE="$PWD/bin/libggml-gaudi-stub.so"            GGML_GAUDI_KERNEL_PATH="$PWD/ggml/src/ggml-gaudi/kernels"            ./bin/gaudi-bringup "$_rung"                > "$OUTPUT_DIR/logs/gaudi-bringup-${_rung//_/-}-stub.log" 2>&1; then
            tail -n 6 "$OUTPUT_DIR/logs/gaudi-bringup-${_rung//_/-}-stub.log"
        else
            cat "$OUTPUT_DIR/logs/gaudi-bringup-${_rung//_/-}-stub.log"
            echo "gaudi-bringup $_rung (stub) FAILED"
            exit 1
        fi
    done

    # §H3c: the scal-ccb transport rung (stub Tier-3 scheduler consumes the
    # registered ring; on a card the same binary is the a/b ladder step)
    echo "=== gaudi-bringup scal_stream (stub) ==="
    if GGML_GAUDI_FAKE="$PWD/bin/libggml-gaudi-stub.so"        ./bin/gaudi-bringup scal_stream > "$OUTPUT_DIR/logs/gaudi-bringup-scal-stream-stub.log" 2>&1; then
        tail -n 4 "$OUTPUT_DIR/logs/gaudi-bringup-scal-stream-stub.log"
    else
        cat "$OUTPUT_DIR/logs/gaudi-bringup-scal-stream-stub.log"
        echo "gaudi-bringup scal_stream (stub) FAILED"
        exit 1
    fi
fi

if [ -n "$HOST_USER_ID" ]; then
    chown -R "$HOST_USER_ID" "$OUTPUT_DIR" || true
fi

set +e
