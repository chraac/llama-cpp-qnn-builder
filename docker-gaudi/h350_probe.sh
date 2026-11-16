#!/bin/bash
# h350 Item 1 -- card-free coverage of the flipped packed-copy default.
#
# The h347 default (GGML_GAUDI_CPY_PACKED -> ggml_copy_packed_f32_sqz0probe)
# was uncovered by two gates every shipped default carries. This driver proves
# both, card-free:
#
#   (a) ctest  the six kernel gate selftests through the container build path
#              are green, and the NEW copy_packed_f32_sqz0probe_vlm_check
#              target exists, carries allowance 0 and accepts the built body.
#   (b) copy   under the CI stub the mock CPU-computes
#              ggml_copy_packed_f32_sqz0probe: the "no CPU compute" warning for
#              that kernel is ABSENT and the packed copy is bit-exact.
#
# h350 measured that the h347 engagement rung (`gaudi-bringup copy_ab`) CANNOT
# carry (b): the rung calls create_hlthunk_launcher() directly, so under the
# stub it journals through the hlthunk launcher and computes nothing
# (0-valued outputs, 30720/30720 mismatches, no mock and therefore no warning).
# The direct arm below drives the REAL GAUDI-backend CPY dispatch at the exact
# conv-state shape (dense {4,C,S} -> offset-one view {3,C,S} -> dense {3C,S}),
# so create_launcher(AUTO) resolves to the mock under GGML_GAUDI_FAKE +
# GGML_GAUDI_STUB_COMPUTE. GGML_GAUDI_DUMP_DESC=1 makes the mock print the
# descriptor it received, which is the engagement proof for the switch.
#
# Reproduce (the built artifacts are 252 kernels + the backend .so):
#
#   docker run --rm \
#     -v <builder>/build_gaudi:/mnt/build_gaudi:ro \
#     -v <builder>/run_logs/gaudi/device:/mnt/run_logs/gaudi/device \
#     -v <dev>:/mnt/llama_cpp_mount:ro -w /mnt/build_gaudi \
#     --entrypoint bash chraac/llama-cpp-gaudi-builder:latest \
#     bash /mnt/h350_probe.sh all
#
# with H350_BUILD_DIR=/mnt/build_gaudi (staged artifacts) and
# H350_REPO_DIR=/mnt/llama_cpp_mount (the dev tree at the built rev). In the
# compile container right after build_in_container.sh the flat tree is
# /llama_cpp_build; the ctest arm needs that tree (the staged artifact dir has
# no configured CTestTestfile). No card submit: every arm is CPU/stub only.
#
#   all (default)  ctest (flat only) + budgets + copy
#   ctest          the six ctests + the named three + the new vlm target
#   budgets        both budget rows vs the built artifact, through the gates
#   copy           copy_ab (expected not to compute on the stub) then the
#                  direct backend-dispatch switch proof
set -u

ARM=${1:-all}
case "$ARM" in
    all|ctest|budgets|copy) ;;
    *)
        echo "usage: h350_probe.sh <all|ctest|budgets|copy>"
        exit 2
        ;;
esac

BUILD_DIR=${H350_BUILD_DIR:-/llama_cpp_build}
REPO_DIR=${H350_REPO_DIR:-/mnt/llama_cpp_mount}
LOG_DIR=${H350_LOG_DIR:-/mnt/run_logs/gaudi/device}

[ -d "$BUILD_DIR" ] || { echo "[h350] no build dir $BUILD_DIR"; exit 2; }
[ -d "$REPO_DIR/ggml/src/ggml-gaudi" ] || { echo "[h350] no dev tree at $REPO_DIR"; exit 2; }

# Flat compile tree (bin/ + the configured kernels dir) vs the staged artifact
# dir (gaudi-bringup + kernels/ at the root, no CMake state).
if [ -d "$BUILD_DIR/ggml/src/ggml-gaudi/kernels" ] && [ -x "$BUILD_DIR/bin/gaudi-bringup" ]; then
    MODE=flat
    KERNELS=$BUILD_DIR/ggml/src/ggml-gaudi/kernels
    BIN=$BUILD_DIR/bin
elif [ -x "$BUILD_DIR/gaudi-bringup" ] && [ -d "$BUILD_DIR/kernels" ]; then
    MODE=staged
    KERNELS=$BUILD_DIR/kernels
    BIN=$BUILD_DIR
else
    echo "[h350] $BUILD_DIR is neither a flat build tree nor a staged artifact dir"
    exit 2
fi

REV=$(cat "$BIN/build_rev.txt" 2>/dev/null || cat "$BUILD_DIR/build_rev.txt" 2>/dev/null || \
      git -c safe.directory='*' -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)
KREL=ggml/src/ggml-gaudi/kernels
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/h350_${ARM}.log
exec > >(tee "$LOG") 2>&1

echo "=== h350 item 1: rev=$REV arm=$ARM mode=$MODE build=$BUILD_DIR repo=$REPO_DIR ==="
echo "[h350] artifact md5: $(md5sum "$KERNELS/copy_packed_f32_sqz0probe_gaudi2.o" 2>/dev/null || echo MISSING)"

FAILED=0

# --- (a) ctest through the container build tree ---------------------------------
run_ctest() {
    if [ "$MODE" != flat ]; then
        echo "[h350] ctest arm needs the flat container build tree (MODE=$MODE); rerun in the compile container"
        return 2
    fi
    local rc=0
    echo "=== the six kernel gate selftests (the container --ctest block) ==="
    ctest --test-dir "$KERNELS" --no-tests=error --output-on-failure \
          -R "vlm_gate_selftest|spill_gate_selftest|elf_manifest_drift|fd_globals_gate|word_count_gate|ecb_bytes_gate" || rc=1
    echo "=== the named three (vlm / spill / word) ==="
    ctest --test-dir "$KERNELS" --no-tests=error --output-on-failure \
          -R "vlm_gate_selftest|spill_gate_selftest|word_count_gate" || rc=1

    echo "=== the new copy_packed_f32_sqz0probe_vlm_check target ==="
    # the target is an add_custom_target; building it regenerates the .vlm-ok
    # only if missing/stale, so an up-to-date run is the existence proof.
    cmake --build "$BUILD_DIR" --target copy_packed_f32_sqz0probe_vlm_check -- -j1 || rc=1
    if [ -f "$KERNELS/copy_packed_f32_sqz0probe_gaudi2.vlm-ok" ]; then
        echo "[h350] vlm-ok present: $KERNELS/copy_packed_f32_sqz0probe_gaudi2.vlm-ok"
    else
        echo "[h350] FAIL: no copy_packed_f32_sqz0probe_gaudi2.vlm-ok"
        rc=1
    fi
    echo "=== allowance 0 in the committed vlm_pair list ==="
    grep -n 'copy_packed_f32_sqz0probe:0' "$REPO_DIR/$KREL/CMakeLists.txt" || { echo "[h350] FAIL: allowance row missing"; rc=1; }
    echo "=== the gate accepts the built body at allowance 0 ==="
    if cmake -DASM="$KERNELS/copy_packed_f32_sqz0probe_gaudi2.tpcasm" \
             -DKERNEL=copy_packed_f32_sqz0probe_gaudi2 -DALLOW_VLM=0 \
             -P "$REPO_DIR/$KREL/check_no_vlm.cmake"; then
        # the gate is silent when 0 <= ALLOW_VLM (it prints only for a counted
        # nonzero spill), so rc=0 is the acceptance evidence
        echo "[h350] PASS: the built tpcasm carries 0 VLM instructions; allowance 0 accepts it"
    else
        echo "[h350] FAIL: the built body exceeds allowance 0"
        rc=1
    fi
    return $rc
}

# --- (b) both budget rows against the built artifact ----------------------------
run_budgets() {
    local rc=0
    echo "=== committed budget rows ==="
    grep -n 'copy_packed_f32_sqz0probe' "$REPO_DIR/$KREL/spill_budgets.cmake"
    grep -n 'copy_packed_f32_sqz0probe' "$REPO_DIR/$KREL/word_budgets.cmake"
    echo "=== built artifact (the h341/h344 exact form: md5 bfb7ee4b..., 89 words / 16 cw / 2 VRF / 0 VLM) ==="
    md5sum "$KERNELS/copy_packed_f32_sqz0probe_gaudi2.o"
    cat "$KERNELS/copy_packed_f32_sqz0probe_gaudi2.spill.txt"
    echo "=== spill gate re-derivation (every staged *.spill.txt vs the budgets) ==="
    cmake -DBUILD_DIR="$KERNELS" \
          -DBUDGETS="$REPO_DIR/$KREL/spill_budgets.cmake" \
          -P "$REPO_DIR/$KREL/check_spill_counts.cmake" || rc=1
    echo "=== word gate re-derivation (every budget row's .tpcasm vs the budgets) ==="
    cmake -DBUILD_DIR="$KERNELS" \
          -DBUDGETS="$REPO_DIR/$KREL/word_budgets.cmake" \
          -P "$REPO_DIR/$KREL/check_word_counts.cmake" || rc=1
    return $rc
}

# --- (c) the mock switch on the stub -------------------------------------------
run_copy() {
    local rc=0
    local stub=$BIN/libggml-gaudi-stub.so
    if [ ! -f "$stub" ]; then
        echo "[h350] FAIL: no CI stub at $stub"
        return 1
    fi

    echo "=== (1) the h347 engagement rung under the stub (expected: no mock) ==="
    env -u GGML_GAUDI_LAUNCH LD_LIBRARY_PATH="$BIN" \
        GGML_GAUDI_FAKE="$stub" GGML_GAUDI_STUB_COMPUTE=1 \
        GGML_GAUDI_KERNEL_PATH="$KERNELS" \
        GGML_GAUDI_CPY_PACKED=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32_sqz0probe \
        GAUDI_CPY_C=10240 GAUDI_CPY_S=1 GAUDI_CPY_ITERS=50 \
        "$BIN/gaudi-bringup" copy_ab
    local ab_rc=$?
    echo "[h350] copy_ab rc=$ab_rc (rc!=0 + 'hlthunk launcher' above is the measured fact:"
    echo "        the rung builds the hlthunk launcher, so the stub computes nothing and the"
    echo "        mock is never reached -- the direct arm below carries the proof)"

    echo "=== (2) direct switch: the real backend CPY dispatch on the stub ==="
    cat > /tmp/h350_mock_switch.cpp <<'EOF'
// h350: drive the real GAUDI-backend CPY dispatch at the conv-state shape so
// create_launcher(AUTO) resolves to the mock (GGML_GAUDI_FAKE +
// GGML_GAUDI_STUB_COMPUTE). Under the stub the mock CPU-computes; the
// descriptor dump proves the probe kernel name reached it.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    const uint32_t C = argc > 1 ? (uint32_t) strtoul(argv[1], nullptr, 0) : 10240;
    const uint32_t S = argc > 2 ? (uint32_t) strtoul(argv[2], nullptr, 0) : 1;
    // the descriptor's kernel name comes from the backend (the
    // GGML_GAUDI_CPY_PACKED_KERNEL seam); argv[3] only labels the print, so
    // the same binary serves the positive arm and the warning canary.
    const char * kname = argc > 3 ? argv[3] : "ggml_copy_packed_f32_sqz0probe";
    const uint32_t k1 = 3;
    const size_t nsrc = (size_t) 4 * C * S;
    const size_t ndst = (size_t) k1 * C * S;

    std::vector<float> src(nsrc);
    for (size_t e = 0; e < nsrc; e++) {
        src[e] = (float) (e % 100003) * 0.5f + (float) (e / 100003) * 7.0f;
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context *  ctx = ggml_init(ip);
    if (ctx == nullptr) {
        printf("[H350 MOCKSW] ggml_init failed\n");
        return 1;
    }

    // dense concat plane {4, C, S}; the conv-state copy reads it one element in
    // (a->data == view_src->data + es) as a non-contiguous {3, C, S} view with
    // row stride 4*es -- exactly gaudi-ops.cpp's packed-copy gate.
    ggml_tensor * dense = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, C, S);
    ggml_tensor * view  = ggml_view_3d(ctx, dense, k1, C, S,
                                       4 * sizeof(float),
                                       (size_t) 4 * C * sizeof(float),
                                       sizeof(float));
    ggml_tensor * dst   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) k1 * C, S);
    ggml_tensor * cpy   = ggml_cpy(ctx, view, dst);
    ggml_cgraph *  gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy);

    ggml_backend_t be = ggml_backend_gaudi_init(0);
    if (be == nullptr) {
        printf("[H350 MOCKSW] ggml_backend_gaudi_init failed\n");
        return 1;
    }
    if (!ggml_backend_alloc_ctx_tensors(ctx, be)) {
        printf("[H350 MOCKSW] alloc_ctx_tensors failed\n");
        return 1;
    }
    ggml_backend_tensor_set(dense, src.data(), 0, nsrc * sizeof(float));

    const int rc = ggml_backend_graph_compute(be, gf);

    std::vector<float> out(ndst, -1.0f);
    ggml_backend_tensor_get(dst, out.data(), 0, ndst * sizeof(float));

    size_t bad = 0;
    for (uint32_t i2 = 0; i2 < S; i2++) {
        for (uint32_t ch = 0; ch < C; ch++) {
            for (uint32_t k = 0; k < k1; k++) {
                const float want = src[(size_t) i2 * 4 * C + 4 * ch + 1 + k];
                const float got  = out[(size_t) i2 * k1 * C + (size_t) k1 * ch + k];
                if (memcmp(&got, &want, sizeof(float)) != 0) {
                    bad++;
                }
            }
        }
    }
    printf("[H350 MOCKSW] kernel=%s C=%u S=%u compute_rc=%d "
           "mismatches=%zu/%zu -> %s\n",
           kname, C, S, rc, bad, ndst, (rc == 0 && bad == 0) ? "PASS" : "FAIL");
    ggml_backend_free(be);
    ggml_free(ctx);
    return (rc == 0 && bad == 0) ? 0 : 1;
}
EOF

    local out=/tmp/h350_mock_switch.out
    if ! g++ -O2 -std=c++17 \
            -I"$REPO_DIR/ggml/include" -I"$REPO_DIR/ggml/src/ggml-gaudi" \
            -o /tmp/h350_mock_switch /tmp/h350_mock_switch.cpp \
            -L"$BIN" -Wl,-rpath,"$BIN" -lggml-gaudi -lggml -lggml-base -ldl -lpthread; then
        echo "[h350] FAIL: the direct switch probe did not build"
        return 1
    fi

    env -u GGML_GAUDI_LAUNCH LD_LIBRARY_PATH="$BIN" \
        GGML_GAUDI_FAKE="$stub" GGML_GAUDI_STUB_COMPUTE=1 \
        GGML_GAUDI_BATCH=0 GGML_GAUDI_DUMP_DESC=1 \
        /tmp/h350_mock_switch 10240 1 > "$out" 2>&1
    local prc=$?
    cat "$out"

    echo "=== engagement gate ==="
    if grep -q 'gaudi-mock: no CPU compute for kernel ggml_copy_packed_f32_sqz0probe' "$out"; then
        echo "[h350] FAIL: the mock emitted the no-CPU-compute warning for the probe kernel"
        rc=1
    else
        echo "[h350] PASS: no 'no CPU compute' warning for ggml_copy_packed_f32_sqz0probe"
    fi
    if grep -q 'gaudi-desc] mock hdr kernel=ggml_copy_packed_f32_sqz0probe' "$out"; then
        echo "[h350] PASS: the probe descriptor reached the mock"
    else
        echo "[h350] FAIL: no mock descriptor dump for the probe kernel (the op may have taken a CPU fallback)"
        rc=1
    fi
    if grep -q 'MOCK launcher: no Gaudi device' "$out"; then
        echo "[h350] note: the backend ran on the mock (attestation line present)"
    else
        echo "[h350] FAIL: no mock attestation line -- the backend did not select the mock"
        rc=1
    fi
    if grep -q '\[H350 MOCKSW\].*-> PASS' "$out"; then
        echo "[h350] PASS: the packed copy output is bit-exact on the stub"
    else
        echo "[h350] FAIL: the direct copy result is not bit-exact (see $out)"
        rc=1
    fi
    if [ "$prc" -ne 0 ]; then
        echo "[h350] FAIL: direct switch probe rc=$prc"
        rc=1
    fi

    # canary: an UNKNOWN kernel name must take the fall-through and warn. This
    # is the "gate can bite" half -- without it, a mock that simply never warns
    # would make the absence above vacuous.
    echo "=== (2b) canary: an unknown kernel name MUST warn through the same path ==="
    local canary=/tmp/h350_mock_switch_canary.out
    env -u GGML_GAUDI_LAUNCH LD_LIBRARY_PATH="$BIN" \
        GGML_GAUDI_FAKE="$stub" GGML_GAUDI_STUB_COMPUTE=1 \
        GGML_GAUDI_BATCH=0 GGML_GAUDI_DUMP_DESC=1 \
        GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32_h350canary \
        /tmp/h350_mock_switch 10240 1 ggml_copy_packed_f32_h350canary > "$canary" 2>&1
    local canary_rc=$?
    grep -E 'gaudi-desc] mock hdr|no CPU compute|H350 MOCKSW' "$canary" || true
    if grep -q 'gaudi-mock: no CPU compute for kernel ggml_copy_packed_f32_h350canary' "$canary"; then
        echo "[h350] PASS: the canary name warns (the probe name's silence means it is handled)"
    else
        echo "[h350] FAIL: the unknown-name canary did not warn -- the absence gate is vacuous"
        rc=1
    fi
    if [ "$canary_rc" -eq 0 ]; then
        echo "[h350] note: the canary unexpectedly computed; check the mock fall-through"
    fi
    return $rc
}

case "$ARM" in
    all)
        if [ "$MODE" = flat ]; then
            run_ctest || FAILED=1
        else
            echo "[h350] ctest arm NOT RUN: the staged artifact dir has no configured"
            echo "        CTestTestfile; run 'all' in the compile container (H350_BUILD_DIR=/llama_cpp_build)."
            echo "        The copy/budget arms below are tree-independent."
        fi
        run_budgets || FAILED=1
        run_copy    || FAILED=1
        ;;
    ctest)   run_ctest   || FAILED=1 ;;
    budgets) run_budgets || FAILED=1 ;;
    copy)    run_copy    || FAILED=1 ;;
esac

echo "=== h350 arm=$ARM rev=$REV: $([ "$FAILED" -eq 0 ] && echo PASS || echo FAIL) ==="
exit "$FAILED"
