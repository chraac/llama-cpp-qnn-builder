#!/bin/bash
# In-container build driver for the ggml-gaudi backend (HLTHUNK route).
# Mirrors docker/build_in_container.sh conventions, minus QNN/Hexagon/Android.
# The container is the canonical build env (design-notes §9): host backend +
# (later) TPC kernels via tpc-clang compile from this one image.

_cpu_count="$(nproc)"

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
echo "compiling git revision: $(git -C "$LOCAL_REPO_DIR" rev-parse --short HEAD)"

if [ "${SHOULD_REBUILD:-0}" -eq 1 ]; then
    echo "Performing a clean rebuild"
    rm -rf "${LOCAL_BUILD_DIR}"
fi

mkdir -p "${LOCAL_BUILD_DIR}"
cd "${LOCAL_BUILD_DIR}"
set -e

_extra_options="$CMAKE_EXTRA_BUILD_OPTIONS"
if [ "${GGML_GAUDI:-0}" -eq 1 ]; then
    echo "Enabling ggml-gaudi backend"
    _extra_options="${_extra_options} -DGGML_GAUDI=on"
    # the hlthunk test stub is not a dependency of any default target — build
    # it explicitly so it gets staged for the GAUDI* run-container tests
    BUILD_TARGETS="${BUILD_TARGETS} ggml-gaudi-stub"
else
    echo "ggml-gaudi backend disabled (toolchain/CPU smoke build)"
fi

cmake -S "${LOCAL_REPO_DIR}" -B "${LOCAL_BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    ${_extra_options}

cmake --build "${LOCAL_BUILD_DIR}" --target ${BUILD_TARGETS} -- -j"$_cpu_count"

# Copy the output files to the output directory
chmod -R u+rw "$OUTPUT_DIR"

rsync -av ./bin/llama-cli "$OUTPUT_DIR"
rsync -av ./bin/test-backend-ops "$OUTPUT_DIR"
# bind mounts (Docker Desktop/Windows) can drop the executable bit — force it back
chmod +x "$OUTPUT_DIR/llama-cli" "$OUTPUT_DIR/test-backend-ops" 2>/dev/null || true
# shared ggml/llama libs (versioned files + symlinks; -L dereferences so no
# dangling links land on the Windows bind mount) — newer llama.cpp puts them in
# bin/, older in ggml/src/, so try both
for _lib_dir in ./bin ./ggml/src; do
    if ls "${_lib_dir}"/libggml*.so* >/dev/null 2>&1; then
        rsync -avL "${_lib_dir}"/libggml*.so* "$OUTPUT_DIR"
    fi
    if ls "${_lib_dir}"/libllama*.so* >/dev/null 2>&1; then
        rsync -avL "${_lib_dir}"/libllama*.so* "$OUTPUT_DIR"
    fi
done

if [ -n "$HOST_USER_ID" ]; then
    chown -R "$HOST_USER_ID" "$OUTPUT_DIR" || true
fi

set +e
