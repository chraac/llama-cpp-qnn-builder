#!/bin/bash
# h359 -- coverage hygiene, Item 0: the loud vlm_pair wiring, CONFIGURE ONLY.
#
# The h354 form `if (TARGET ${vlm_kernel}-elf)` in kernels/CMakeLists.txt
# silently skipped the gate dependency for any key whose ELF target was
# declared later in the file (quantize_q8_1_pack) or did not exist at all.
# h359 replaces it with a post-definition pass that attaches every gate and
# message(FATAL_ERROR)s on a key with no `<key>-elf` target.
#
# This driver proves that non-vacuously with two configure runs (plus a third
# real re-run after the bogus key is removed), in the builder image, with the
# scratch build dirs inside the container. No compile, no tests, no card.
#
#   bash docker-gaudi/h359_probe.sh real    # real tree: green + every edge wired
#   bash docker-gaudi/h359_probe.sh bogus   # temporary bogus key: red, then restore
#   bash docker-gaudi/h359_probe.sh real2   # real tree again after restoration
#   bash docker-gaudi/h359_probe.sh all     # real, bogus, real2 (default)
#
# Logs land in run_logs/gaudi/device/h359_configure_<arm>.log. The wrapper's
# exit code is not trusted: each arm is judged by the text in its log.
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_BUILDER="$(cd "$_script_dir/.." && pwd)"
_DEV="${H359_DEV_DIR:-$_BUILDER/../llama.cpp}"
_CMAKE="$_DEV/ggml/src/ggml-gaudi/kernels/CMakeLists.txt"
_LOGD="$_BUILDER/run_logs/gaudi/device"
_IMAGE="${H359_IMAGE:-chraac/llama-cpp-gaudi-builder:latest}"
ARM="${1:-all}"

case "$ARM" in
    all|real|real2|bogus|graph|__in_container) ;;
    *) echo "usage: h359_probe.sh <real|bogus|real2|graph|all>"; exit 2 ;;
esac

# Native path form for `docker -v` on a Windows host (Git Bash); a POSIX path
# is passed through unchanged on Linux.
_native() { cygpath -m "$1" 2>/dev/null || printf '%s' "$1"; }

_DEV_N="$(_native "$_DEV")"
_SELF_N="$(_native "$_script_dir/h359_probe.sh")"
_GRAPH_SRC_N="$(_native "$_script_dir/h359_graph_proof.cpp")"

mkdir -p "$_LOGD"

# In-container half: the real cmake invocation from build_in_container.sh:103
# (CONFIGURE step only), then the per-key edge check against build.ninja.
if [ "${1:-}" = "__in_container" ]; then
    _bdir="$2"
    git config --global --add safe.directory /mnt/llama_cpp_mount
    cmake -S /mnt/llama_cpp_mount -B "$_bdir" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DGGML_NATIVE=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_CURL=off -DLLAMA_BUILD_WEBUI=off \
        -DGGML_GAUDI=on -DGGML_GAUDI_KERNELS=on -DGGML_GAUDI_TESTS=on
    _rc=$?
    echo "CONFIGURE_RC=$_rc"
    if [ "$_rc" -eq 0 ]; then
        # Every key in the vlm_pair foreach: quoted "<name>:<allowance>".
        mapfile -t _keys < <(
            sed -n '/^[[:space:]]*foreach(entry /,/string(REPLACE/p' \
                /mnt/llama_cpp_mount/ggml/src/ggml-gaudi/kernels/CMakeLists.txt \
                | grep -oE '"[A-Za-z0-9_]+:[0-9]+"' | tr -d '"' | cut -d: -f1
        )
        _unwired=0
        for _k in "${_keys[@]}"; do
            _line=$(grep -m1 -E "^build .*/${_k}-elf: phony " "$_bdir/build.ninja")
            case "$_line" in
                *"${_k}_vlm_check"*) ;;
                *) echo "UNWIRED ${_k}"; _unwired=$((_unwired + 1)) ;;
            esac
        done
        # one `CMakeFiles/<key>_vlm_check: phony` edge per gate target
        _check_targets=$(grep -cE '^build .*/CMakeFiles/[A-Za-z0-9_]+_vlm_check: phony ' "$_bdir/build.ninja")
        echo "CMAKE_KEYS=${#_keys[@]} NINJA_VLM_CHECK_TARGETS=$_check_targets UNWIRED=$_unwired"
        if [ "${#_keys[@]}" -eq 0 ] || [ "${#_keys[@]}" -ne "$_check_targets" ]; then
            echo "h359: key extraction / target count mismatch"
            _rc=4
        fi
        [ "$_unwired" -eq 0 ] || _rc=3
    fi
    exit "$_rc"
fi

# Host half: mount the tree read-only plus this script, run the inner half.
_run_configure() {
    local _arm="$1" _bdir="$2" _log="$_LOGD/h359_configure_$1.log" _rc
    echo "=== h359 configure arm=$_arm build=$_bdir ==="
    MSYS_NO_PATHCONV=1 docker run --rm \
        -v "$_DEV_N:/mnt/llama_cpp_mount:ro" \
        -v "$_SELF_N:/mnt/h359_probe.sh:ro" \
        "$_IMAGE" bash /mnt/h359_probe.sh __in_container "$_bdir" 2>&1 \
        | tee "$_log"
    _rc=${PIPESTATUS[0]}
    echo "[h359] arm=$_arm docker rc=$_rc (the log is judged, not the rc)"
    return "$_rc"
}

_judge_real() {
    local _arm="$1" _log="$_LOGD/h359_configure_$1.log" _bad=0 _line _k _n
    grep -q 'CONFIGURE_RC=0' "$_log" || { echo "[h359] FAIL($_arm): no CONFIGURE_RC=0"; _bad=1; }
    grep -q 'UNWIRED=0' "$_log" || { echo "[h359] FAIL($_arm): a key is unwired"; _bad=1; }
    grep -q 'CMake Error' "$_log" && { echo "[h359] FAIL($_arm): CMake Error in a real run"; _bad=1; }
    # Non-vacuity: the extraction must find the keys and they must match the
    # number of generated gate targets.
    _line=$(grep -m1 '^CMAKE_KEYS=' "$_log")
    _k=${_line#CMAKE_KEYS=}; _k=${_k%% *}
    _n=${_line#*NINJA_VLM_CHECK_TARGETS=}; _n=${_n%% *}
    case "$_k" in
        ''|0)
            echo "[h359] FAIL($_arm): key extraction found no vlm_pair keys"
            _bad=1 ;;
        *)
            if [ "$_k" != "$_n" ]; then
                echo "[h359] FAIL($_arm): CMAKE_KEYS=$_k != NINJA_VLM_CHECK_TARGETS=$_n"
                _bad=1
            fi ;;
    esac
    return "$_bad"
}

_judge_bogus() {
    local _log="$_LOGD/h359_configure_bogus.log" _bad=0
    grep -q "h359: vlm_pair key 'h359_bogus_key' has no 'h359_bogus_key-elf' target" "$_log" \
        || { echo "[h359] FAIL(bogus): the FATAL_ERROR text is absent"; _bad=1; }
    grep -q 'Configuring incomplete, errors occurred' "$_log" \
        || { echo "[h359] FAIL(bogus): configure did not stop"; _bad=1; }
    # the temporary key must be gone from the tree
    if [ "$(grep -c 'h359_bogus_key' "$_CMAKE")" -ne 0 ]; then
        echo "[h359] FAIL(bogus): h359_bogus_key still in the CMakeLists"
        _bad=1
    fi
    return "$_bad"
}

# Item 2: build the small graph driver against the staged artifacts and run it
# under the fake backend. No compile of the backend itself; the driver uses
# ggml_backend_graph_compute (not create_launcher/AUTO).
run_graph() {
    local _log="$_LOGD/h359_graph.log" _rc _rev
    _rev=$(git -C "$_DEV" rev-parse --short HEAD 2>/dev/null || echo unknown)
    echo "=== h359 graph proof: rev=$_rev build=$_BUILDER/build_gaudi ==="
    MSYS_NO_PATHCONV=1 docker run --rm \
        -v "$(_native "$_BUILDER/build_gaudi"):/mnt/build_gaudi:ro" \
        -v "$_DEV_N:/mnt/llama_cpp_mount:ro" \
        -v "$_GRAPH_SRC_N:/mnt/h359_graph_proof.cpp:ro" \
        "$_IMAGE" bash -c '
            set -e
            g++ -O2 -std=c++17 -I/mnt/llama_cpp_mount/ggml/include \
                -o /tmp/h359_graph /mnt/h359_graph_proof.cpp \
                -L/mnt/build_gaudi -Wl,-rpath,/mnt/build_gaudi \
                -lggml-gaudi -lggml -lggml-base -ldl -lpthread
            env -u GGML_GAUDI_LAUNCH -u GGML_GAUDI_Q4_KERNEL -u GGML_GAUDI_Q4_TOK_KERNEL \
                -u GGML_GAUDI_Q8_KERNEL -u GGML_GAUDI_Q6K_KERNEL -u GGML_GAUDI_SPLITK \
                -u GGML_GAUDI_D4 -u GGML_GAUDI_D4_Q4 -u GGML_GAUDI_D4_Q8 -u GGML_GAUDI_F16_GEMM \
                -u GGML_GAUDI_Q4_K -u GGML_GAUDI_Q5_K -u GGML_GAUDI_Q6_K -u GGML_GAUDI_IQ4_XS \
                -u GGML_GAUDI_MX_KERNEL -u GGML_GAUDI_IQX_KERNEL -u GGML_GAUDI_CLAIM_OFF \
                LD_LIBRARY_PATH=/mnt/build_gaudi \
                GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so \
                GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_DUMP_DESC=1 \
                /tmp/h359_graph
        ' 2>&1 | tee "$_log"
    _rc=${PIPESTATUS[0]}
    echo "[h359] graph docker rc=$_rc (the log is judged)"
    return "$_rc"
}

_judge_graph() {
    local _log="$_LOGD/h359_graph.log" _bad=0 _n
    for _n in ggml_add_bcast_f32 ggml_gemv_q4_0_lanes_tok_zw4_csplit \
              ggml_gemv_q8_0_lanes_bc ggml_gemv_q6_k_tok4_uj2; do
        grep -q "\[gaudi-desc\] mock hdr kernel=$_n " "$_log" \
            || { echo "[h359] FAIL(graph): no mock banner for $_n"; _bad=1; }
        if grep -q "gaudi-mock: no CPU compute for kernel $_n " "$_log"; then
            echo "[h359] FAIL(graph): fall-through warning for $_n"
            _bad=1
        fi
    done
    grep -q '\[H359 GRAPH\] OVERALL PASS' "$_log" \
        || { echo "[h359] FAIL(graph): driver did not report OVERALL PASS"; _bad=1; }
    return "$_bad"
}

_bad=0
case "$ARM" in
    real)  _run_configure real /tmp/h359_build_real; _judge_real real || _bad=1 ;;
    real2) _run_configure real2 /tmp/h359_build_real2; _judge_real real2 || _bad=1 ;;
    graph) run_graph; _judge_graph || _bad=1 ;;
    bogus)
        _bak="$(mktemp)"; cp "$_CMAKE" "$_bak"
        trap 'cp "$_bak" "$_CMAKE"; rm -f "$_bak"' EXIT INT TERM
        sed -i 's/foreach(entry "gemv_q4_k_lanes_tok4:60"/foreach(entry "h359_bogus_key:0" "gemv_q4_k_lanes_tok4:60"/' "$_CMAKE"
        grep -q 'h359_bogus_key' "$_CMAKE" || { echo "[h359] FAIL: bogus key not inserted"; exit 1; }
        _run_configure bogus /tmp/h359_build_bogus || true
        cp "$_bak" "$_CMAKE"; rm -f "$_bak"; trap - EXIT INT TERM
        _judge_bogus || _bad=1
        ;;
    all)
        _run_configure real /tmp/h359_build_real; _judge_real real || _bad=1
        _bak="$(mktemp)"; cp "$_CMAKE" "$_bak"
        trap 'cp "$_bak" "$_CMAKE"; rm -f "$_bak"' EXIT INT TERM
        sed -i 's/foreach(entry "gemv_q4_k_lanes_tok4:60"/foreach(entry "h359_bogus_key:0" "gemv_q4_k_lanes_tok4:60"/' "$_CMAKE"
        grep -q 'h359_bogus_key' "$_CMAKE" || { echo "[h359] FAIL: bogus key not inserted"; exit 1; }
        _run_configure bogus /tmp/h359_build_bogus || true
        cp "$_bak" "$_CMAKE"; rm -f "$_bak"; trap - EXIT INT TERM
        _judge_bogus || _bad=1
        _run_configure real2 /tmp/h359_build_real2; _judge_real real2 || _bad=1
        ;;
esac

if [ "$_bad" -eq 0 ]; then
    echo "[h359] OVERALL PASS ($ARM)"
else
    echo "[h359] OVERALL FAIL ($ARM)"
fi
exit "$_bad"
