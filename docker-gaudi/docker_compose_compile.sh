#!/bin/bash
# Host-side wrapper: builds the gaudi builder images and runs the compile service.
#
# Usage:
#   ./docker_compose_compile.sh [--rebuild] [--debug] [--gaudi] [--no-gaudi]
#                               [--no-kernels] [--repo-dir <dir>] [--targets <targets>]
#                               [--cmake-options <opts>] [--run-tests]
#
#   --rebuild         clean rebuild of the llama.cpp build dir
#   --debug           Debug build type (default Release)
#   --gaudi           pass -DGGML_GAUDI=on (default; gaudi is on unless --no-gaudi)
#   --no-gaudi        build without -DGGML_GAUDI (gating proof / CPU-only smoke)
#   --no-kernels      skip the TPC kernels + sim/CB gtest targets (GAUDI_KERNELS=0)
#   --repo-dir        llama.cpp checkout to build (default: ../../llama.cpp — the
#                     gaudi dev repo, NOT this wrapper repo's submodule)
#   --output          artifact dir (default: ../build_gaudi); a second tree
#                     (e.g. ../build_gaudi_cpu) keeps a --no-gaudi build from
#                     overwriting the card build
#   --targets         cmake --build targets (default: "test-backend-ops llama-cli llama-bench")
#   --cmake-options   extra cmake defines, e.g. "-DLLAMA_SANITIZE_ADDRESS=on"
#   --run-tests       after building, run docker_compose_run_test.sh -b CPU
#   --ctest           after building, run the kernel gate selftests under ctest
#   --asan-sims       h312: ASAN gate over the sim subset (both sanitizer
#                     options; green sims + the DISABLED_ overrun case must
#                     abort). Defaults output to ../build_gaudi_asan so the
#                     card build is never overwritten.
#   --skip-gates      h440: skip the host gate set (check_gates.sh). The gate
#                     runs by default for a ggml-gaudi build and fails the
#                     build BEFORE the container starts.

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
_llama_cpp_repo_dir="$_script_dir/../../llama.cpp"
_llama_cpp_output_dir="$_script_dir/../build_gaudi"
_gaudi_image='chraac/llama-cpp-gaudi-builder:latest'
_rebuild=0
_build_type='Release'
_user_id=$(id -u)
_enable_ggml_gaudi=1
_enable_gaudi_kernels=1
_run_ctest=0
_build_targets='test-backend-ops llama-cli llama-bench'
_build_options='-DLLAMA_CURL=off -DLLAMA_BUILD_WEBUI=off'
_run_backend_tests=0
_asan_sims=0
_run_gates=1
_output_set=0

# Parse command-line arguments
while (("$#")); do
    case "$1" in
        -r | --rebuild)
            _rebuild=1
            shift
        ;;
        -d | --debug)
            _build_type='Debug'
            shift
        ;;
        --gaudi)
            _enable_ggml_gaudi=1
            shift
        ;;
        --no-gaudi)
            _enable_ggml_gaudi=0
            shift
        ;;
        --no-kernels)
            _enable_gaudi_kernels=0
            shift
        ;;
        --repo-dir)
            _llama_cpp_repo_dir="$2"
            shift 2
        ;;
        --output)
            _llama_cpp_output_dir="$2"
            _output_set=1
            shift 2
        ;;
        --targets)
            _build_targets="$2"
            shift 2
        ;;
        --cmake-options)
            _build_options="$2"
            shift 2
        ;;
        --run-tests)
            _run_backend_tests=1
            shift
        ;;
        --ctest)
            _run_ctest=1
            shift
        ;;
        --asan-sims)
            _asan_sims=1
            shift
        ;;
        --skip-gates)
            _run_gates=0
            shift
        ;;
        *) # preserve positional arguments
            echo "Invalid option $1"
            exit 1
        ;;
    esac
done

if [ ! -d "$_llama_cpp_repo_dir" ]; then
    echo "repo dir '$_llama_cpp_repo_dir' does not exist (override with --repo-dir)"
    exit 1
fi
_llama_cpp_repo_dir="$(cd "$_llama_cpp_repo_dir" && pwd)"
_repo_git_hash=$(git -C "$_llama_cpp_repo_dir" rev-parse --short HEAD)

# h312: the ASAN sim gate needs the kernels + sim targets, and must not land in
# the card build tree (ASAN binaries there would be shipped to the card).
if [ "$_asan_sims" -eq 1 ]; then
    _enable_ggml_gaudi=1
    _enable_gaudi_kernels=1
    if [ "$_output_set" -eq 0 ]; then
        _llama_cpp_output_dir="$_script_dir/../build_gaudi_asan"
    fi
fi

mkdir -p "$_llama_cpp_output_dir"

echo "------------------------------------------------------------"
echo "script_dir: $_script_dir"
echo "repo_dir: $_llama_cpp_repo_dir"
echo "repo_revision: $_repo_git_hash"
echo "output_dir: $_llama_cpp_output_dir"
echo "build_type: $_build_type"
echo "build_targets: $_build_targets"
echo "rebuild: $_rebuild"
echo "enable_ggml_gaudi: $_enable_ggml_gaudi"
echo "cmake_options: $_build_options"
echo "gaudi_image: $_gaudi_image"
echo "------------------------------------------------------------"

# h1348: a second tree (--output) carries its own kernel objects and staged
# spill reports. The host gate set reads <builder>/build_gaudi/kernels unless
# BUDGET_CENSUS_DIR / SPILL_REPORT_DIR say otherwise, so a populated second tree
# passed the full gate set only when both were pointed at it by hand (h1345).
# Point them at this build's own tree when it already holds staged reports; a
# fresh tree keeps today's default (the chicken-and-egg of a new spill-budget
# row, which needs one staging build, is unchanged).
if [ "$_run_gates" -eq 1 ] && ls "$_llama_cpp_output_dir/kernels"/*.spill.txt >/dev/null 2>&1; then
    export BUDGET_CENSUS_DIR="${BUDGET_CENSUS_DIR:-$_llama_cpp_output_dir/kernels}"
    export SPILL_REPORT_DIR="${SPILL_REPORT_DIR:-$_llama_cpp_output_dir/kernels}"
    echo "census dirs: $BUDGET_CENSUS_DIR"
fi

# h440: the card-free host gate set runs BEFORE the container, so a drifted
# probe registry / manifest / compose-forwarding surface fails the build here
# instead of producing a build that looks green. It also runs the checker's
# self-test (a planted bogus knob must exit 1), so a vacuous gate cannot pass.
# Skipped for a --no-gaudi build or a tree without the gaudi probe registry.
if [ "$_run_gates" -eq 1 ] && [ "$_enable_ggml_gaudi" -eq 1 ]; then
    if [ -f "$_llama_cpp_repo_dir/ggml/src/ggml-gaudi/tests/probe_bodies.def" ]; then
        if ! bash "$_script_dir/check_gates.sh" --dev "$_llama_cpp_repo_dir" \
                --builder "$_script_dir/.."; then
            echo "gate set failed (see above) — build not started; pass --skip-gates to bypass"
            exit 1
        fi
    else
        echo "gate set: no ggml-gaudi probe registry in $_llama_cpp_repo_dir (skipped)"
    fi
fi

_start_time=$(date +%s)

set -e

pushd "$_script_dir"

# run the compile service — consumes the prebuilt image (build it manually
# with build_image.sh; nothing here rebuilds it)
export LLAMA_CPP_REPO=$_llama_cpp_repo_dir
export OUTPUT_PATH=$_llama_cpp_output_dir
export BUILD_TYPE=$_build_type
export SHOULD_REBUILD=$_rebuild
export HOST_USER_ID=$_user_id
export GGML_GAUDI=$_enable_ggml_gaudi
export GAUDI_KERNELS=$_enable_gaudi_kernels
export GAUDI_CTEST=$_run_ctest
export GAUDI_ASAN_SIMS=$_asan_sims
export SIM_ACT_SLACK=${SIM_ACT_SLACK:-0}
export BUILD_TARGETS=$_build_targets
export CMAKE_EXTRA_BUILD_OPTIONS=$_build_options

_compose_command='docker compose -f docker-compose-compile.yml'
$_compose_command up --exit-code-from gaudi-build
_build_end=$(date +%s)

set +e

popd

if [ $_run_backend_tests -eq 1 ]; then
    # h785: the test run's status is the script's status — a red gaudi suite
    # must fail the build instead of printing "All succeeded" over it. The
    # in-container loop already exits 1 on a red gtest and run_test.sh already
    # propagates it; this outer wrapper used to throw that status away.
    bash "$_script_dir/docker_compose_run_test.sh" -b CPU || exit 1
fi

_run_test_end=$(date +%s)

_total_build_time=$((($_build_end - $_start_time)))
echo "Total build time: $(($_total_build_time / 60)) min $(($_total_build_time % 60)) sec"
# a test that did not run has no test time
if [ $_run_backend_tests -eq 1 ]; then
    _total_test_time=$((($_run_test_end - $_build_end)))
    echo "Total test time: $(($_total_test_time / 60)) min $(($_total_test_time % 60)) sec"
fi
echo "All succeeded, build: ${_build_type}, gaudi: $_enable_ggml_gaudi, revision: $_repo_git_hash"
