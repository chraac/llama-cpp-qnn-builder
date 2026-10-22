#!/bin/bash
# Host-side wrapper: runs test-backend-ops inside the gaudi-run container against
# the binaries in ../build_gaudi.
#
# Usage:
#   ./docker_compose_run_test.sh [-b <backend>] [-o "OP1 OP2"]
#
#   -b | --backend   ggml backend name (default: CPU; GAUDI0 once the backend lands)
#   -o | --ops       op filter list, e.g. "ADD MUL_MAT" (default: all ops)

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
_run_logs_dir="$_script_dir/../run_logs"
_test_backend='CPU'
_test_ops=''

# Parse command-line arguments
while (("$#")); do
    case "$1" in
        -b | --backend)
            _test_backend="$2"
            shift 2
        ;;
        -o | --ops)
            _test_ops="$2"
            shift 2
        ;;
        *) # preserve positional arguments
            echo "Invalid option $1"
            exit 1
        ;;
    esac
done

if [ ! -f "$_script_dir/../build_gaudi/test-backend-ops" ]; then
    echo "no test-backend-ops in ../build_gaudi — run docker_compose_compile.sh first"
    exit 1
fi

mkdir -p "$_run_logs_dir/gaudi"
pushd "$_script_dir"

export TEST_BACKEND="$_test_backend"
export TEST_OPS="$_test_ops"

_extra_args='--exit-code-from gaudi-run'
_compose_command='docker compose -f docker-compose-run.yml'
$_compose_command up $_extra_args

# check return code
if [ $? -ne 0 ]; then
    echo -e "\e[31mTest failed!\e[0m"
    popd
    exit 1
fi

echo -e "\e[32mTest passed!\e[0m"

popd
