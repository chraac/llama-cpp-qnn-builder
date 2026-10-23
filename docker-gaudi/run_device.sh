#!/bin/bash
# Remote card-host driver: syncs build_gaudi/ + this docker-gaudi/ dir to the Linux
# host that has the Gaudi card, runs the gaudi-device compose service there
# (builder image with the real libhl-thunk.so, --device /dev/accel passthrough),
# and fetches the commit-attributed run logs back into run_logs/gaudi/device/.
#
# Host/user/remote-dir are per-invocation args (same convention as the Vulkan
# remote-box skills) — nothing is hardcoded. The card host needs only Docker +
# the habanalabs KMD (suite 1.24.x DKMS, driver >= image version).
#
# Usage:
#   ./run_device.sh --host <user@host> [options]
#
#   --host <user@host>      SSH target with the card (required)
#   --remote-dir <dir>      remote working dir (default: ~/gaudi-device)
#   --backend <name>        TEST_BACKEND (default: GAUDI0)
#   --ops "OP1 OP2"         TEST_OPS filter (default: ADD)
#   --env VAR=VAL           extra env for the container (repeatable)
#   --stub                  run against the CI stub through the remote hop —
#                           validates the delivery mechanics pre-card (no
#                           /dev/accel needed on the host)
#   --shell                 drop into an interactive shell in the device
#                           container instead of running the test (bring-up
#                           rungs; combine with --stub for stub sessions)
#   -- <cmd>                run an arbitrary command in the container instead
#                           of the default test (e.g. -- ./gaudi-bringup smoke)
#
# Examples:
#   ./run_device.sh --host me@cardbox --stub                       # mechanics smoke
#   ./run_device.sh --host me@cardbox                              # GAUDI0 ADD on card
#   ./run_device.sh --host me@cardbox --env GGML_GAUDI_LAUNCH=hlthunk
#   ./run_device.sh --host me@cardbox -- ./gaudi-bringup smoke     # H3b rung 1

set -e

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_build_dir="$_script_dir/../build_gaudi"
_logs_dir="$_script_dir/../run_logs"

_host=''
_remote_dir='~/gaudi-device'
_backend='GAUDI0'
_ops='ADD'
_shell=0
_stub=0
_cmd=''
declare -a _envs=()

while (("$#")); do
    case "$1" in
        --host)       _host="$2"; shift 2 ;;
        --remote-dir) _remote_dir="$2"; shift 2 ;;
        --backend)    _backend="$2"; shift 2 ;;
        --ops)        _ops="$2"; shift 2 ;;
        --env)        _envs+=("$2"); shift 2 ;;
        --stub)       _stub=1; shift ;;
        --shell)      _shell=1; shift ;;
        --)           shift; _cmd="$*"; break ;;
        *) echo "Invalid option $1"; exit 1 ;;
    esac
done

if [ -z "$_host" ]; then
    echo "--host <user@host> is required"
    exit 1
fi
if [ ! -f "$_build_dir/test-backend-ops" ]; then
    echo "no test-backend-ops in $_build_dir — run docker_compose_compile.sh first"
    exit 1
fi

_ssh="ssh $_host"
_remote_logs="$_remote_dir/run_logs"

echo "host       : $_host"
echo "remote dir : $_remote_dir"
echo "backend    : $_backend (ops: $_ops)"
[ $_stub -eq 1 ] && echo "mode       : STUB (no /dev/accel needed)"

# 1) sync artifacts + compose definitions (Linux host keeps exec bits on bind
#    mounts, so no /tmp staging dance is needed there)
echo "--- syncing build_gaudi + docker-gaudi to the card host ---"
$_ssh "mkdir -p $_remote_dir/docker-gaudi $_remote_logs"
rsync -av --delete --delete-excluded '.*.swp' "$_build_dir/" "$_host:$_remote_dir/build_gaudi/"
rsync -av \
    "$_script_dir/docker-compose-run.yml" \
    "$_script_dir/run_in_container.sh" \
    "$_host:$_remote_dir/docker-gaudi/"

# 2) make sure the builder image is present (it is public on Docker Hub; CI
#    pulls the same tag — a fresh host pulls once, ~1.5 GB)
$_ssh "docker pull chraac/llama-cpp-gaudi-builder:latest >/dev/null 2>&1 || \
       echo 'WARN: docker pull failed — continuing with local image'"

# 3) run the device service
_run_envs="TEST_BACKEND=$_backend TEST_OPS=$_ops"
if [ $_stub -eq 1 ]; then
    _run_envs="$_run_envs GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1"
fi
for _e in "${_envs[@]:-}"; do
    [ -n "$_e" ] && _run_envs="$_run_envs $_e"
done

if [ $_shell -eq 1 ]; then
    echo "--- device container shell (exit to end) ---"
    $_ssh "cd $_remote_dir/docker-gaudi && env $_run_envs docker compose -f docker-compose-run.yml \
           --profile device run --rm gaudi-device bash"
    exit 0
fi

if [ -n "$_cmd" ]; then
    echo "--- running: $_cmd ---"
    $_ssh "cd $_remote_dir/docker-gaudi && env $_run_envs docker compose -f docker-compose-run.yml \
           --profile device run --rm -T gaudi-device bash -c 'cd /mnt/build_gaudi && LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $_cmd'"
    _status=$?
else
    echo "--- running test-backend-ops on the device host ---"
    $_ssh "cd $_remote_dir/docker-gaudi && env $_run_envs docker compose -f docker-compose-run.yml \
           --profile device run --rm --exit-code-from gaudi-device gaudi-device"
    _status=$?
fi

# 4) fetch logs back (commit-attributed names come from build_rev.txt via
#    run_in_container.sh; device runs land under run_logs/gaudi/device/)
echo "--- fetching logs ---"
mkdir -p "$_logs_dir/gaudi/device"
rsync -av "$_host:$_remote_logs/gaudi/" "$_logs_dir/gaudi/device/" 2>/dev/null || \
    echo "no remote logs to fetch"

if [ "${_status:-0}" -ne 0 ]; then
    echo "device run failed (exit $_status) — see run_logs/gaudi/device/"
    exit $_status
fi
echo "device run OK — logs in run_logs/gaudi/device/"
