#!/bin/bash
# Remote card-host driver: syncs build_gaudi/ (including any probe script copied
# into it) plus four files out of docker-gaudi/ — docker-compose-run.yml,
# docker-compose-profiling.yml, run_in_container.sh, p1_race.sh — to the Linux
# host that has the Gaudi card, runs the gaudi-device compose service there
# (builder image with the real libhl-thunk.so, --device /dev/accel passthrough),
# and fetches the commit-attributed run logs back into run_logs/gaudi/device/.
# A probe driver written under docker-gaudi/ is NOT shipped by this script; copy
# it into build_gaudi/ first (h347 paid for this with an exit-127 submit).
#
# Host/user/remote-dir are per-invocation args (same convention as the Vulkan
# remote-box skills) — nothing is hardcoded. The card host needs only Docker +
# the habanalabs KMD (suite 1.24.x DKMS, driver >= image version).
#
# Usage:
#   ./run_device.sh --host <user@host> [options]
#
#   --host <user@host>      SSH target with the card (required)
#   --pass <password>       SSH password (needs sshpass). Reuses one secret for
#                           ssh and rsync instead of retyping it. Passed via the
#                           SSHPASS environment (sshpass -e), so it does not
#                           appear in the process list. Env: GAUDI_DEVICE_PASS
#                           has the same effect without putting it in argv.
#   --remote-dir <dir>      remote working dir (default: ~/gaudi-device)
#   --build-dir <dir>       build tree to sync and run (default: ../build_gaudi
#                           next to this script; other values are resolved
#                           relative to docker-gaudi/ too). The remote name stays
#                           build_gaudi/ because docker-compose-run.yml mounts
#                           exactly that path — a separate tree (e.g. a
#                           profiling build) needs no compose change.
#   --backend <name>        TEST_BACKEND (default: GAUDI0)
#   --ops "OP1 OP2"         TEST_OPS filter (default: ADD)
#   --params <regex>        test-backend-ops -p parameter filter regex (default: $TEST_PARAMS or unset)
#   --env VAR=VAL           extra env for the container (repeatable)
#   --stub                  run against the CI stub through the remote hop —
#                           validates the delivery mechanics pre-card (no
#                           /dev/accel needed on the host)
#   --profiling             add docker-compose-profiling.yml (CAP_PERFMON on the
#                           device service for perf inside the container)
#   --shell                 drop into an interactive shell in the device
#                           container instead of running the test (bring-up
#                           rungs; combine with --stub for stub sessions)
#   --push-models <file>    copy models/<file> (repo-root models dir) to the
#                           card's build_gaudi/models/ once. Models are excluded
#                           from the ordinary sync: they are ~15-30 GB each and
#                           re-streaming them per run is what starved the card
#                           host of memory (2026-10-30). Repeatable.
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
_pass="${GAUDI_DEVICE_PASS:-}"
_remote_dir='~/gaudi-device'
_backend='GAUDI0'
_ops='ADD'
_params="${TEST_PARAMS:-}"
_shell=0
_stub=0
_profiling=0
_sync_check=0
_cmd=''
declare -a _envs=()
declare -a _models=()

while (("$#")); do
    case "$1" in
        --host)       _host="$2"; shift 2 ;;
        --pass)       _pass="$2"; shift 2 ;;
        --remote-dir) _remote_dir="$2"; shift 2 ;;
        --build-dir)
            # Resolved like the default ($_script_dir/../build_gaudi): a relative
            # value is relative to docker-gaudi/, an absolute one is used as is.
            case "$2" in
                /*|[A-Za-z]:[\\/]*) _build_dir="$2" ;;
                *) _build_dir="$_script_dir/$2" ;;
            esac
            _build_dir="${_build_dir%/}"
            # normalise a lingering /./ so the printed path matches what is synced
            if [ -d "$_build_dir" ]; then
                _build_dir="$(cd "$_build_dir" && pwd)"
            fi
            shift 2 ;;
        --backend)    _backend="$2"; shift 2 ;;
        --ops)        _ops="$2"; shift 2 ;;
        --params)     _params="$2"; shift 2 ;;
        --env)        _envs+=("$2"); shift 2 ;;
        --push-models) _models+=("$2"); shift 2 ;;
        --sync-check) _sync_check=1; shift ;;
        --stub)       _stub=1; shift ;;
        --profiling)  _profiling=1; shift ;;
        --shell)      _shell=1; shift ;;
        --)           shift; _cmd="$*"; break ;;
        *) echo "Invalid option $1"; exit 1 ;;
    esac
done

if [ -z "$_host" ]; then
    echo "--host <user@host> is required"
    exit 1
fi
# Models are resolved against the selected build tree's parent (the project
# root for the default ../build_gaudi and for any sibling output tree), so a
# second build dir still pushes from one repo models/ dir.
_models_dir="$(dirname "$_build_dir")/models"
if [ ! -f "$_build_dir/test-backend-ops" ]; then
    echo "no test-backend-ops in $_build_dir — run docker_compose_compile.sh first"
    exit 1
fi

# ssh transport: key/agent by default, sshpass when a password is supplied.
# SSHPASS (not -p) keeps the secret out of the process list; rsync gets the same
# wrapper through -e so both hops authenticate identically.
_ssh_cmd='ssh'
if [ -n "$_pass" ]; then
    if ! command -v sshpass >/dev/null 2>&1; then
        echo "--pass requires sshpass (apt-get install sshpass; on Windows use WSL or SSH keys)"
        exit 1
    fi
    export SSHPASS="$_pass"
    _ssh_cmd='sshpass -e ssh'
fi
_ssh="$_ssh_cmd $_host"

# Resolve the remote working dir to an absolute path once, creating it.
# Why: rsync's remote process inherits the ssh login cwd, and if that directory
# was removed between invocations the receiver dies with
#   rsync: [Receiver] getcwd(): No such file or directory (2)
# (util1.c). An absolute destination plus `cd /` in --rsync-path (below) makes
# the sync independent of whatever cwd the login gives us.
if ! _remote_dir_abs="$($_ssh "mkdir -p $_remote_dir && cd $_remote_dir && pwd" 2>/dev/null)"; then
    _remote_dir_abs=''
fi
if [ -z "$_remote_dir_abs" ]; then
    echo "cannot create/resolve the remote dir '$_remote_dir' on $_host"
    exit 1
fi
_remote_dir="$_remote_dir_abs"
_remote_logs="$_remote_dir/run_logs"

# sync over ssh; the dev box (Git Bash) has no rsync, so fall back to a
# tar-pipe. NB: remote paths expand ~ remotely (unquoted); Windows tar drops
# exec bits — chmod the extracted tree afterwards.
#
# Handles single files too: the compose/script files are synced one at a time.
# A file must NOT get the directory forms (`src/`, `dst/`, `--delete`) — rsync
# then treats it as a directory and fails with "Not a directory". This path is
# only reachable where rsync exists (WSL/Linux); Git Bash silently used the
# tar fallback, which is why it went unnoticed.
_sync_to() { # _sync_to <local-path> <remote-path>
    local src="${1%/}" dst="${2%/}"
    if command -v rsync >/dev/null 2>&1; then
        # `cd /` before the remote rsync keeps the receiver's cwd on a directory
        # that always exists, so a deleted login/subdir cwd cannot fail the sync
        # with "getcwd(): No such file or directory". Destinations are absolute
        # (_remote_dir is resolved once above), so the cwd is not load-bearing.
        if [ -d "$src" ]; then
            if rsync -av -e "$_ssh_cmd" --rsync-path='cd / && rsync' --delete \
                    --exclude='.*.swp' --exclude='models' "$src/" "$_host:$dst/"; then
                return
            fi
        else
            if rsync -av -e "$_ssh_cmd" --rsync-path='cd / && rsync' "$src" "$_host:$dst"; then
                return
            fi
        fi
        # An rsync-specific failure must not end the round: fall through to the
        # tar pipe the Windows/Git-Bash path already uses. A real transport fault
        # fails there too, and the caller still sees the error.
        echo "rsync push to $_host:$dst failed; retrying over the tar pipe" >&2
    fi
    # The model GGUFs are the card host's own copy (see --push-models); they must
    # never be re-streamed here. A 43 GB models/ tree inside build_gaudi/ made
    # every invocation push it over the tar fallback (no rsync on Git Bash),
    # which filled the 16 GB host's page cache and made the *next*
    # hlthunk_device_memory_alloc fail -- the "transient wedge" of 2026-10-30.
    #
    # The archive carries the SOURCE's basename, but the destination may be a
    # differently named path (--build-dir a prof tree: src build_gaudi_prof ->
    # dst build_gaudi/, the only name compose mounts). Extract, then rename the
    # top-level entry to the DESTINATION's basename so the remote name is what
    # the container sees.
    local dst_parent="$(dirname "$dst")" dst_name="$(basename "$dst")"
    local src_name="$(basename "$src")"
    # Cross-name swap (--build-dir a prof tree): the destination is renamed
    # aside, the new tree takes its place, and the destination's models/ (the
    # card host's own GGUFs, excluded from every sync by design) is carried
    # over from the aside copy. The aside copy stays on any failure, so the
    # remote keeps a usable build_gaudi/; only a fully successful swap deletes
    # it. A stale .old from an earlier failed run is restored first if the
    # destination is missing, otherwise dropped.
    local _swap=''
    if [ "$src_name" != "$dst_name" ]; then
        local _d="$dst_parent/$dst_name" _o="$dst_parent/$dst_name.old" _s="$dst_parent/$src_name"
        _swap=" && { if [ -e $_o ]; then if [ -d $_d ]; then rm -rf $_o; else mv $_o $_d || exit 1; fi; fi; }"
        _swap="$_swap && if [ -d $_d ]; then mv $_d $_o || exit 1; fi"
        _swap="$_swap && { mv $_s $_d || { [ -d $_o ] && mv $_o $_d; exit 1; }; }"
        _swap="$_swap && if [ -d $_o/models ]; then [ -e $_d/models ] && rm -rf $_d/models; mv $_o/models $_d/models || exit 1; fi"
        _swap="$_swap && rm -rf $_o"
    fi
    # The swap runs BEFORE the chmod: until the mv runs, $dst_parent/$dst_name
    # may not exist, and a failing chmod would abort the chain under `set -e`.
    # The chmod is best-effort: models/ is excluded from the sync, so a GGUF a
    # previous container wrote as root stays root-owned and is not ours to
    # chmod -- aborting the whole round on that would be a false failure.
    tar -C "$(dirname "$src")" --exclude="$src_name/models" -cf - "$src_name" \
        | $_ssh "mkdir -p $dst_parent && tar -C $dst_parent -xf -$_swap && { chmod -R +x $dst_parent/$dst_name 2>/dev/null || true; }"
}
_sync_from() { # _sync_from <remote-path> <local-path>: remote contents land in local
    local rmt="${1%/}"
    if command -v rsync >/dev/null 2>&1; then
        if rsync -av -e "$_ssh_cmd" --rsync-path='cd / && rsync' "$_host:$rmt/" "$2/"; then
            return
        fi
        echo "rsync pull from $_host:$rmt failed; retrying over the tar pipe" >&2
    fi
    local rmt_parent="$(dirname "$rmt")" rmt_name="$(basename "$rmt")"
    $_ssh "tar -C $rmt_parent -cf - $rmt_name" | tar -C "$2" --strip-components=1 -xf -
}

echo "host       : $_host"
echo "remote dir : $_remote_dir"
echo "build dir  : $_build_dir (remote name: build_gaudi/)"
echo "backend    : $_backend (ops: $_ops)"
[ $_stub -eq 1 ] && echo "mode       : STUB (no /dev/accel needed)"

# 1) sync artifacts + compose definitions (Linux host keeps exec bits on bind
#    mounts, so no /tmp staging dance is needed there)
#
# --sync-check: skip the ~150 MB re-stream when the build tree is byte-identical
# to the one already on the card. The digest is (relative path, size, mtime) over
# every file, so a rebuild, a deleted artifact or a re-copied probe script all
# change it; the stamp lives on the card so a fresh host always syncs. Any
# failure to compute or read the digest falls through to the ordinary sync.
if [ "$_sync_check" = 1 ]; then
    # the tree AND the three files synced alongside it: a compose edit must not be
    # masked by an unchanged build tree
    _tree_hash=$( { ( cd "$_build_dir" && find . -type f -printf '%P %s %T@\n' )
                    md5sum "$_script_dir/docker-compose-run.yml" \
                           "$_script_dir/docker-compose-profiling.yml" \
                           "$_script_dir/run_in_container.sh" \
                           "$_script_dir/p1_race.sh" 2>/dev/null; } 2>/dev/null \
                  | LC_ALL=C sort | md5sum 2>/dev/null | awk '{print $1}' ) || _tree_hash=''
    _got_hash=$($_ssh "cat $_remote_dir/.sync_hash" 2>/dev/null || true)
    if [ -n "$_tree_hash" ] && [ "$_tree_hash" = "$_got_hash" ]; then
        echo "--- build tree unchanged ($_tree_hash) — skipping the sync ---"
        _skip_sync=1
    fi
fi
if [ "${_skip_sync:-0}" != 1 ]; then
echo "--- syncing build_gaudi + docker-gaudi to the card host ---"
$_ssh "mkdir -p $_remote_dir/docker-gaudi $_remote_logs"
_sync_to "$_build_dir/" "$_remote_dir/build_gaudi/"
for _f in docker-compose-run.yml docker-compose-profiling.yml run_in_container.sh; do
    _sync_to "$_script_dir/$_f" "$_remote_dir/docker-gaudi/$_f"
done
# the determinism gate lives in the repo (docker-gaudi/p1_race.sh) so it is
# versioned; build_gaudi/ is ignored, and an untracked copy of the gate drifting
# on the card host is exactly how a stale script survives a rewrite. It runs
# from /mnt/build_gaudi (the only mount the device service has for scripts).
_sync_to "$_script_dir/p1_race.sh" "$_remote_dir/build_gaudi/p1_race.sh"
if [ -n "${_tree_hash:-}" ]; then
    $_ssh "printf %s $_tree_hash > $_remote_dir/.sync_hash" 2>/dev/null || true
fi
fi
# models are opt-in: the card keeps its own copy under build_gaudi/models/ and
# the ordinary sync excludes it (see _sync_to)
for _m in "${_models[@]:-}"; do
    [ -n "$_m" ] || continue
    echo "--- pushing model $_m ---"
    _sync_to "$_models_dir/$(basename "$_m")" "$_remote_dir/build_gaudi/models/$(basename "$_m")"
done
# 2) make sure the builder image is present (it is public on Docker Hub; CI
#    pulls the same tag — a fresh host pulls once, ~1.5 GB)
$_ssh "docker pull chraac/llama-cpp-gaudi-builder:latest >/dev/null 2>&1 || \
       echo 'WARN: docker pull failed — continuing with local image'"

# 3) run the device service
# NB the ops list can carry spaces ('MUL_MAT ADD'): the assignment must reach
# the remote shell as ONE argv, so it is single-quoted inside the ssh command
# string (both invocations below expand through a shell).
_run_envs="TEST_BACKEND=$_backend 'TEST_OPS=$_ops'"
if [ $_stub -eq 1 ]; then
    _run_envs="$_run_envs GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1"
fi
for _e in "${_envs[@]:-}"; do
    [ -n "$_e" ] && _run_envs="$_run_envs $_e"
done

# Real-device runs must use the hlthunk launcher. The AUTO default is the mock,
# which only records launches and computes NOTHING, so every `-- <cmd>` e2e run
# (llama-bench/llama-cli) has silently measured a no-compute pipeline while the
# test-backend-ops path set this in run_in_container.sh. Stub runs keep the
# mock + GGML_GAUDI_STUB_COMPUTE so they compute. An explicit
# --env GGML_GAUDI_LAUNCH=... still wins.
if [ $_stub -eq 0 ]; then
    case " $_run_envs " in
        *" GGML_GAUDI_LAUNCH="*) ;;
        *) _run_envs="$_run_envs GGML_GAUDI_LAUNCH=hlthunk" ;;
    esac
fi

# test-backend-ops -p parameter filter regex passed via compose run -e so
# docker-compose-run.yml needs no allowlist entry. Single-quoted on remote shell;
# reject embedded single quotes explicitly rather than mis-splitting the regex.
_params_cargs=""
if [ -n "$_params" ]; then
    case "$_params" in
        *"'"*) echo "--params regex must not contain a single quote" >&2; exit 2 ;;
    esac
    _params_cargs="-e 'TEST_PARAMS=$_params'"
fi

if [ $_shell -eq 1 ]; then
    echo "--- device container shell (exit to end) ---"
    _compose_files="-f docker-compose-run.yml"
    [ "$_profiling" = 1 ] && _compose_files="$_compose_files -f docker-compose-profiling.yml"
    $_ssh "cd $_remote_dir/docker-gaudi && env $_run_envs docker compose $_compose_files \
           --profile device run --rm gaudi-device bash"
    exit 0
fi
_compose_files="-f docker-compose-run.yml"
[ "$_profiling" = 1 ] && _compose_files="$_compose_files -f docker-compose-profiling.yml"

if [ -n "$_cmd" ]; then
    echo "--- running: $_cmd ---"
    # rung output is evidence: capture it in a commit-attributed log the fetch
    # step can pick up (run_in_container.sh only writes logs for its own test
    # path).
    #
    # h1165 -- the TEARDOWN HANG fix. This used to be
    #     ... $_cmd 2>&1 | tee $_log; exit ${PIPESTATUS[0]}
    # Every probe that backgrounds a helper (`( sleep N; kill ... ) &`, a
    # sampler, a watchdog) made an orphan inherit the probe's stdout -- the
    # write end of tee's stdin pipe. The probe's own main flow returns and
    # `bash -c` reaches `exit`, but tee never sees EOF while that orphan lives,
    # so the pipeline never finishes, `bash -c` never exits, and
    # `docker compose run` hangs Up after "done" (h1150/h1154/h1156).
    #
    # The pipe is the defect, not the probe: tee cannot EOF while ANY writer is
    # alive. So drop the pipe. The probe is backgrounded writing straight to the
    # log FILE (a file fd never blocks the shell); `wait` waits for the probe
    # alone, not its orphaned helpers; a `tail -f` gives the same live stream
    # the tee did; and when the container's PID 1 exits, Docker reaps the
    # leftover helpers. Output is complete in the file and (bar a tail race for
    # the last buffered bytes) on stdout. h1150's local `>/dev/null 2>&1` on its
    # watchdog is the same discipline, now enforced for every probe here.
    _cmd_log_name="$(printf '%s' "$_cmd" | tr ' /' '__')"
    # h280: capture the status with `|| _status=$?`. `set -e` (line 50) would
    # otherwise abort the script on the failing ssh, so the fetch below would
    # never run and the commit-attributed log would stay remote-only (h276 had
    # to scp one back by hand).
    _status=0
    $_ssh "cd $_remote_dir/docker-gaudi && env $_run_envs docker compose $_compose_files \
           --profile device run --rm -T $_params_cargs gaudi-device bash -c 'cd /mnt/build_gaudi || exit 1; \
           _rev=\$(cat build_rev.txt 2>/dev/null || echo unknown); \
           mkdir -p \$RUN_LOG_PATH/gaudi; \
           _log=\$RUN_LOG_PATH/gaudi/${_cmd_log_name}.\$_rev.log; echo log file: \$_log; \
           : > \$_log; \
           tail -n +1 -f \$_log & _t=\$!; \
           LD_LIBRARY_PATH=/mnt/build_gaudi:\$LD_LIBRARY_PATH $_cmd > \$_log 2>&1 & _p=\$!; \
           wait \$_p; _rc=\$?; \
           sleep 0.3; kill \$_t 2>/dev/null; wait \$_t 2>/dev/null; \
           exit \$_rc'" \
        || _status=$?
else
    echo "--- running test-backend-ops on the device host ---"
    # `run --rm` already propagates the container's exit status; --exit-code-from
    # is an `up` flag and recent compose builds reject it on `run`
    # h280: same `set -e` capture fix as the `-- <cmd>` block above.
    _status=0
    $_ssh "cd $_remote_dir/docker-gaudi && env $_run_envs docker compose $_compose_files \
           --profile device run --rm -T $_params_cargs gaudi-device" \
        || _status=$?
fi

# 4) fetch logs back (commit-attributed names come from build_rev.txt via
#    run_in_container.sh; device runs land under run_logs/gaudi/device/)
echo "--- fetching logs ---"
mkdir -p "$_logs_dir/gaudi/device"
if $_ssh "test -d $_remote_logs/gaudi" 2>/dev/null; then
    _sync_from "$_remote_logs/gaudi/" "$_logs_dir/gaudi/device/" || \
        echo "no remote logs to fetch"
else
    echo "no remote logs to fetch"
fi

if [ "${_status:-0}" -ne 0 ]; then
    echo "device run failed (exit $_status) — see run_logs/gaudi/device/"
    exit $_status
fi
echo "device run OK — logs in run_logs/gaudi/device/"
