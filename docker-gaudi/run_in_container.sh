#!/bin/bash
# In-container run/test driver: executes test-backend-ops from the mounted build dir.
# TEST_BACKEND selects the ggml backend (CPU today, GAUDI0 once the backend lands);
# TEST_OPS optionally filters ops, e.g. TEST_OPS="ADD MUL_MAT";
# TEST_MODE picks the test-backend-ops subcommand (default "test"; "perf" for
# the §27.6 bandwidth claim — perf is a subcommand, not a flag).
# TEST_PARAMS optionally sets the test-backend-ops -p parameter filter regex
# (passed via run_device.sh --params or compose run -e, e.g. ^(?!.*n=1572864,).*$).

echo "EXEC_MOUNT_POINT: $EXEC_MOUNT_POINT"
echo "RUN_LOG_PATH: $RUN_LOG_PATH"
echo "TEST_BACKEND: $TEST_BACKEND"
echo "TEST_OPS: $TEST_OPS"
echo "TEST_MODE: ${TEST_MODE:-test}"
echo "TEST_PARAMS: ${TEST_PARAMS:-}"

cd "$EXEC_MOUNT_POINT"

export LD_LIBRARY_PATH="${EXEC_MOUNT_POINT}:${LD_LIBRARY_PATH}"

# Stage to container-local storage: the bind mount may not carry the executable
# bit (Docker Desktop/Windows). Logs are commit-attributed (build_rev.txt from
# the build container — the run container does not mount the repo) under a
# gaudi/ subdir, matching the Hexagon/Vulkan run_logs convention; the file name
# keeps the gaudi- prefix to avoid colliding with the QNN stack's logs on
# case-insensitive filesystems.
_op_args=""
if [ -n "$TEST_OPS" ]; then
    # test-backend-ops takes ONE -o with a comma-separated list; repeated -o
    # overwrites, so the old loop silently ran only the last op (a five-op
    # filter reported the last op's case count and looked green).
    _ops_csv="$(printf '%s' "$TEST_OPS" | tr -s ' ' ',' | sed 's/^,//; s/,$//')"
    _op_args="-o ${_ops_csv}"
fi

_mode="test"
if [ -n "$TEST_MODE" ]; then
    _mode="$TEST_MODE"
fi

_build_rev="$(cat "$EXEC_MOUNT_POINT/build_rev.txt" 2>/dev/null || echo unknown)"
mkdir -p "$RUN_LOG_PATH/gaudi"
_log_file="$RUN_LOG_PATH/gaudi/test-backend-ops-gaudi-${TEST_BACKEND}.${_build_rev}.log"
if [ "$_mode" != "test" ]; then
    _log_file="$RUN_LOG_PATH/gaudi/test-backend-ops-${_mode}-gaudi-${TEST_BACKEND}.${_build_rev}.log"
fi
echo "log file: $_log_file"

# GAUDI backends run against the CI stub (no hardware): point the shim at it
# and let the mock launcher CPU-compute the claimed ops (design-notes §6)
case "$TEST_BACKEND" in
    GAUDI*)
        if [ -n "$GGML_GAUDI_FAKE" ]; then
            # explicit stub request (CI / run_device.sh --stub): mock launcher
            export GGML_GAUDI_STUB_COMPUTE=1
            echo "GGML_GAUDI_FAKE: $GGML_GAUDI_FAKE"
            echo "GGML_GAUDI_STUB_COMPUTE: $GGML_GAUDI_STUB_COMPUTE"
        else
            # no stub: run against the real card through hlthunk (§24)
            export GGML_GAUDI_LAUNCH=hlthunk
            export GGML_GAUDI_KERNEL_PATH="$EXEC_MOUNT_POINT/kernels"
            echo "real device: GGML_GAUDI_LAUNCH=$GGML_GAUDI_LAUNCH kernels=$GGML_GAUDI_KERNEL_PATH"
        fi
        ;;
esac

cp ./test-backend-ops /tmp/test-backend-ops
chmod +x /tmp/test-backend-ops
_param_args=()
if [ -n "${TEST_PARAMS:-}" ]; then
    _param_args=(-p "$TEST_PARAMS")
fi
/tmp/test-backend-ops "$_mode" -b "$TEST_BACKEND" $_op_args "${_param_args[@]}" >"$_log_file" 2>&1
_status=$?

tail -n 20 "$_log_file"

if [ $_status -ne 0 ]; then
    echo "test-backend-ops failed (exit $_status), see $_log_file"
    exit $_status
fi

# `perf` exits 0 even when it measured NOTHING: an unsupported shape is just
# listed, and a device allocation failure ("hlthunk_device_memory_alloc
# failed") makes each case skip while the suite still reports OK. A perf run
# with no "runs -" line is therefore a silent no-op, not a pass — seen on the
# card 2026-10-29 when a leftover device allocation exhausted memory. Gate on
# the result lines so it cannot pass again.
if [ "$_mode" = "perf" ]; then
    _runs=$(grep -c 'runs -' "$_log_file")
    if [ "$_runs" -eq 0 ]; then
        echo "test-backend-ops perf produced NO timing lines — the suite did not measure anything"
        echo "  (usually device memory: check the log for 'alloc failed', and that no other"
        echo "   process holds the card), see $_log_file"
        exit 1
    fi
    if grep -q 'alloc failed' "$_log_file"; then
        echo "test-backend-ops perf hit device allocation failures mid-run — timings are partial"
        echo "  ($_runs timing lines before the failure), see $_log_file"
        exit 1
    fi
    echo "perf: $_runs timing line(s)"
fi

echo "test passed, log: $_log_file"
