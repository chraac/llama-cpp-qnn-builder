#!/bin/bash
# h1506_dflash_pilot.sh -- h1507 DFlash2 bounded card pilot: PROCESS LIFECYCLE ONLY.
#
# ============================================================================
# ARCHITECTURE: this script owns the process lifecycle ONLY (preflight, server
# start, health wait, device attestation, sequential arms, strict SIGTERM
# teardown).  All HTTP, JSON, /metrics, server-log parsing and verdict logic
# lives in dflash_pilot.py (Python 3 stdlib only).  The Python runner NEVER
# signals any process; this script never leaves a request in flight behind it.
#
# MODES
#   smoke    preflight -> control server -> health -> attest -> one health/
#            models/short-chat probe (dflash_pilot.py smoke) -> TERM teardown
#            -> SMOKE_VERDICT
#   probe1   preflight -> control server (18 fixed prompts, max_tokens 32,
#            temperature 0, stream false, cache_prompt false, --parallel 1)
#            -> TERM teardown -> reaped+port closed -> spec server
#            (draft-dflash2, n_max=${PILOT_PROBE1_NMAX:-15}) -> TERM teardown
#            -> PROBE1_* verdict lines (value gate, acceptance, speed)
#   probe2   preflight -> sequential arms (default ABCCBA:
#            A:control,B15a:spec:15,B7a:spec:7,B7b:spec:7,B15b:spec:15,A2:control;
#            override with PILOT_PROBE2_ARMS) -> PROBE2_* verdict lines.
#            Primary bar +20% at n_max=15; n_max=7 reported.
#   test-mock  same flow as probe1, local only, REQUIRES PILOT_MOCK_TEST=1.
#
# MOCK HOOK (strictly opt-in; cannot run a real arm without touching preflight)
#   PILOT_MOCK_TEST=1 plus PILOT_SERVER_CMD=<path to a python dummy server>:
#   the server command becomes `python3 $PILOT_SERVER_CMD $PORT <args...>`,
#   preflight and the HL225 attestation are SKIPPED, and the overrides
#   PILOT_BUILD_DIR / PILOT_OUT_DIR / PILOT_PYTHON / PILOT_PY_SCRIPT /
#   PILOT_PORT / PILOT_TEARDOWN_TIMEOUT_S / PILOT_TIMEOUT_GRACE_S /
#   PILOT_HTTP_TIMEOUT_S / PILOT_MAX_TOKENS are honoured.
#   WITHOUT PILOT_MOCK_TEST=1 every override is IGNORED (paths hard-coded to
#   /mnt/build_gaudi and /mnt/run_logs/gaudi/h1507_dflash) and smoke/probe1/
#   probe2 ALWAYS run preflight + attestation.  `test-mock` without
#   PILOT_MOCK_TEST=1 exits 2 immediately.  A real run also fails closed if
#   the server log contains "MOCK launcher".
#
# CLEAN ENVIRONMENT (set inside this script; no --env reliance)
#   Every inherited GGML_GAUDI_* and GAUDI_* variable is unset first, then:
#     LD_LIBRARY_PATH=<build>:/usr/local/lib
#     GGML_GAUDI_LAUNCH=hlthunk
#     GGML_GAUDI_KERNEL_PATH=<build>/kernels
#     GGML_GAUDI_REQUIRE_DEVICE=1
#     GGML_GAUDI_REQUIRE_LUTS=1
#     GGML_GAUDI_BATCH=1          (every card arm sets BATCH=1)
#     GGML_GAUDI_ATTN_PREFILL=1   (n=16 FA prefill on GAUDI0; off -> CPU)
#     GGML_GAUDI_Q8_KXN=0         (env_on("0") is ON; literal 0 is OFF)
#   Control and spec arms share this exact backend env; only --spec-type/-md
#   differ (apples-to-apples).
#
# SERVER ARGUMENTS (verified against llama-server --help, dev 88fbf15234)
#   control: -m models/<TN> -ngl 99 -c 2048 -lm dio -fa on --metrics
#            --parallel 1 --host 127.0.0.1 --port $PORT
#   spec:    control + -md models/<DN> --spec-type draft-dflash2
#            --spec-draft-n-max <N> --spec-draft-n-min 0 --spec-draft-p-min 0
#            -ngld 99 -otd 'selector_(predecessor|successor)\.weight=CPU'
#   NO -nkvo.  No --temp on the server: temperature 0 (+ fixed seed,
#   stream=false, cache_prompt=false) is set per request JSON.
#   The DFlash2 selector / lattice walk stays on the HOST (no standalone TPC
#   selector pass: Banz measured +4.9..6.0 % draft time, KEEP OFF).
#
# HEALTH WAIT
#   GET /health (tools/server/server.cpp:201; handler server-context.cpp:6237;
#   503 while loading) every 5 s up to 900 s.  While polling, kill -0 $SPID:
#   if the server exited early, print the log tail and fail -- never spawn a
#   second server on a dead PID.
#
# SEQUENTIAL SERVERS ONLY
#   One server at a time: start -> health -> attest -> all prompts -> TERM
#   teardown -> reaped (rc 0 or 143) -> port closed -> ONLY THEN next arm.
#   Never two servers resident (14 GB host RAM, Q8 target ~14.6 GiB).
#
# TEARDOWN POLICY (no h1111 kill -9; NO SIGKILL anywhere in this script)
#   After the runner returns, the server is idle (urllib timeout 600 s, so a
#   bounded prompt never times out mid-compute).  SIGTERM only; wait up to
#   TEARDOWN_TIMEOUT_S=120 s; on overrun print STOP_TEARING_DOWN_TIMEOUT and
#   exit 99 LEAVING THE PROCESS ALIVE for the manager.  The EXIT/INT/TERM trap
#   runs the same cleanup once and only ever touches this script's own $SPID.
#   If the runner reports a client HTTP timeout (rc 3), print HTTP_TIMEOUT_HOLD,
#   wait TIMEOUT_GRACE_S=30 s for the server to exit on its own (in-flight CS
#   drain grace), then apply the normal TERM teardown (still no SIGKILL).
#
# OUTPUT (inside the device container)
#   /mnt/run_logs/gaudi/h1507_dflash/
#     <label>_server.log            server stdout+stderr
#     <label>_pNN_response.json     raw chat-completion response per prompt
#     <label>_metrics_before.txt    /metrics scrape before the batch
#     <label>_metrics_after.txt     /metrics scrape after the batch
#     <label>_raw.tsv               per-prompt tab-separated metrics
#     <label>_summary.json / .txt   per-arm aggregate
#     pilot_summary.txt             PROBE1_* / PROBE2_* verdict lines (append)
#     verdict_<mode>.json           structured verdict
#     preflight.log                 gaudi-bringup smoke attempts
#   run_device.sh additionally saves this script's stdout+stderr at
#   /mnt/run_logs/gaudi/<cmd name>.<rev>.log and fetches it locally under
#   <builder>/run_logs/gaudi/device/.
#
# EXIT CODES
#   0 PASS   1 verdict FAIL   2 usage/preflight/attestation/missing files
#   3 HTTP_TIMEOUT_HOLD   4 arm/server/runner failure   5 prompt validation
#   98 teardown verification failure   99 STOP_TEARING_DOWN_TIMEOUT
# ============================================================================

set -u

MODE="${1:-}"
TARGET_MODEL="Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf"
DRAFT_MODEL="dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"

MOCK_TEST="${PILOT_MOCK_TEST:-0}"
if [ "$MODE" = "test-mock" ]; then
    if [ "$MOCK_TEST" != "1" ]; then
        echo "PILOT: test-mock requires PILOT_MOCK_TEST=1 (refusing)" >&2
        exit 2
    fi
    MODE="probe1"
fi
case "$MODE" in
    smoke|probe1|probe2) ;;
    *)
        echo "usage: $0 smoke|probe1|probe2" >&2
        exit 2
        ;;
esac

# ---- paths and knobs: overrides exist ONLY under the explicit mock hook ----
if [ "$MOCK_TEST" = "1" ]; then
    if [ -z "${PILOT_SERVER_CMD:-}" ]; then
        echo "PILOT: PILOT_MOCK_TEST=1 requires PILOT_SERVER_CMD (refusing)" >&2
        exit 2
    fi
    BUILD_DIR="${PILOT_BUILD_DIR:-/mnt/build_gaudi}"
    OUT_DIR="${PILOT_OUT_DIR:-/mnt/run_logs/gaudi/h1507_dflash}"
    PY="${PILOT_PYTHON:-python3}"
    PILOT_PY="${PILOT_PY_SCRIPT:-$BUILD_DIR/dflash_pilot.py}"
    TEARDOWN_TIMEOUT_S="${PILOT_TEARDOWN_TIMEOUT_S:-120}"
    TIMEOUT_GRACE_S="${PILOT_TIMEOUT_GRACE_S:-30}"
    HTTP_TIMEOUT_S="${PILOT_HTTP_TIMEOUT_S:-600}"
    PORT="${PILOT_PORT:-}"
    MAX_TOKENS="${PILOT_MAX_TOKENS:-32}"
else
    BUILD_DIR=/mnt/build_gaudi
    OUT_DIR=/mnt/run_logs/gaudi/h1507_dflash
    PY=python3
    PILOT_PY=/mnt/build_gaudi/dflash_pilot.py
    TEARDOWN_TIMEOUT_S=120
    TIMEOUT_GRACE_S=30
    HTTP_TIMEOUT_S=600
    PORT=""
    MAX_TOKENS=64
fi

# ---- clean backend env: unset inherited knobs, then export the fixed set ----
while IFS= read -r _v; do
    case "$_v" in
        GGML_GAUDI_*|GAUDI_*) unset "$_v" ;;
    esac
done < <(compgen -e)

export LD_LIBRARY_PATH="$BUILD_DIR:/usr/local/lib"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH="$BUILD_DIR/kernels"
export GGML_GAUDI_REQUIRE_DEVICE=1
export GGML_GAUDI_REQUIRE_LUTS=1
export GGML_GAUDI_BATCH=1
export GGML_GAUDI_ATTN_PREFILL=1
export GGML_GAUDI_Q8_KXN=0

mkdir -p "$OUT_DIR" || { echo "PILOT: cannot create $OUT_DIR" >&2; exit 2; }
if ! cd "$BUILD_DIR"; then
    echo "PILOT: build dir $BUILD_DIR missing" >&2
    exit 2
fi

# ---- runtime state owned by this script ------------------------------------
SPID=""
TEARDOWN_HOLD=0
ARGS=()

# ---- process helpers --------------------------------------------------------
port_in_use() {
    local p="$1"
    "$PY" - "$p" <<'PYEOF'
import socket, sys
s = socket.socket()
s.settimeout(1.0)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
else:
    sys.exit(0)
finally:
    s.close()
PYEOF
}

pick_port() {
    if [ -n "$PORT" ]; then
        echo "$PORT"
        return 0
    fi
    "$PY" - <<'PYEOF'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PYEOF
}

health_ok() {
    "$PY" - "$PORT" <<'PYEOF'
import sys, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:%s/health" % sys.argv[1], timeout=5) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PYEOF
}

# Strict SIGTERM-only teardown.  Never sends SIGKILL; on overrun exits 99 and
# leaves the process alive for the manager.
teardown_server() {
    local why="${1:-unknown}"
    local pid="$SPID"
    local waited=0 rc=0
    if [ -z "$pid" ]; then
        return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" 2>/dev/null
        rc=$?
        echo "TEARDOWN: pid=$pid already exited rc=$rc (${why})"
        SPID=""
        return 0
    fi
    echo "TEARDOWN: SIGTERM pid=$pid (${why}) timeout=${TEARDOWN_TIMEOUT_S}s"
    kill -TERM "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt "$TEARDOWN_TIMEOUT_S" ]; do
        sleep 1
        waited=$((waited + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "STOP_TEARING_DOWN_TIMEOUT pid=$pid waited=${TEARDOWN_TIMEOUT_S}s (no SIGKILL; leaving pid alive)"
        TEARDOWN_HOLD=1
        exit 99
    fi
    wait "$pid" 2>/dev/null
    rc=$?
    SPID=""
    echo "TEARDOWN: reaped pid=$pid rc=$rc after ${waited}s"
    case "$rc" in
        0|143) ;;
        *)
            echo "TEARDOWN: UNEXPECTED_EXIT_RC=$rc (expected 0 or 143)"
            return 98
            ;;
    esac
    if port_in_use "$PORT"; then
        echo "TEARDOWN: FAIL port $PORT still accepts connections"
        return 98
    fi
    echo "TEARDOWN: port $PORT closed"
    return 0
}

cleanup_once() {
    local rc=$?
    trap - EXIT INT TERM
    if [ -n "${SPID:-}" ]; then
        if [ "${TEARDOWN_HOLD:-0}" = "1" ]; then
            echo "CLEANUP: leaving pid=$SPID alive (STOP_TEARING_DOWN_TIMEOUT; no SIGKILL)"
        else
            teardown_server "trap_exit" || true
        fi
    fi
    exit "$rc"
}
trap cleanup_once EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---- preflight: gaudi-bringup smoke (36 x timeout 30, sleep 5) --------------
preflight() {
    if [ "$MOCK_TEST" = "1" ]; then
        echo "PREFLIGHT: MOCK_TEST_ACTIVE (skipped; not a real-device run)"
        return 0
    fi
    local log="$OUT_DIR/preflight.log"
    local i=0 out rc=0
    : > "$log"
    while [ "$i" -lt 36 ]; do
        i=$((i + 1))
        out=$(timeout 30 env \
            LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
            GGML_GAUDI_LAUNCH=hlthunk \
            GGML_GAUDI_KERNEL_PATH="$GGML_GAUDI_KERNEL_PATH" \
            GGML_GAUDI_REQUIRE_DEVICE=1 \
            GGML_GAUDI_REQUIRE_LUTS=1 \
            ./gaudi-bringup smoke 2>&1)
        rc=$?
        {
            echo "=== PREFLIGHT attempt=$i rc=$rc ==="
            printf '%s\n' "$out"
        } >> "$log"
        if [ "$rc" -eq 0 ] && printf '%s\n' "$out" | grep -q 'smoke OK' \
                && printf '%s\n' "$out" | grep -q 'card: HL225'; then
            echo "PREFLIGHT: OK attempt=$i rc=0 smoke_ok=yes card=HL225"
            return 0
        fi
        echo "PREFLIGHT: attempt=$i rc=$rc not ready (sleep 5)"
        sleep 5
    done
    echo "PREFLIGHT: FAIL after 36 attempts (see $log)"
    tail -n 5 "$log" 2>/dev/null || true
    return 2
}

# ---- server start / health / attestation -----------------------------------
build_args() {
    local kind="$1" nmax="${2:-0}"
    ARGS=(-m "models/$TARGET_MODEL" -ngl 99 -c 2048 -lm dio -fa on --metrics \
          --parallel 1 --host 127.0.0.1 --port "$PORT")
    if [ "$kind" = "spec" ]; then
        ARGS+=(-md "models/$DRAFT_MODEL" --spec-type draft-dflash2 \
               --spec-draft-n-max "$nmax" --spec-draft-n-min 0 --spec-draft-p-min 0 \
               -ngld 99 -otd 'selector_(predecessor|successor)\.weight=CPU')
    fi
}

start_server() {
    local kind="$1" nmax="$2" log="$3"
    build_args "$kind" "$nmax"
    echo "SERVER_ARGV: $(printf '%q ' "${ARGS[@]}")"
    if [ "$MOCK_TEST" = "1" ]; then
        "$PY" "$PILOT_SERVER_CMD" "$PORT" "${ARGS[@]}" > "$log" 2>&1 &
    else
        ./llama-server "${ARGS[@]}" > "$log" 2>&1 &
    fi
    SPID=$!
    echo "SERVER_PID: $SPID kind=$kind nmax=$nmax port=$PORT"
}

wait_health() {
    local log="$1" waited=0
    while [ "$waited" -lt 900 ]; do
        if ! kill -0 "$SPID" 2>/dev/null; then
            echo "SERVER_EXITED_EARLY: pid=$SPID (health wait at ${waited}s)"
            tail -n 30 "$log" 2>/dev/null || true
            return 1
        fi
        if health_ok; then
            echo "HEALTH: OK after ${waited}s"
            return 0
        fi
        sleep 5
        waited=$((waited + 5))
    done
    echo "HEALTH: TIMEOUT after 900s"
    tail -n 30 "$log" 2>/dev/null || true
    return 1
}

attest_server_log() {
    local log="$1"
    if [ "$MOCK_TEST" = "1" ]; then
        echo "ATTESTATION: MOCK_TEST_ACTIVE (skipped; not a real-device run)"
        return 0
    fi
    if grep -q 'MOCK launcher' "$log" 2>/dev/null; then
        echo "ATTESTATION: FAIL MOCK launcher line present in $log"
        return 1
    fi
    if grep -q 'hlthunk launcher: card "HL225"' "$log" 2>/dev/null; then
        echo "ATTESTATION: OK hlthunk launcher card HL225"
        return 0
    fi
    if grep -q 'card: HL225' "$log" 2>/dev/null; then
        echo "ATTESTATION: OK card: HL225 (hlthunk line variant)"
        return 0
    fi
    echo "ATTESTATION: FAIL no HL225/hlthunk attestation in $log"
    return 1
}

# ---- one arm: start -> health -> attest -> prompts -> TERM teardown ---------
run_arm() {
    local label="$1" kind="$2" nmax="${3:-0}"
    local srv_log="$OUT_DIR/${label}_server.log"
    local rm_log="$OUT_DIR/${label}_runner.log"
    local rc=0 trc=0

    echo "=== ARM label=$label kind=$kind nmax=$nmax ==="
    start_server "$kind" "$nmax" "$srv_log"

    if ! wait_health "$srv_log"; then
        echo "ARM_RESULT: label=$label health_wait=FAIL"
        trc=0
        teardown_server "health_wait_failed" || trc=$?
        [ "$trc" -ne 0 ] && return "$trc"
        return 4
    fi

    if ! attest_server_log "$srv_log"; then
        echo "ARM_RESULT: label=$label attestation=FAIL"
        trc=0
        teardown_server "attestation_failed" || trc=$?
        [ "$trc" -ne 0 ] && return "$trc"
        return 2
    fi

    local -a rargs=(run --arm "$label" --base-url "http://127.0.0.1:$PORT" \
        --outdir "$OUT_DIR" --max-tokens "$MAX_TOKENS" --http-timeout "$HTTP_TIMEOUT_S")
    if [ "$kind" = "spec" ]; then
        rargs+=(--expect-spec --nmax "$nmax")
    fi

    rc=0
    "$PY" "$PILOT_PY" "${rargs[@]}" > "$rm_log" 2>&1 || rc=$?
    cat "$rm_log"

    if [ "$rc" -eq 3 ]; then
        echo "HTTP_TIMEOUT_HOLD: label=$label client read timeout ${HTTP_TIMEOUT_S}s; grace=${TIMEOUT_GRACE_S}s before SIGTERM"
        local g=0
        while [ "$g" -lt "$TIMEOUT_GRACE_S" ] && kill -0 "$SPID" 2>/dev/null; do
            sleep 1
            g=$((g + 1))
        done
        if kill -0 "$SPID" 2>/dev/null; then
            echo "HTTP_TIMEOUT_HOLD: pid=$SPID still alive after grace ${TIMEOUT_GRACE_S}s -> SIGTERM"
        else
            echo "HTTP_TIMEOUT_HOLD: pid=$SPID exited during grace"
        fi
    fi

    trc=0
    teardown_server "after_arm_${label}_runner_rc_${rc}" || trc=$?
    if [ "$trc" -ne 0 ]; then
        echo "ARM_RESULT: label=$label teardown=FAIL rc=$trc"
        return "$trc"
    fi
    echo "ARM_DONE: label=$label runner_rc=$rc"
    return "$rc"
}

# ---- modes ------------------------------------------------------------------
run_smoke() {
    preflight || return $?
    local rc=0 trc=0
    local srv_log="$OUT_DIR/smoke_server.log"

    start_server control 0 "$srv_log"
    if ! wait_health "$srv_log"; then
        trc=0
        teardown_server "smoke_health_failed" || trc=$?
        [ "$trc" -ne 0 ] && return "$trc"
        echo "SMOKE_VERDICT: FAIL reasons=SERVER_NOT_READY"
        return 4
    fi
    if ! attest_server_log "$srv_log"; then
        trc=0
        teardown_server "smoke_attest_failed" || trc=$?
        [ "$trc" -ne 0 ] && return "$trc"
        echo "SMOKE_VERDICT: FAIL reasons=ATTESTATION_FAILED"
        return 2
    fi

    rc=0
    "$PY" "$PILOT_PY" smoke --base-url "http://127.0.0.1:$PORT" --outdir "$OUT_DIR" \
        --max-tokens 8 --http-timeout 120 > "$OUT_DIR/smoke_runner.log" 2>&1 || rc=$?
    cat "$OUT_DIR/smoke_runner.log"

    trc=0
    teardown_server "smoke_after_runner_rc_${rc}" || trc=$?
    if [ "$trc" -ne 0 ]; then
        echo "SMOKE_VERDICT: FAIL reasons=TEARDOWN_RC_$trc"
        return "$trc"
    fi
    if [ "$rc" -ne 0 ]; then
        echo "SMOKE_VERDICT: FAIL reasons=SMOKE_RUNNER_RC_$rc"
        return "$rc"
    fi
    return 0
}

run_probe1() {
    preflight || return $?
    local nmax="${PILOT_PROBE1_NMAX:-15}"
    local rc=0 vrc=0

    run_arm control control 0 || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "PROBE1_VERDICT: FAIL reasons=CONTROL_ARM_RC_$rc"
        return "$rc"
    fi
    rc=0
    run_arm spec spec "$nmax" || rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "PROBE1_VERDICT: FAIL reasons=SPEC_ARM_RC_$rc"
        return "$rc"
    fi

    local -a vargs=(verdict --outdir "$OUT_DIR" --mode probe1 \
        --order control --order spec \
        --control control --spec "spec:$nmax" \
        --server-log "control=$OUT_DIR/control_server.log" \
        --server-log "spec=$OUT_DIR/spec_server.log")
    vrc=0
    "$PY" "$PILOT_PY" "${vargs[@]}" > "$OUT_DIR/verdict_probe1.log" 2>&1 || vrc=$?
    cat "$OUT_DIR/verdict_probe1.log"
    return "$vrc"
}

run_probe2() {
    preflight || return $?
    local arms_str="${PILOT_PROBE2_ARMS:-A:control,B15a:spec:15,B7a:spec:7,B7b:spec:7,B15b:spec:15,A2:control}"
    local -a arms=()
    IFS=',' read -r -a arms <<< "$arms_str"

    local spec label rest kind nmax
    for spec in "${arms[@]}"; do
        label="${spec%%:*}"
        rest="${spec#*:}"
        kind="${rest%%:*}"
        if [ "$kind" = "spec" ]; then
            nmax="${rest#*:}"
        else
            nmax="0"
        fi
        if [ -z "$label" ] || { [ "$kind" != "control" ] && [ "$kind" != "spec" ]; }; then
            echo "PROBE2_CONFIG: FAIL bad arm spec '$spec'"
            echo "PROBE2_VERDICT: FAIL reasons=BAD_ARM_SPEC"
            return 2
        fi
        echo "PROBE2_PLAN: label=$label kind=$kind nmax=$nmax"
    done

    local rc=0
    for spec in "${arms[@]}"; do
        label="${spec%%:*}"
        rest="${spec#*:}"
        kind="${rest%%:*}"
        if [ "$kind" = "spec" ]; then
            nmax="${rest#*:}"
        else
            nmax="0"
        fi
        rc=0
        run_arm "$label" "$kind" "$nmax" || rc=$?
        if [ "$rc" -ne 0 ]; then
            echo "PROBE2_VERDICT: FAIL reasons=ARM_${label}_RC_$rc"
            return "$rc"
        fi
    done

    local -a vargs=(verdict --outdir "$OUT_DIR" --mode probe2 --primary-nmax 15 --bar 20)
    for spec in "${arms[@]}"; do
        label="${spec%%:*}"
        rest="${spec#*:}"
        kind="${rest%%:*}"
        if [ "$kind" = "spec" ]; then
            nmax="${rest#*:}"
        else
            nmax="0"
        fi
        vargs+=(--order "$label" --server-log "$label=$OUT_DIR/${label}_server.log")
        if [ "$kind" = "control" ]; then
            vargs+=(--control "$label")
        else
            vargs+=(--spec "$label:$nmax")
        fi
    done
    local vrc=0
    "$PY" "$PILOT_PY" "${vargs[@]}" > "$OUT_DIR/verdict_probe2.log" 2>&1 || vrc=$?
    cat "$OUT_DIR/verdict_probe2.log"
    return "$vrc"
}

# ---- start: runtime file checks, port, banner ------------------------------
if [ "$MOCK_TEST" != "1" ]; then
    for f in llama-server llama-cli llama-perplexity test-backend-ops gaudi-bringup \
             libggml-gaudi.so libllama-server-impl.so dflash_pilot.py \
             kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin \
             libscal.so libhl_logger.so; do
        if [ ! -e "$BUILD_DIR/$f" ]; then
            echo "PILOT: FATAL missing runtime file $BUILD_DIR/$f" >&2
            exit 2
        fi
    done
    for f in "models/$TARGET_MODEL" "models/$DRAFT_MODEL"; do
        if [ ! -f "$BUILD_DIR/$f" ]; then
            echo "PILOT: FATAL missing model $BUILD_DIR/$f" >&2
            exit 2
        fi
    done
fi

PORT="$(pick_port)"
if ! printf '%s' "$PORT" | grep -Eq '^[0-9]+$'; then
    echo "PILOT: FATAL could not pick a port (got '$PORT')" >&2
    exit 2
fi

echo "PILOT_START: mode=$MODE mock=$MOCK_TEST build=$BUILD_DIR out=$OUT_DIR port=$PORT date=$(date -u +%FT%TZ)"
if [ "$MOCK_TEST" = "1" ]; then
    echo "MOCK_TEST_ACTIVE: server_cmd=$PILOT_SERVER_CMD teardown_timeout_s=$TEARDOWN_TIMEOUT_S"
fi
echo "PILOT_ENV: LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
env | grep -E '^(GGML_GAUDI_|GAUDI_)' | LC_ALL=C sort | sed 's/^/PILOT_ENV: /'

RC=0
case "$MODE" in
    smoke)  run_smoke  || RC=$? ;;
    probe1) run_probe1 || RC=$? ;;
    probe2) run_probe2 || RC=$? ;;
esac
echo "PILOT_END: mode=$MODE rc=$RC"
exit "$RC"
