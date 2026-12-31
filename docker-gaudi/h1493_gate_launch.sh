#!/bin/bash
# h1493 model-free host_cast_stage gate launcher -- runs on the Windows dev box
# from the builder root:
#   bash docker-gaudi/h1493_gate_launch.sh
# Card-free offline re-analysis of fetched gate logs (no ssh, no lock):
#   bash docker-gaudi/h1493_gate_launch.sh --summary <dir>
#
# Verifies the build_gaudi_p3_hcgate pins locally before anything else:
#   gaudi-bringup      md5 8cc64a2146edabb9284630114e8d7be4
#   libggml-gaudi.so   md5 482169ebc874a847eccbb628a27046a2
# stages docker-gaudi/h1493_gate_arm.sh (LF, CR=0, mode 755, md5 identical to
# the source) into build_gaudi_p3_hcgate/, takes the card lock
# /tmp/gaudi_card.lock on chraac@192.168.1.115 ONCE for the whole run
# (owner-checked atomic mkdir, strict non-polling fail-fast), reads the KMD
# reset count R0, clears the old gate logs under the ISOLATED remote dir
# ~/gaudi-device-p3hcgate, runs:
#
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --remote-dir ~/gaudi-device-p3hcgate \
#       --build-dir h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_hcgate \
#       --env COMPOSE_PROJECT_NAME=gaudi-p3hcgate \
#       -- bash ./h1493_gate_arm.sh
#
# then checks the remote tree md5s and R1 == R0, releases the lock, verifies
# the fetched logs and prints the combined summary table.
#
# Remote isolation (same mechanics as docker-gaudi/h1491_grid_launch.sh):
#   * run_device.sh resolves --remote-dir and syncs the build tree to
#     <remote-dir>/build_gaudi/ (compose mounts ../build_gaudi:/mnt/build_gaudi
#     and ../run_logs:/mnt/run_logs, relative to the compose file in
#     <remote-dir>/docker-gaudi/). COMPOSE_PROJECT_NAME=gaudi-p3hcgate
#     (forwarded via `env $_run_envs docker compose`, run_device.sh:290-296,
#     351,369) selects an isolated compose project; ~/gaudi-device is never
#     touched.
#   * run_device.sh:376-383 fetches remote <remote-dir>/run_logs/gaudi/ into
#     <builder>/run_logs/gaudi/device/, so the arm's
#         /mnt/run_logs/gaudi/h1493gate/gate_p{1,2,3}.log + verdict.txt
#     land locally at
#         run_logs/gaudi/device/h1493gate/
#     and the arm's stdout is run_device.sh's command log
#         run_logs/gaudi/device/bash_._h1493_gate_arm.sh.<rev>.log
#     The remote clear only touches ~/gaudi-device-p3hcgate/run_logs/gaudi/
#     h1493gate/.
#
# Exit codes:
#   0 GATE_VERDICT=PROCEED  (all 3 passes rc=0, bits+bar pass, R1==R0)
#   2 GATE_VERDICT=BAR_FAIL (bits correct, performance bar missed)
#   1 FATAL / HANG / other  (fault, bit/guard fail, bad/missing logs, pin fail)
#   4 reset count unreadable or R1 != R0
#   5 card lock busy / lock present / card busy before acquire or on re-check
set -u

cd "$(dirname "$0")/.." || exit 1

HOST="chraac@192.168.1.115"
REMOTE_DIR="~/gaudi-device-p3hcgate"
BUILD_DIR="h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_hcgate"
PROJECT="gaudi-p3hcgate"
LOCK="/tmp/gaudi_card.lock"
OWNER="p3-hcgate-$$"
LOCAL_GATE_DIR="run_logs/gaudi/device/h1493gate"
PIN_BRINGUP="8cc64a2146edabb9284630114e8d7be4"
PIN_LIB="482169ebc874a847eccbb628a27046a2"
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher'
MODES=(direct_pcie stage_copy_h2d stage_copy_h2d_direct hbm_cast_only)

rssh() { ssh -n "$HOST" "$@"; }
md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n '; }

# ------------------------------------------------ local verification + summary
# Sets CHECK_BAD (0 ok, 1 failed) and prints the combined table.
local_check_and_table() { # $1 gate log dir
    local dir="$1" P f m nrows npass nbar nratio
    CHECK_BAD=0
    for P in 1 2 3; do
        f="$dir/gate_p${P}.log"
        if [ ! -s "$f" ]; then
            echo "LOCAL_CHECK FAIL: missing or empty $f" >&2
            CHECK_BAD=1
            continue
        fi
        if ! grep -aq 'card "HL225"' "$f"; then
            echo "LOCAL_CHECK FAIL: $f has no card \"HL225\" attestation" >&2
            CHECK_BAD=1
        fi
        if grep -aq 'MOCK launcher' "$f"; then
            echo "LOCAL_CHECK FAIL: $f has MOCK launcher" >&2
            CHECK_BAD=1
        fi
        if grep -aqE "$FAULT_RE" "$f"; then
            echo "LOCAL_CHECK FAIL: $f has a fault token: $(grep -aE "$FAULT_RE" "$f" | head -1 | tr -d '\r' | cut -c1-160)" >&2
            CHECK_BAD=1
        fi
        nrows="$(tr -d '\r' < "$f" | grep -ac '^\[HCAST_GATE\] mode=')"
        npass="$(tr -d '\r' < "$f" | grep -a '^\[HCAST_GATE\] mode=' | grep -ac 'result=PASS')"
        nbar="$(tr -d '\r' < "$f" | grep -ac '^\[HCAST_GATE BAR\] ')"
        nratio="$(tr -d '\r' < "$f" | grep -ac '^\[HCAST_GATE RATIO\] ')"
        if [ "$nrows" != 4 ] || [ "$npass" != 4 ]; then
            echo "LOCAL_CHECK FAIL: $f mode rows=$nrows pass=$npass (want 4/4)" >&2
            CHECK_BAD=1
        fi
        if [ "$nbar" != 1 ]; then
            echo "LOCAL_CHECK FAIL: $f BAR lines=$nbar (want 1)" >&2
            CHECK_BAD=1
        fi
        if [ "$nratio" != 3 ]; then
            echo "LOCAL_CHECK FAIL: $f RATIO lines=$nratio (want 3)" >&2
            CHECK_BAD=1
        fi
        for m in "${MODES[@]}"; do
            tr -d '\r' < "$f" | grep -a '^\[HCAST_GATE\] mode=' | grep -aq " mode=$m " || {
                echo "LOCAL_CHECK FAIL: $f missing mode=$m" >&2
                CHECK_BAD=1
            }
        done
        echo "local check gate_p${P}.log: rows=$nrows pass=$npass ratio=$nratio bar=$nbar faults=0 card=HL225"
    done

    if [ -s "$dir/gate_p1.log" ] && [ -s "$dir/gate_p2.log" ] && [ -s "$dir/gate_p3.log" ]; then
        cat "$dir/gate_p1.log" "$dir/gate_p2.log" "$dir/gate_p3.log" | tr -d '\r' | awk '
        /^=== h1493 host_cast_stage gate pass=/ { p++; next }
        $1 == "[HCAST_GATE]" {
            delete f
            for (i = 1; i <= NF; i++) { split($i, kv, "="); f[kv[1]] = kv[2] }
            m = f["mode"]
            med[m, p] = f["median_us"] + 0
            mean[m, p] = f["mean_us"] + 0
        }
        $1 == "[HCAST_GATE" && $2 == "BAR]" {
            delete f
            for (i = 1; i <= NF; i++) { split($i, kv, "="); f[kv[1]] = kv[2] }
            sb[p] = f["staged_best_us"]; du[p] = f["direct_us"]; sp[p] = f["speedup"]; bp[p] = f["bar_pass"]
        }
        END {
            mn[1] = "direct_pcie"; mn[2] = "stage_copy_h2d"
            mn[3] = "stage_copy_h2d_direct"; mn[4] = "hbm_cast_only"
            printf "passes seen: %d\n", p
            printf "%-22s %10s %10s\n", "mode", "med3_us", "mean3_us"
            for (i = 1; i <= 4; i++) {
                m = mn[i]
                a = med[m, 1]; b = med[m, 2]; c = med[m, 3]
                mx = a; if (b > mx) mx = b; if (c > mx) mx = c
                mi = a; if (b < mi) mi = b; if (c < mi) mi = c
                printf "%-22s %10.2f %10.2f\n", m, a + b + c - mx - mi, (mean[m, 1] + mean[m, 2] + mean[m, 3]) / 3.0
            }
            for (i = 1; i <= p; i++)
                printf "BAR p%d: staged_best_us=%s direct_us=%s speedup=%s bar_pass=%s\n", i, sb[i], du[i], sp[i], bp[i]
        }'
    fi

    VERDICT=""
    if [ -s "$dir/verdict.txt" ]; then
        VERDICT="$(tr -d '\r\n ' < "$dir/verdict.txt")"
    else
        echo "LOCAL_CHECK FAIL: missing $dir/verdict.txt" >&2
        CHECK_BAD=1
    fi
    if [ -n "$VERDICT" ]; then
        echo "$VERDICT"
    else
        echo "GATE_VERDICT=UNKNOWN"
    fi
}

# ---------------------------------------------------------------- offline mode
if [ "${1:-run}" = "--summary" ]; then
    DIR="${2:-$LOCAL_GATE_DIR}"
    if [ ! -d "$DIR" ]; then
        echo "usage: bash docker-gaudi/h1493_gate_launch.sh --summary <dir> (no such dir: $DIR)" >&2
        exit 2
    fi
    local_check_and_table "$DIR"
    if [ "$CHECK_BAD" != 0 ]; then
        exit 1
    fi
    case "$VERDICT" in
        GATE_VERDICT=PROCEED)  exit 0 ;;
        GATE_VERDICT=BAR_FAIL) exit 2 ;;
        *) exit 1 ;;
    esac
fi
if [ "${1:-run}" != "run" ]; then
    echo "usage: bash docker-gaudi/h1493_gate_launch.sh [run | --summary <dir>]" >&2
    exit 2
fi

# ------------------------------------------------------------- pin preflight
got_bringup="$(md5_of build_gaudi_p3_hcgate/gaudi-bringup)"
got_lib="$(md5_of build_gaudi_p3_hcgate/libggml-gaudi.so)"
if [ "$got_bringup" != "$PIN_BRINGUP" ] || [ "$got_lib" != "$PIN_LIB" ]; then
    echo "PIN MISMATCH: gaudi-bringup=$got_bringup (want $PIN_BRINGUP) libggml-gaudi.so=$got_lib (want $PIN_LIB)" >&2
    exit 1
fi
if [ ! -f build_gaudi_p3_hcgate/test-backend-ops ]; then
    echo "no test-backend-ops in build_gaudi_p3_hcgate (run_device.sh preflight would fail)" >&2
    exit 1
fi
echo "local pins OK: gaudi-bringup=$got_bringup libggml-gaudi.so=$got_lib"

# ------------------------------------------------------------- stage arm script
mkdir -p "$BUILD_DIR" || exit 1
cp docker-gaudi/h1493_gate_arm.sh "$BUILD_DIR/h1493_gate_arm.sh" || exit 1
sed -i 's/\r$//' "$BUILD_DIR/h1493_gate_arm.sh" || exit 1
chmod 755 "$BUILD_DIR/h1493_gate_arm.sh" || true
staged_cr="$(tr -cd '\r' < "$BUILD_DIR/h1493_gate_arm.sh" | wc -c | tr -d ' ')"
if [ "$staged_cr" != 0 ]; then
    echo "staged arm script has $staged_cr CR bytes: $BUILD_DIR/h1493_gate_arm.sh" >&2
    exit 1
fi
src_md5="$(md5_of docker-gaudi/h1493_gate_arm.sh)"
stg_md5="$(md5_of "$BUILD_DIR/h1493_gate_arm.sh")"
if [ "$src_md5" != "$stg_md5" ]; then
    echo "staged arm md5 $stg_md5 != source md5 $src_md5" >&2
    exit 1
fi
echo "staged arm script: $BUILD_DIR/h1493_gate_arm.sh md5=$stg_md5 CR=$staged_cr"

# ------------------------------------------------------------- lock handling
OUR_LOCK=0
release_lock() {
    [ "$OUR_LOCK" = 1 ] || return 0
    local cur
    cur="$(rssh "cat $LOCK/owner 2>/dev/null" 2>/dev/null | tr -d '\r\n ')"
    if [ "$cur" = "$OWNER" ]; then
        # owner file then rmdir only -- never rm -rf the lock dir
        rssh "rm -f $LOCK/owner && rmdir $LOCK" 2>/dev/null
        echo "lock released: $LOCK"
    else
        echo "lock NOT released: owner='$cur' ours='$OWNER'" >&2
    fi
    OUR_LOCK=0
    return 0
}
trap release_lock EXIT
trap 'release_lock; exit 130' INT TERM

# 0 = busy, 1 = idle, 2 = ssh probe failed
card_busy() {
    local out docker_n procs
    out="$(rssh "echo DOCKER=\$(docker ps -q 2>/dev/null | tr -d '\r' | grep -c . || true); echo PROCS=\$(ps -eo comm= 2>/dev/null | tr -d '\r' | grep -cE 'test-backend|llama-|gaudi-bringup' || true)" 2>/dev/null | tr -d '\r')"
    docker_n="$(printf '%s\n' "$out" | sed -n 's/^DOCKER=//p')"
    procs="$(printf '%s\n' "$out" | sed -n 's/^PROCS=//p')"
    if [ -z "$docker_n" ] || [ -z "$procs" ]; then
        echo "card probe failed: '$out'" >&2
        return 2
    fi
    if [ "$docker_n" != 0 ] || [ "$procs" != 0 ]; then
        echo "card busy: docker_containers=$docker_n procs=$procs" >&2
        return 0
    fi
    return 1
}

reset_count() {
    rssh "journalctl -k -b --no-pager 2>/dev/null | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r\n '
}

# ------------------------------------------------------------- acquire lock
lock_rc=0
rssh "test -e $LOCK" 2>/dev/null || lock_rc=$?
case "$lock_rc" in
    0) echo "lock present: $LOCK on $HOST -- another card run is active; failing fast" >&2; exit 5 ;;
    1) ;;
    *) echo "lock probe failed (ssh rc=$lock_rc)" >&2; exit 5 ;;
esac

busy_rc=1
card_busy || busy_rc=$?
if [ "$busy_rc" != 1 ]; then
    echo "pre-acquire card check failed/busy (rc=$busy_rc)" >&2
    exit 5
fi

# tight acquire: no sleep between the checks and mkdir
if ! rssh "mkdir $LOCK" 2>/dev/null; then
    echo "lock mkdir failed (race?): $LOCK" >&2
    exit 5
fi
OUR_LOCK=1
if ! rssh "echo '$OWNER' > $LOCK/owner" 2>/dev/null; then
    echo "cannot write lock owner; releasing" >&2
    release_lock
    exit 5
fi

# immediate post-mkdir re-check (if busy: release and exit 5)
busy_rc=1
card_busy || busy_rc=$?
if [ "$busy_rc" != 1 ]; then
    echo "post-mkdir re-check failed/busy (rc=$busy_rc); releasing lock" >&2
    release_lock
    exit 5
fi
echo "lock acquired: $LOCK owner=$OWNER"

# ------------------------------------------------------------- reset count R0
R0="$(reset_count)"
case "$R0" in
    ''|*[!0-9]*) echo "cannot read reset count R0='$R0'; aborting before run" >&2; exit 4 ;;
esac
if [ "$R0" = 2 ]; then
    echo "reset count R0=$R0 (expect 2)"
else
    echo "WARNING: reset count R0=$R0 (plan expects 2 on a fresh boot); will require R1 == R0"
fi

# clear old gate logs ONLY inside the isolated remote dir and local fetch dir
mkdir -p "$LOCAL_GATE_DIR" || exit 1
rm -f "$LOCAL_GATE_DIR"/gate_p1.log "$LOCAL_GATE_DIR"/gate_p2.log "$LOCAL_GATE_DIR"/gate_p3.log "$LOCAL_GATE_DIR"/verdict.txt
rssh "rm -f $REMOTE_DIR/run_logs/gaudi/h1493gate/*.log $REMOTE_DIR/run_logs/gaudi/h1493gate/verdict.txt" 2>/dev/null || true

# ------------------------------------------------------------- run the gate
rd_rc=0
./docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$REMOTE_DIR" \
    --build-dir "$BUILD_DIR" --env "COMPOSE_PROJECT_NAME=$PROJECT" \
    -- bash ./h1493_gate_arm.sh || rd_rc=$?
echo "run_device rc=$rd_rc"

# ------------------------------------------------------------- remote pin check
remote_md5() { # remote_md5 <name inside remote build_gaudi/>
    rssh "md5sum $REMOTE_DIR/build_gaudi/$1 2>/dev/null | awk '{print \$1}'" 2>/dev/null | tr -d '\r\n '
}
rm_bringup="$(remote_md5 gaudi-bringup)"
rm_lib="$(remote_md5 libggml-gaudi.so)"
pin_ok=1
if [ "$rm_bringup" != "$PIN_BRINGUP" ] || [ "$rm_lib" != "$PIN_LIB" ]; then
    echo "REMOTE PIN MISMATCH: gaudi-bringup=$rm_bringup (want $PIN_BRINGUP) libggml-gaudi.so=$rm_lib (want $PIN_LIB)" >&2
    pin_ok=0
else
    echo "remote pins OK: gaudi-bringup=$rm_bringup libggml-gaudi.so=$rm_lib"
fi

# ------------------------------------------------------------- reset count R1
R1="$(reset_count)"
case "$R1" in
    ''|*[!0-9]*) echo "cannot read reset count R1='$R1'" >&2; exit 4 ;;
esac
if [ "$R1" != "$R0" ]; then
    echo "RESET COUNT CHANGED: R0=$R0 R1=$R1 (device reset during gate)" >&2
    exit 4
fi
echo "reset count R1=$R1 == R0 OK"

# release before local analysis so the lock is not held during local work
release_lock

# ------------------------------------------------------------- local summary
local_check_and_table "$LOCAL_GATE_DIR"

if [ "$CHECK_BAD" != 0 ] || [ "$pin_ok" != 1 ]; then
    echo "local check failed (CHECK_BAD=$CHECK_BAD pin_ok=$pin_ok)" >&2
    exit 1
fi
case "$VERDICT" in
    GATE_VERDICT=PROCEED)
        if [ "$rd_rc" = 0 ]; then
            exit 0
        fi
        echo "verdict PROCEED but run_device rc=$rd_rc" >&2
        exit 1
        ;;
    GATE_VERDICT=BAR_FAIL)
        if [ "$rd_rc" = 2 ]; then
            exit 2
        fi
        echo "verdict BAR_FAIL but run_device rc=$rd_rc" >&2
        exit 1
        ;;
    GATE_VERDICT=FATAL|GATE_VERDICT=HANG)
        exit 1
        ;;
    *)
        echo "unknown/missing verdict '$VERDICT' (run_device rc=$rd_rc)" >&2
        exit 1
        ;;
esac
