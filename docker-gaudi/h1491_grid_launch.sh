#!/bin/bash
# h1491 per-op Q8 floor grid launcher -- runs on the Windows dev box from the
# builder root:
#   bash docker-gaudi/h1491_grid_launch.sh [run]
#
# Stages docker-gaudi/h1491_grid_arm.sh into build_gaudi_p3_ctrl/ (scripts under
# docker-gaudi/ are NOT synced by run_device.sh), takes the card lock
# /tmp/gaudi_card.lock on chraac@192.168.1.115 ONCE for the whole 20-run grid
# (strict non-polling fail-fast), records the KMD reset count R0, clears the
# old grid logs under the ISOLATED remote dir, runs:
#
#   ./docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --remote-dir ~/gaudi-device-p3grid \
#       --build-dir h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_ctrl \
#       --env COMPOSE_PROJECT_NAME=gaudi-p3grid \
#       -- ./h1491_grid_arm.sh grid
#
# then checks R1 == R0, releases the lock and prints the local summary table.
#
# Remote isolation (verified in docker-gaudi/run_device.sh + docker-compose-run.yml):
#   * --remote-dir ~/gaudi-device-p3grid -> compose cwd is
#     ~/gaudi-device-p3grid/docker-gaudi. docker-compose-run.yml has no
#     top-level `name:` and run_device.sh passes no `-p`, so
#     COMPOSE_PROJECT_NAME=gaudi-p3grid (forwarded through
#     `env $_run_envs docker compose`, run_device.sh:290-296,351,369) selects an
#     isolated compose project. Bind mounts ../build_gaudi and ../run_logs are
#     relative to the compose file dir, so they resolve inside
#     ~/gaudi-device-p3grid. Shared ~/gaudi-device is never touched.
#   * run_device.sh:376-383 fetches remote <remote-dir>/run_logs/gaudi/ (the
#     container's /mnt/run_logs/gaudi/) into <builder>/run_logs/gaudi/device/,
#     so the grid's /mnt/run_logs/gaudi/h1491grid/ SUMMARY lands locally at
#         run_logs/gaudi/device/h1491grid/summary.tsv
#     with raw logs next to it (g_p<P>_<ROWS>x<K>_<arm>.log). The arm script's
#     own stdout is run_device.sh's command log:
#         run_logs/gaudi/device/._h1491_grid_arm.sh_grid.<rev>.log
#
# exit codes: 0 ok; 2 bad usage; 3 lock present / card busy before acquire or
# ssh probe failed; 4 reset count unreadable or R1 != R0; 5 busy on the
# post-mkdir re-check; otherwise run_device.sh's exit status.
set -u

cd "$(dirname "$0")/.." || exit 1
MODE="${1:-run}"
if [ "$MODE" != "run" ]; then
    echo "usage: bash docker-gaudi/h1491_grid_launch.sh [run]" >&2
    exit 2
fi

HOST="chraac@192.168.1.115"
REMOTE_DIR="~/gaudi-device-p3grid"
BUILD_DIR="h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_ctrl"
PROJECT="gaudi-p3grid"
LOCK="/tmp/gaudi_card.lock"
OWNER="p3-grid-$$"
LOCAL_GRID_DIR="run_logs/gaudi/device/h1491grid"

rssh() { ssh -n "$HOST" "$@"; }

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

# ------------------------------------------------------------- stage arm script
mkdir -p "$BUILD_DIR" || exit 1
cp docker-gaudi/h1491_grid_arm.sh "$BUILD_DIR/h1491_grid_arm.sh" || exit 1
sed -i 's/\r$//' "$BUILD_DIR/h1491_grid_arm.sh" || exit 1
chmod +x "$BUILD_DIR/h1491_grid_arm.sh" 2>/dev/null || true
staged_cr="$(tr -cd '\r' < "$BUILD_DIR/h1491_grid_arm.sh" | wc -c | tr -d ' ')"
if [ "$staged_cr" != 0 ]; then
    echo "staged arm script has $staged_cr CR bytes: $BUILD_DIR/h1491_grid_arm.sh" >&2
    exit 1
fi
echo "staged arm script: $BUILD_DIR/h1491_grid_arm.sh (CR=$staged_cr)"

# ------------------------------------------------------------- acquire lock
lock_rc=0
rssh "test -e $LOCK" 2>/dev/null || lock_rc=$?
case "$lock_rc" in
    0) echo "lock present: $LOCK on $HOST -- another card run is active; failing fast" >&2; exit 3 ;;
    1) ;;
    *) echo "lock probe failed (ssh rc=$lock_rc)" >&2; exit 3 ;;
esac

busy_rc=1
card_busy || busy_rc=$?
if [ "$busy_rc" != 1 ]; then
    echo "pre-acquire card check failed/busy (rc=$busy_rc)" >&2
    exit 3
fi

# tight acquire: no sleep between the checks and mkdir
if ! rssh "mkdir $LOCK" 2>/dev/null; then
    echo "lock mkdir failed (race?): $LOCK" >&2
    exit 3
fi
OUR_LOCK=1
if ! rssh "echo '$OWNER' > $LOCK/owner" 2>/dev/null; then
    echo "cannot write lock owner; releasing" >&2
    release_lock
    exit 3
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
    ''|*[!0-9]*) echo "cannot read reset count R0='$R0'" >&2; exit 4 ;;
esac
echo "reset count R0=$R0 (expect 2)"

# clear old grid logs ONLY inside the isolated remote dir
rssh "rm -f $REMOTE_DIR/run_logs/gaudi/h1491grid/*.log $REMOTE_DIR/run_logs/gaudi/h1491grid/summary.tsv" 2>/dev/null || true

# ------------------------------------------------------------- run the grid
rd_rc=0
./docker-gaudi/run_device.sh --host "$HOST" --remote-dir "$REMOTE_DIR" \
    --build-dir "$BUILD_DIR" --env "COMPOSE_PROJECT_NAME=$PROJECT" \
    -- ./h1491_grid_arm.sh grid
rd_rc=$?
echo "run_device rc=$rd_rc"

# ------------------------------------------------------------- reset count R1
R1="$(reset_count)"
case "$R1" in
    ''|*[!0-9]*) echo "cannot read reset count R1='$R1'" >&2; exit 4 ;;
esac
if [ "$R1" != "$R0" ]; then
    echo "RESET COUNT CHANGED: R0=$R0 R1=$R1 (device reset during grid)" >&2
    exit 4
fi
echo "reset count R1=$R1 == R0 OK"

release_lock

# ------------------------------------------------------------- local summary
SUMMARY="$LOCAL_GRID_DIR/summary.tsv"
sum_rc=0
if [ ! -s "$SUMMARY" ]; then
    echo "no local summary at $SUMMARY (grid produced no rows)"
    sum_rc=1
else
    awk -F'\t' '
    BEGIN {
        so["17408x5120"] = 1; so["5120x17408"] = 2; so["6144x5120"] = 3
        so["5120x12288"] = 4; so["5120x10240"] = 5
    }
    $1 == "GRIDROW" {
        p = $2; s = $3; a = $4; n = $5; u = $6 + 0; e = $7 + 0
        k = s SUBSEP n
        if (!(k in seen)) { seen[k] = 1; nk++; sh[nk] = s; nn[nk] = n }
        v[a SUBSEP p SUBSEP k] = u
        if (a == "strip") es[p SUBSEP k] = e
        rows++
    }
    END {
        for (i = 1; i <= nk; i++)
            for (j = i + 1; j <= nk; j++)
                if (so[sh[j]] < so[sh[i]] || (so[sh[j]] == so[sh[i]] && nn[j] + 0 < nn[i] + 0)) {
                    ts = sh[i]; sh[i] = sh[j]; sh[j] = ts
                    tn = nn[i]; nn[i] = nn[j]; nn[j] = tn
                }
        printf "summary rows=%d cells=%d (local %s)\n", rows, nk, FILENAME
        printf "%-12s %3s | %9s %7s | %9s %7s | %7s | %6s %6s %8s | %s\n", \
            "shape", "n", "tpc_mean", "tpc_spr", "strip_mean", "strip_spr", "win%", \
            "r_p1", "r_p2", "r_spr", "strip_eng p1/p2"
        rmin = -1; rmax = -1; rmaxspr = 0
        for (i = 1; i <= nk; i++) {
            k = sh[i] SUBSEP nn[i]
            tp1 = v["tpc" SUBSEP 1 SUBSEP k];   tp2 = v["tpc" SUBSEP 2 SUBSEP k]
            sp1 = v["strip" SUBSEP 1 SUBSEP k]; sp2 = v["strip" SUBSEP 2 SUBSEP k]
            if (tp1 == "" || tp2 == "" || sp1 == "" || sp2 == "") {
                printf "%-12s %3s | MISSING (tpc %s/%s strip %s/%s)\n", sh[i], nn[i], tp1, tp2, sp1, sp2
                missing++
                continue
            }
            tm = (tp1 + tp2) / 2; tspr = tp1 - tp2; if (tspr < 0) tspr = -tspr
            sm = (sp1 + sp2) / 2; sspr = sp1 - sp2; if (sspr < 0) sspr = -sspr
            win = (tm - sm) / tm * 100
            r1 = sp1 / tp1; r2 = sp2 / tp2
            rs = r1 - r2; if (rs < 0) rs = -rs
            if (rmin < 0 || r1 < rmin) rmin = r1
            if (rmin < 0 || r2 < rmin) rmin = r2
            if (rmax < 0 || r1 > rmax) rmax = r1
            if (rmax < 0 || r2 > rmax) rmax = r2
            if (rs > rmaxspr) rmaxspr = rs
            printf "%-12s %3d | %9.2f %7.2f | %9.2f %7.2f | %6.2f%% | %6.3f %6.3f %8.4f | %s/%s\n", \
                sh[i], nn[i], tm, tspr, sm, sspr, win, r1, r2, rs, \
                es[1 SUBSEP k], es[2 SUBSEP k]
        }
        printf "strip/tpc ratio: min %.3f max %.3f; max pass spread %.4f; missing cells %d\n", \
            rmin, rmax, rmaxspr, missing + 0
    }
    ' "$SUMMARY"
    sum_rc=$?
fi

if [ "$rd_rc" != 0 ]; then
    exit "$rd_rc"
fi
if [ "$sum_rc" != 0 ]; then
    exit 1
fi
exit 0
