#!/bin/bash
# h1222 S1 -- where inside scal_init does a user command submission stop
# completing?  (mme-code-research.md §11.179 B)
#
# scal's own init submits workloads with hlthunk_command_submission and waits
# each to COMPLETED. Scal::runCores (common/scal_rt.cpp:512-552) issues a
# CORE_RUN and then submits one fence program per core QMAN as a single
# multi-chunk CS. runCores runs twice -- configSchedulers (:1947) then
# configEngines (:2727) -- so the multi-chunk fence right after the 2nd
# CORE_RUN is the LAST submission of scal_init. Only configureStreams()
# (priorities) and activateEngines() (the canary that starts the firmware's
# post-init) follow.
#
#   replay (default)  LD_PRELOAD shim over hlthunk_command_submission /
#                     hlthunk_wait_for_cs / hlthunk_host_memory_map and dlsym.
#                     It records every successful submission (a ring of 32,
#                     every execute chunk), and replays the trigger CS -- ALL
#                     chunks, same qid / cb_size / flags -- from its own host
#                     buffer: once from the wait that saw it COMPLETE (still
#                     inside scal_init) and once after scal_init returns.
#
#                     runCores adds the fence with upperCP=false, so each
#                     chunk is a 16-B CpDma packet whose program sits at +128
#                     in the same mapping. The shim records that whole region
#                     and, at replay time, rewrites the packet's src_addr to
#                     its own buffer, so both replays are self-contained (they
#                     do not depend on scal's original mapping, which is
#                     unmapped before scal_init returns). WORKLOAD lines carry
#                     `cpdma=0|1 tsize=..` per chunk; REPLAY lines carry the
#                     CpDma chunk count `cpdma=..`.
#
#                     The trigger is, by default, the first completed
#                     submission after H1222_S1_CORE_RUNS successful
#                     HL_ENGINE_CORE_RUN calls (default 2 = the configEngines
#                     runCores fence; the configSchedulers fence follows the
#                     1st). If H1222_S1_AFTER is exported, it overrides the
#                     anchor with an absolute 1-based record index.
#
#                       both COMPLETED            a user CS still completes as
#                                                 late as after init: the kill
#                                                 is downstream of the source
#                                                 pass's last submission
#                       inside COMPLETED,
#                       after BUSY/TIMEDOUT       the runCores fence replay
#                                                 completes inside scal_init and
#                                                 stays BUSY after it -- the kill
#                                                 is at activateEngines/post-init
#                                                 (EXPECTED; a pending CS resets
#                                                 the device at fd close)
#                       inside BUSY/TIMEDOUT      the kill is EARLIER than the
#                                                 source pass concluded
#
#   nop               h1222's original probe, byte for byte: the shim submits a
#                     64-B NOP-only CB on H1222_S1_QID right after each of the
#                     first four hlthunk_engines_command calls and waits.
#
# The shim prints one WORKLOAD line per execute chunk (`WORKLOAD #k chunk[i]`);
# when an explicit H1222_S1_AFTER lands before the anchor it prints a NOTE, so
# a run shows whether the override names the fence. H1222_S1_AFTER is passed
# through only if the caller exported it.
#
# Usage: ./h1222_s1.sh
#   H1222_S1_MODE        replay (default) | nop
#   H1222_S1_CORE_RUNS   CORE_RUNs to anchor the trigger (default 2)
#   H1222_S1_AFTER       optional absolute 1-based trigger index (overrides)
#   H1222_S1_QID         queue index of the nop probe (default 4)
#   H1222_S1_TIMEOUT_US  wait budget per probe/replay (default 1000000)
#   H1222_IMAGE          carrier image (default h383_base.bin)
set -u

[ -d /mnt/build_gaudi ] || { echo "h1222-s1: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
LOG="$OUT/h1222_s1.${REV}.log"
MODE="${H1222_S1_MODE:-replay}"
CORE_RUNS="${H1222_S1_CORE_RUNS:-2}"
AFTER_SET=0
if [ -n "${H1222_S1_AFTER:-}" ]; then
    AFTER_SET=1
    SELECTOR="after=$H1222_S1_AFTER"
else
    SELECTOR="core_runs=$CORE_RUNS"
fi
echo "h1222-s1 rev=$REV out=$OUT mode=$MODE qid=${H1222_S1_QID:-4} $SELECTOR"

command -v gcc >/dev/null 2>&1 || { echo "h1222-s1: no gcc in this container -- cannot build the shim" >&2; exit 2; }
[ -f h1222_s1_preload.c ] || { echo "h1222-s1: h1222_s1_preload.c not in $PWD -- copy it into build_gaudi/ first (run_device.sh ships build_gaudi/ only)" >&2; exit 2; }
# the run service mounts /mnt/build_gaudi read-exec (:rx), so the .so goes to a writable dir
BUILD_DIR="${H1222_S1_BUILD_DIR:-/tmp/h1222s1}"
mkdir -p "$BUILD_DIR" || { echo "h1222-s1: cannot create build dir $BUILD_DIR" >&2; exit 2; }
gcc -O2 -Wall -shared -fPIC -o "$BUILD_DIR/libh1222s1.so" h1222_s1_preload.c || { echo "h1222-s1: shim build failed" >&2; exit 2; }
ls -l "$BUILD_DIR/libh1222s1.so"

echo "--- gaudi-bringup h696_mixed cell=mme with the S1 shim preloaded ---"
RUN_ENV=(GAUDI_H696_CELL=mme
         GAUDI_MCARR_IMAGE="${H1222_IMAGE:-h383_base.bin}"
         GAUDI_MCARR_SETTLE_MS="${GAUDI_MCARR_SETTLE_MS:-1000}"
         H1222_S1_MODE="$MODE"
         H1222_S1_CORE_RUNS="$CORE_RUNS"
         H1222_S1_QID="${H1222_S1_QID:-4}"
         H1222_S1_TIMEOUT_US="${H1222_S1_TIMEOUT_US:-1000000}")
if [ "$AFTER_SET" -eq 1 ]; then
    RUN_ENV+=(H1222_S1_AFTER="$H1222_S1_AFTER")
fi
RUN_ENV+=(LD_PRELOAD="$BUILD_DIR/libh1222s1.so")
env "${RUN_ENV[@]}" ./gaudi-bringup h696_mixed >"$LOG" 2>&1
RC=$?
echo "  rc=$RC log=$LOG"
grep -E '^\[h1222-s1\]' "$LOG" | sed 's/^/  /'
echo "  --- host rung ---"
grep -E '^\[H696\]' "$LOG" | sed 's/^/  /'

if [ "$MODE" = "nop" ]; then
    if grep -q 'MOCK launcher' "$LOG"; then echo "h1222-s1: MOCK launcher -- nothing ran" >&2; exit 2; fi
    if ! grep -q 'PROBE' "$LOG"; then echo "h1222-s1: NO PROBE RAN (the hook was not interposed or runCores was not reached)" >&2; exit 2; fi
    if grep -q 'PROBE .* -> COMPLETED' "$LOG"; then
        if grep -q 'PROBE .* -> BUSY' "$LOG"; then
            echo "h1222-s1 MIXED: some probe completed and some stayed BUSY -- read the log"
            exit 1
        fi
        echo "h1222-s1: every probe COMPLETED inside scal_init -- the kill is at activateEngines or after init"
        exit 0
    fi
    echo "h1222-s1: a probe stayed BUSY inside scal_init -- the kill is earlier than the source pass concluded"
    exit 1
fi

# ---- replay mode verdict ---------------------------------------------------
if grep -q 'MOCK launcher' "$LOG"; then echo "h1222-s1: MOCK launcher -- nothing ran" >&2; exit 2; fi
if [ "$RC" -eq 137 ] || [ "$RC" -eq 138 ]; then
    echo "h1222-s1: the rung was killed (rc=$RC) -- no verdict" >&2
    exit 2
fi

INSIDE_LINE="$(grep -E '^\[h1222-s1\] REPLAY inside scal_init \(workload #[0-9]+ ' "$LOG" | tail -n 1)"
AFTER_LINE="$(grep -E '^\[h1222-s1\] REPLAY after scal_init \(workload #[0-9]+ ' "$LOG" | tail -n 1)"

inside_status=""
case "$INSIDE_LINE" in
    *"-> COMPLETED "*) inside_status="COMPLETED" ;;
    *"-> BUSY "*)      inside_status="BUSY" ;;
    *"-> TIMEDOUT "*)  inside_status="TIMEDOUT" ;;
    *"-> ABORTED "*)   inside_status="ABORTED" ;;
    *)                 inside_status="" ;;
esac
after_status=""
case "$AFTER_LINE" in
    *"-> COMPLETED "*) after_status="COMPLETED" ;;
    *"-> BUSY "*)      after_status="BUSY" ;;
    *"-> TIMEDOUT "*)  after_status="TIMEDOUT" ;;
    *"-> ABORTED "*)   after_status="ABORTED" ;;
    *)                 after_status="" ;;
esac

if [ -z "$inside_status" ]; then
    if [ -n "$INSIDE_LINE" ]; then
        echo "h1222-s1: inside-init replay result is not COMPLETED/BUSY/TIMEDOUT/ABORTED -- $INSIDE_LINE"
    elif grep -q 'REPLAY after scal_init: NO TRIGGER WORKLOAD RECORDED' "$LOG"; then
        if [ "$AFTER_SET" -eq 1 ]; then
            echo "h1222-s1: no trigger workload recorded -- H1222_S1_AFTER=$H1222_S1_AFTER did not name a completed, fully-copied record; check the WORKLOAD lines"
        else
            echo "h1222-s1: no trigger workload recorded -- no completed submission after $CORE_RUNS CORE_RUN(s) or the CB copy was skipped; check the WORKLOAD lines"
        fi
    elif ! grep -q '^\[h1222-s1\] WORKLOAD #' "$LOG"; then
        echo "h1222-s1: no WORKLOAD lines -- the hlthunk_command_submission hook was not reached (or scal_init was not wrapped); read the log"
    else
        echo "h1222-s1: no inside-init replay line -- the trigger workload did not reach a COMPLETED wait; read the log"
    fi
    exit 2
fi

if [ "$inside_status" = "COMPLETED" ]; then
    case "$after_status" in
        "COMPLETED")
            echo "h1222-s1: both replays COMPLETED"
            exit 0
            ;;
        "BUSY"|"TIMEDOUT")
            echo "h1222-s1: the runCores fence replay completes inside scal_init and stays BUSY after it -- the kill is at activateEngines / post-init (the pending CS resets the device at fd close)"
            exit 1
            ;;
        *)
            if [ -z "$after_status" ]; then
                echo "h1222-s1: inside-init replay COMPLETED but no after-init replay line -- read the log"
            else
                echo "h1222-s1: inside-init replay COMPLETED, after-init status $after_status -- read the log"
            fi
            exit 2
            ;;
    esac
fi

if [ "$inside_status" = "BUSY" ] || [ "$inside_status" = "TIMEDOUT" ]; then
    echo "h1222-s1: the replay stays BUSY already inside scal_init -- the kill is EARLIER than the source pass concluded"
    exit 1
fi

echo "h1222-s1: inside-init replay status $inside_status -- read the log"
exit 2
