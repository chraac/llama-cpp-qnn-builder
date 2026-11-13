#!/bin/bash
# h217 -- the M6 raw-scal replay (§11.52): production's own ECB list bytes on
# the MME QMAN. ONE card run, direct ssh (NO container), 0 model loads, reset
# risk. Preparation is card-free; this script is the phase-2 arm.
#
# Question: with production's captured region published at hbm_shared+0x8000,
# does the MME QMAN consume the list -- does the `cmd` shadow at
# MME_CTRL_LO+0x004 move off 0?
#
# WHAT THE BINARY DOES (source-verified: /tmp/scalcfg/ecb_replay.c, 9698 B):
#   hlthunk_open(0000:01:00.0) + SET_MODE; scal_init; allocates ccb/stage in
#   host_shared and a 64 KB region in hbm_shared; publishes the capture with
#   ONE 2 KB PDMA of prod_region.bin[0..2047] to region.device_address+0x8000
#   and reads back 4 B (expect 0x007c0003); then submits production's launch
#   program (4-base UPDATE_RECIPE_BASE, target-36 alloc barrier, MME+TPC
#   dispatches to core+0x8100/0x8400, 4-group barrier, fence inc).  It reads
#   8 B at MME_CTRL_LO (0x1000007ffc0cb000) before the submit and 8 B after
#   the completion-group wait, and prints
#       [rpy] mme ctrl <b0> <b1> -> <a0> <a1>  consumed=<YES|no>
#   where b1/a1 are the `cmd` dword at MME_CTRL_LO+0x004.  THE BINARY PRINTS
#   THE WITNESS ITSELF -- this driver adds no device read.
#
# PLAN <-> SOURCE CAVEATS (record, do not paper over):
#   * the binary's pass predicate is a1 == 0x000083FF -- h48's nullDesc word --
#     not "cmd != 0".  This driver records the raw dwords and applies the
#     plan's rule (B = cmd moved off 0) separately.
#   * `after` is sampled immediately after the scheduler completion wait; there
#     is no settle delay, so a late engine consume can be missed (false A).
#   * only the first 2 KB of the capture is copied (all 119 non-zero bytes are
#     in 0x0..0x511, §11.51).  Recipe bases 0..2 are this process's zeroed
#     region (0x0/0x600/0x0); production's were the uncaptured dcore pool
#     (0x100160015a000600 / 0x100160015a000000, §11.50).  A zero cmd therefore
#     cannot be attributed to the capture alone.
#   * no MME output buffer is read back: the run can witness CB consumption,
#     never a computed result.
#
# TRAPS CARRIED IN:
#   * TWO STALE previous-session jobs are queued on the card host as
#       bash -c 'until test -e /dev/accel0; do sleep 5; done; ... ecb_replay'
#     (PIDs 744747, 751427 at preparation).  When the node flaps present they
#     will RUN the replay and REBUILD /tmp/scalcfg/ecb_replay from an older
#     diagnostic source.  This driver stops on them; --kill-stale kills only
#     those exact PIDs (cmdline contains 'until test -e /dev/accel0').
#   * DEVICE NODE: the canonical udev node is /dev/accel/accel0 (261:0, stable
#     16/16 samples at preparation).  The top-level /dev/accel0 alias was
#     ABSENT for minutes at preparation (and present only in short transients)
#     and /dev/accel_controlD0 follows it -- do not gate on the alias.  The
#     binary opens by PCI busid, not by node path, so the alias does not matter
#     to the run; the canonical node is the presence witness.  Absent ->
#     wait 60 s, re-check once, stop.
#   * reset_upon_device_release=Y: the hlthunk_close at the end of the replay
#     itself triggers a reset (~40 s).  Expect the post-run reset window even
#     on a clean exit.
#   * /mnt/run_logs exists only INSIDE the gaudi container, and
#     ~/gaudi-device/run_logs/gaudi is root-owned (not writable by chraac).  A
#     direct ssh run therefore tee's on the card host at
#     /tmp/h217_logs/h217_replay.<rev>.log (+ habana/scal_log.txt), and both are
#     fetched into <builder>/run_logs/gaudi/device/ as h217_replay.<rev>.log and
#     h217_scal.<rev>.log.  The local tee is the fallback if scp fails.
#   * `dmesg` is not readable by chraac (dmesg_restrict); `journalctl -k` is.
#   * no second arm on a reset: wait <=60 s for the node, record, stop.
#
# REV PROVENANCE: the replay is a SCRATCH binary -- there is no build_rev.txt.
#   The log name uses the dev source rev (default cbf839ee4; H217_REV overrides)
#   because the run is not produced by any builder tree.  The builder tip is
#   recorded in the log header for the driver's own provenance.
#
# Usage:
#   bash docker-gaudi/h217_probe.sh [--host H] [--rev REV] [--check-only]
#        [--parse-only] [--kill-stale] [--no-parse]
#   Exit: 0 decisive, 1 stop/undetermined, 2 no device opened (question
#   untouched; safe to re-arm).
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
LOGDIR="$ROOT/run_logs/gaudi/device"
HOST="${GAUDI_HOST:-chraac@192.168.1.115}"
CARD_DIR="${H217_CARD_DIR:-/tmp/scalcfg}"
CARD_LOG="${H217_CARD_LOG:-/tmp/h217_logs}"
REV="${H217_REV:-cbf839ee4}"

# artifacts vetted at h217 phase 1 (2026-11-13); a rebuild invalidates the prep
BIN_MD5=6a1f309fbd03b0eb72dfe5e870983f46
SRC_MD5=77d3689fed81b318a6e7f196b7653e72
IMG_MD5=6effb49ee81af49912586375e59d87a5

SSH="ssh -o ConnectTimeout=10 -o BatchMode=yes $HOST"
do_check=1
do_run=1
do_parse=1
kill_stale=0

while [ $# -gt 0 ]; do
    case "$1" in
        --host)       HOST="$2"; SSH="ssh -o ConnectTimeout=10 -o BatchMode=yes $HOST"; shift 2 ;;
        --rev)        REV="$2"; shift 2 ;;
        --check-only) do_run=0; do_parse=0; do_check=1; shift ;;
        --parse-only) do_run=0; do_check=0; do_parse=1; shift ;;
        --kill-stale) kill_stale=1; shift ;;
        --no-parse)   do_parse=0; shift ;;
        -h|--help)    sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 0 ;;
        *)            echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
done

BTIP="$(git -C "$ROOT" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)"
LOG="$LOGDIR/h217_replay.$REV.log"
SCALLOG="$LOGDIR/h217_scal.$REV.log"

echo "h217 M6 raw-scal replay: run=$do_run parse=$do_parse rev=$REV kill_stale=$kill_stale"
echo "  host : $HOST"
echo "  card : $CARD_DIR/ecb_replay  (scratch binary, no build_rev)"
echo "  logs : $LOG"
echo "  prov : dev source rev $REV; builder tip $BTIP (driver only)"

# ---------------------------------------------------------------------------
# device node precheck -- the canonical udev node /dev/accel/accel0 (261:0);
# require 3 consecutive present samples (the top-level /dev/accel0 alias flaps)
# ---------------------------------------------------------------------------
sample_node() {
    $SSH 'if test -e /dev/accel/accel0; then echo present; else echo absent; fi' 2>/dev/null
}

node_stable() {
    local i
    for i in 1 2 3; do
        [ "$(sample_node)" = present ] || return 1
        [ "$i" -lt 3 ] && sleep 2
    done
    return 0
}

show_node() {
    $SSH 'ls -l /dev/accel/accel0 2>&1; ls -l /dev/accel0 /dev/accel_controlD0 2>/dev/null || echo "  (top-level /dev/accel* alias absent -- expected, not the gate)"' 2>/dev/null | sed 's/^/  dev: /'
}

precheck_node() {
    if node_stable; then
        show_node
        return 0
    fi
    echo "  /dev/accel/accel0 ABSENT (or not stable) on $HOST -- waiting 60 s and re-checking once"
    sleep 60
    if node_stable; then
        echo "  /dev/accel/accel0 is back"
        show_node
        return 0
    fi
    echo "FAIL: /dev/accel/accel0 still absent after 60 s -- stopping (no run; one arm per question)" >&2
    $SSH 'ls -l /dev/accel/accel0 2>&1 || true; ls -l /dev/accel0 2>&1 || true; journalctl -k --since "-10 min" --no-pager 2>/dev/null | grep -iE "habanalabs|reset" | tail -5 || true' >&2 || true
    return 1
}

# ---------------------------------------------------------------------------
# device contention -- the exact checks
#   1. docker ps: no gaudi container may be running
#   2. pgrep -af: no ecb_replay/llama-cli/llama-bench/test-backend-ops/
#      gaudi-bringup process (the [x] form keeps the check from matching itself)
#   3. /proc/*/fd: no open /dev/accel* fd (same-user view; lsof may need root)
# ---------------------------------------------------------------------------
PROCS_RE='[e]cb_replay|[l]lama-cli|[l]lama-bench|[t]est-backend-ops|[g]audi-bringup'

list_procs() { $SSH "pgrep -af '$PROCS_RE' 2>/dev/null || true"; }

check_contention() {
    local bad=0 c p h pid

    c=$($SSH 'docker ps --format "{{.Names}}" 2>/dev/null | grep -i gaudi || true')
    if [ -n "$c" ]; then
        echo "FAIL: gaudi container(s) running ('docker ps --format {{.Names}} | grep -i gaudi'):"
        echo "$c" | sed 's/^/  /'
        bad=1
    else
        echo "  docker ps: no gaudi container"
    fi

    p=$(list_procs)
    if [ -n "$p" ]; then
        echo "FAIL: compute process(es) present ('pgrep -af \"$PROCS_RE\"'):"
        echo "$p" | cut -c1-140 | sed 's/^/  /'
        if [ "$kill_stale" -eq 1 ]; then
            for pid in $(echo "$p" | awk '{print $1}'); do
                if $SSH "grep -aq 'until test -e /dev/accel/accel0\|until test -e /dev/accel0' /proc/$pid/cmdline 2>/dev/null"; then
                    echo "  --kill-stale: killing stale queued replay pid $pid"
                    $SSH "kill $pid" || { echo "  FAIL: kill $pid"; bad=1; }
                else
                    echo "  pid $pid is NOT the known stale flap job -- not killed"
                    bad=1
                fi
            done
            sleep 1
            p=$(list_procs)
            if [ -n "$p" ]; then
                echo "FAIL: still present after --kill-stale:"
                echo "$p" | cut -c1-140 | sed 's/^/  /'
                bad=1
            fi
        else
            echo "  these are the previous session's queued replays: when the node flaps"
            echo "  present they will run the replay AND rebuild the binary from an older"
            echo "  diagnostic source.  Re-run with --kill-stale (kills only those PIDs)."
            bad=1
        fi
    else
        echo "  pgrep: no ecb_replay/llama/test-backend-ops/gaudi-bringup process"
    fi

    h=$($SSH 'for f in /proc/[0-9]*/fd/*; do readlink "$f" 2>/dev/null; done | grep "/dev/accel" | sort -u || true')
    if [ -n "$h" ]; then
        echo "FAIL: /dev/accel* fd(s) held (same-user /proc scan):"
        echo "$h" | sed 's/^/  /'
        bad=1
    else
        echo "  /proc/*/fd: no /dev/accel* holder in the chraac view"
    fi
    h=$($SSH 'lsof -t /dev/accel/accel0 2>/dev/null || true')
    if [ -n "$h" ]; then
        echo "FAIL: lsof reports holder(s) of /dev/accel/accel0: $h"
        bad=1
    else
        echo "  lsof: no reported holder (root processes are not visible to chraac)"
    fi
    return $bad
}

# ---------------------------------------------------------------------------
# artifact preconditions -- sizes + the hashes vetted at phase 1
# ---------------------------------------------------------------------------
check_artifacts() {
    local out
    out=$($SSH "for f in $CARD_DIR/ecb_replay $CARD_DIR/ecb_replay.c $CARD_DIR/prod_region.bin; do if test -s \$f; then stat -c '%n %s' \$f; md5sum \$f; else echo \"MISSING \$f\"; fi; done")
    echo "$out" | sed 's/^/  art: /'
    if echo "$out" | grep -q MISSING; then
        echo "FAIL: a replay artifact is missing" >&2
        return 1
    fi
    if [ "${H217_SKIP_MD5:-0}" != 1 ]; then
        echo "$out" | grep -q "$BIN_MD5" || { echo "FAIL: ecb_replay md5 != $BIN_MD5 (rebuilt since phase 1?)" >&2; return 1; }
        echo "$out" | grep -q "$SRC_MD5" || { echo "FAIL: ecb_replay.c md5 != $SRC_MD5 (source changed since phase 1)" >&2; return 1; }
        echo "$out" | grep -q "$IMG_MD5" || { echo "FAIL: prod_region.bin md5 != $IMG_MD5 (capture changed)" >&2; return 1; }
        echo "  hashes match the phase-1 vetting"
    fi
    return 0
}

# ---------------------------------------------------------------------------
# the one run (verbatim §11.52 command + the logging env)
# ---------------------------------------------------------------------------
run_once() {
    local st
    mkdir -p "$LOGDIR" || return 1
    : > "$LOG"
    $SSH "mkdir -p $CARD_LOG/habana && cd $CARD_DIR && { echo \"h217 replay rev=$REV builder=$BTIP host=\$(hostname) date=\$(date -Is)\"; echo \"cmd: cd $CARD_DIR && LD_LIBRARY_PATH=/usr/lib/habanalabs LOG_LEVEL_SCAL=1 HABANA_LOGS=$CARD_LOG/habana timeout 240 ./ecb_replay\"; echo \"artifact md5 (phase-1 pin): bin=$BIN_MD5 src=$SRC_MD5 img=$IMG_MD5\"; LD_LIBRARY_PATH=/usr/lib/habanalabs LOG_LEVEL_SCAL=1 HABANA_LOGS=$CARD_LOG/habana timeout 240 ./ecb_replay 2>&1; echo REPLAY_EXIT=\$?; } | tee $CARD_LOG/h217_replay.$REV.log" | tee -a "$LOG"
    st=${PIPESTATUS[0]}
    # fetch the card-side copy (authoritative) and the scal logger's own file
    scp -q "$HOST:$CARD_LOG/h217_replay.$REV.log" "$LOG" 2>/dev/null \
        || echo "WARN: card-side run log not fetched; the local tee above is authoritative" | tee -a "$LOG"
    scp -q "$HOST:$CARD_LOG/habana/scal_log.txt" "$SCALLOG" 2>/dev/null \
        || echo "WARN: could not fetch $CARD_LOG/habana/scal_log.txt" | tee -a "$LOG"
    scp -q "$HOST:$CARD_LOG/habana/hl_logger.log" "$LOGDIR/h217_hllogger.$REV.log" 2>/dev/null || true
    echo "--- ssh/timeout status $st" | tee -a "$LOG"
    return 0
}

# ---------------------------------------------------------------------------
# after the run: reset detection + the kernel record.  No second arm, ever.
# ---------------------------------------------------------------------------
post_run() {
    local i reset
    if node_stable; then
        echo "--- after the run: /dev/accel/accel0 present" | tee -a "$LOG"
    else
        echo "--- after the run: /dev/accel/accel0 ABSENT -- reset/flap window; waiting up to 60 s (NO second arm)" | tee -a "$LOG"
        for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
            sleep 5
            if node_stable; then
                echo "--- node stable again after ~$((i * 5)) s" | tee -a "$LOG"
                break
            fi
        done
        node_stable || echo "--- node did not return within 60 s (record and stop)" | tee -a "$LOG"
    fi
    # reset_upon_device_release=Y: hlthunk_close triggers a reset on a CLEAN exit
    # too, so a reset line is expected.  Wait (<=60 s) for it to finish.
    reset=$($SSH 'journalctl -k --since "-10 min" --no-pager 2>/dev/null | grep -iE "Going to reset device|Successfully finished resetting|Killing user process" | tail -6')
    if [ -n "$reset" ]; then
        echo "--- RESET evidence (journalctl -k, last 10 min):" | tee -a "$LOG"
        echo "$reset" | sed 's/^/  /' | tee -a "$LOG"
        if echo "$reset" | grep -qi 'Going to reset device' \
           && ! echo "$reset" | grep -qi 'Successfully finished resetting'; then
            echo "--- reset in progress; waiting up to 60 s for it to finish (no second arm)" | tee -a "$LOG"
            for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
                sleep 5
                if $SSH 'journalctl -k --since "-3 min" --no-pager 2>/dev/null | grep -qi "Successfully finished resetting"'; then
                    echo "--- reset finished after ~$((i * 5)) s" | tee -a "$LOG"
                    break
                fi
            done
        fi
    else
        echo "--- no reset line in the last 10 min" | tee -a "$LOG"
    fi
    # dmesg is not readable by chraac; journalctl -k is the equivalent record
    $SSH 'journalctl -k --since "-10 min" --no-pager 2>/dev/null | grep -iE "QM:|err cause|OPCODE|HBW|PDMA|CP error" | tail -30' | tee -a "$LOG"
    return 0
}

# ---------------------------------------------------------------------------
# parse the witness: LoadFWDccm, the chunk readback, cmd before/after
# ---------------------------------------------------------------------------
parse() {
    local rc=0 ctl b0 b1 a0 a1 fd chunk
    echo "--- witness: LoadFWDccm ... eng_mme_cmpt"
    local src="$SCALLOG"
    if [ ! -s "$src" ] || ! grep -q 'LoadFWDccm' "$src" 2>/dev/null; then
        [ -s "$LOGDIR/h217_hllogger.$REV.log" ] && src="$LOGDIR/h217_hllogger.$REV.log"
    fi
    if [ -s "$src" ] && grep -q 'LoadFWDccm' "$src"; then
        grep -m1 'LoadFWDccm.*eng_mme_cmpt' "$src" | sed 's/^/  /'
        grep -q 'LoadFWDccm.*eng_mme_cmpt' "$src" \
            || { echo "  !! LoadFWDccm present but no eng_mme_cmpt line"; rc=1; }
    else
        echo "  !! no LoadFWDccm line in ${src} (logger env? device never opened?)"
        rc=1
    fi

    echo "--- the replay's own output"
    grep -E '^\[rpy\]' "$LOG" | sed 's/^/  /' || true

    fd=$(sed -n 's/^\[rpy\] fd=//p' "$LOG" | head -n 1)
    if [ -n "$fd" ] && [ "$fd" -lt 0 ] 2>/dev/null; then
        echo "--- NO DEVICE OPENED (fd=$fd): the question is untouched; safe to re-arm"
        return 2
    fi

    chunk=$(grep -m1 '\[rpy\] chunk 0:' "$LOG" || true)
    if [ -n "$chunk" ]; then
        echo "--- capture landing (expect 0x007c0003 in the first dword)"
        echo "  $chunk" | sed 's/^/  /'
    else
        echo "  !! no chunk-0 readback line"
        rc=1
    fi

    ctl=$(grep -m1 '\[rpy\] mme ctrl' "$LOG" || true)
    if [ -z "$ctl" ]; then
        echo "--- NO cmd WITNESS: the run stopped before the MME_CTRL read (reset?)"
        return 1
    fi
    read -r b0 b1 a0 a1 <<EOF
$(echo "$ctl" | awk '{print $4, $5, $7, $8}')
EOF
    if [ -z "$b1" ] || [ -z "$a1" ]; then
        echo "  !! could not parse the mme ctrl line: $ctl"
        return 1
    fi
    echo "--- cmd witness (MME_CTRL_LO+0x004 = the second dword at 0x1000007ffc0cb000)"
    echo "  before: status=$b0 cmd=$b1"
    echo "  after : status=$a0 cmd=$a1"
    if [ "$a1" = "00000000" ]; then
        echo "  VERDICT: FALSIFIER A -- cmd stayed 0 with production's own bytes"
    else
        echo "  VERDICT: FALSIFIER B -- cmd moved off 0"
    fi
    if [ "$a1" = "000083ff" ]; then
        echo "  (the binary's own predicate a1 == 0x000083FF is MET -- the h48 nullDesc word)"
    elif [ "$a1" != "00000000" ]; then
        echo "  (binary prints consumed=no unless a1 == 0x000083FF; the plan's rule is"
        echo "   'moved off 0', so the raw value above is the datum -- do not quote consumed=)"
    fi
    return $rc
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
if [ "$do_check" -eq 1 ]; then
    precheck_node     || exit 1
    check_contention  || { echo "STOP: device contention (see above); no run"; exit 1; }
    check_artifacts   || { echo "STOP: artifact precondition failed; no run"; exit 1; }
fi

if [ "$do_run" -eq 1 ]; then
    run_once          || exit 1
    post_run
    # a device run happened: exactly once, no second arm under any outcome
fi

if [ "$do_parse" -eq 1 ]; then
    parse
    exit $?
fi
exit 0
