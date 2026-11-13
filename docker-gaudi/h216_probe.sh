#!/bin/bash
# h216 -- the S12 host->TPC mailbox wake probe (one model-free container).
#
# Question: does a TPC's cached scalar load observe a host-mapped write, and
# what does the wake cost against a normal launch of the same kernel?
#
# The rung is `gaudi-bringup poll_gate` (dev, backend tests only). One host page
# is hlthunk-mapped; the h213 poll kernel's `flag` operand points at it and its
# `out` operand at device SRAM. The descriptor's sync object is a dcore SM SOB,
# so the engine's retire write (card-proven in `so_signal`) is the host's
# completion observable through READBLOCK.
#   control arm  flag pre-set to 1: a normal launch (the launch-cost floor)
#   wake arm     flag 0; the host sleeps 2 ms, stores 1, and the SOB time is
#                the wake. `out` must read 1 (the exit store carries the host's
#                value) -- that is the coherence gate.
#
# ARMS (each = ONE run_device.sh container invocation, 0 model loads):
#   both     canary `host_map`, then poll_gate with GAUDI_POLL_ARM=both
#   control  poll_gate with GAUDI_POLL_ARM=control
#   wake     poll_gate with GAUDI_POLL_ARM=wake (unattributed; use both)
#
# STAGING -- how the poll ELF reaches the container (GAUDI_TPC_TEXT path):
#   the h213 object is a PATH ELF, not a registered kernel. It lives on the dev
#   box at <dev>/tmp_h213/s12_poll_exit.o and on the card host at
#   /tmp/h213/s12_poll_exit.o -- which is NOT visible inside the container.
#   This driver copies it into the synced build tree as
#       $TREE/kernels/s12_poll_exit_gaudi2.o
#   run_device.sh rsyncs $TREE to ~/gaudi-device/build_gaudi on the card host,
#   the device service mounts it at /mnt/build_gaudi (read-only), and the rung
#   is run with
#       GAUDI_TPC_TEXT=kernels/s12_poll_exit_gaudi2.o
#   (cwd is /mnt/build_gaudi). If the card host still has /tmp/h213, its md5
#   must match the staged copy: a different object would invalidate h213's
#   compile gate (0 B VLM / 0 B SLM / 0 VRF / 0 st_l_v).
#
# DEVICE-NODE FLAP: /dev/accel* was observed absent ~60 s inside a reset
# window. The driver prechecks it over ssh, waits 60 s, re-checks once, then
# stops (one reset per arm; no retry storm).
#
# LOGS: the wrapper writes /mnt/run_logs/gaudi/h216_{canary,poll_<arm>}.<rev>.log
# inside the container; run_device.sh also tees the whole arm and fetches
# /mnt/run_logs/gaudi/ into <builder>/run_logs/gaudi/device/.
#
# ATTESTATION: the canary is `host_map`, the cheapest rung that creates the
# production hlthunk launcher and therefore prints
#   [gaudi-device] hlthunk launcher: card "<id>", ... TPC mask 0x...
# A `MOCK launcher` line (or no line) stops the run: a poll result from the
# mock would prove nothing.
#
# Usage:
#   bash docker-gaudi/h216_probe.sh [--host H] [--build-dir TREE] [--elf PATH]
#        [--no-run] [--no-parse] [both|control|wake]
#   Tree: build_gaudi_final/ (the h209 round tree, dev 5a92ea384).
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
TREE="${TREE:-$ROOT/build_gaudi_final}"
LOGDIR="$ROOT/run_logs/gaudi/device"
HOST="${GAUDI_HOST:-chraac@192.168.1.115}"
# the h213 scratch object, sibling dev repo on the dev box
POLL_ELF="${GAUDI_POLL_ELF:-$ROOT/../llama.cpp/tmp_h213/s12_poll_exit.o}"
STAGED_NAME="s12_poll_exit_gaudi2.o"

do_run=1
do_parse=1
ARM="both"

while [ $# -gt 0 ]; do
    case "$1" in
        --host)      HOST="$2"; shift 2 ;;
        --build-dir) TREE="$2"; shift 2 ;;
        --elf)       POLL_ELF="$2"; shift 2 ;;
        --no-run)    do_run=0; shift ;;
        --no-parse)  do_parse=0; shift ;;
        -h|--help)   sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 0 ;;
        -*)          echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
        *)           ARM="$1"; shift ;;
    esac
done

case "$ARM" in
    both|control|wake) ;;
    *) echo "usage: $0 [both|control|wake] (try --help)" >&2; exit 2 ;;
esac

echo "h216 S12 poll probe: run=$do_run parse=$do_parse arm=$ARM"
echo "  tree : $TREE"
echo "  host : $HOST"
echo "  elf  : $POLL_ELF -> $TREE/kernels/$STAGED_NAME"
echo "  logs : $LOGDIR"

# ---------------------------------------------------------------------------
# device node precheck (the reset-window flap)
# ---------------------------------------------------------------------------
node_ok() { ssh "$HOST" 'ls /dev/accel* >/dev/null 2>&1'; }

precheck_node() {
    if node_ok; then
        ssh "$HOST" 'ls -l /dev/accel*' | sed 's/^/  dev: /'
        return 0
    fi
    echo "  /dev/accel* ABSENT on $HOST -- the reset-window flap; waiting 60 s and re-checking once"
    sleep 60
    if node_ok; then
        echo "  /dev/accel* is back"
        ssh "$HOST" 'ls -l /dev/accel*' | sed 's/^/  dev: /'
        return 0
    fi
    echo "FAIL: /dev/accel* still absent on $HOST after 60 s -- stopping (one reset per arm)" >&2
    ssh "$HOST" 'ls -l /dev/accel* 2>&1 || true; (dmesg 2>/dev/null | tail -n 5 || true)' >&2 || true
    return 1
}

# ---------------------------------------------------------------------------
# stage the path ELF into the synced build tree
# ---------------------------------------------------------------------------
stage_elf() {
    [ -s "$POLL_ELF" ] || {
        echo "FAIL: poll ELF $POLL_ELF missing (the h213 scratch object; --elf overrides)" >&2
        return 1
    }
    [ -d "$TREE/kernels" ] || {
        echo "FAIL: $TREE/kernels missing -- build the tree first" >&2
        return 1
    }
    mkdir -p "$TREE/kernels" || return 1
    cp -f "$POLL_ELF" "$TREE/kernels/$STAGED_NAME" || return 1
    local mine theirs
    mine=$(md5sum "$TREE/kernels/$STAGED_NAME" | sed 's/ .*//')
    echo "staged: $TREE/kernels/$STAGED_NAME ($(wc -c < "$TREE/kernels/$STAGED_NAME") B, md5 $mine)"
    theirs=$(ssh "$HOST" 'md5sum /tmp/h213/s12_poll_exit.o 2>/dev/null | sed "s/ .*//"' || true)
    if [ -n "$theirs" ]; then
        if [ "$theirs" != "$mine" ]; then
            echo "FAIL: the card host's /tmp/h213 object (md5 $theirs) differs from the staged one" >&2
            return 1
        fi
        echo "  matches the card host's /tmp/h213 copy"
    else
        echo "  note: no /tmp/h213 copy on the card host to cross-check (not required)"
    fi
    return 0
}

# ---------------------------------------------------------------------------
# the in-container wrapper (generated into the synced tree)
# ---------------------------------------------------------------------------
make_wrapper() {
    local w="$TREE/h216_arm.sh"
    if [ ! -d "$TREE" ]; then
        echo "FAIL: build tree $TREE does not exist"
        return 1
    fi
    cat > "$w" <<'EOS'
#!/bin/bash
# h216 in-container arm worker (generated by h216_probe.sh; do not edit).
set -u
arm="${1:-both}"
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
REV=${REV:-unknown}
OUT=/mnt/run_logs/gaudi
ELF="${GAUDI_TPC_TEXT:-kernels/s12_poll_exit_gaudi2.o}"
mkdir -p "$OUT" || exit 1
echo "h216 rev=$REV host=$(hostname) pwd=$PWD date=$(date -Is) arm=$arm elf=$ELF"
[ -s "$ELF" ] || { echo "FAIL: poll ELF $ELF is not in the container"; exit 1; }

attest() { # log -> print the launcher line; fail on mock or absence
    if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
        echo "  !! NO DEVICE ATTESTATION (no hlthunk launcher line in $1)" >&2
        return 1
    fi
    if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
        echo "  !! RAN ON THE CPU MOCK -- not a Gaudi2 run" >&2
        return 1
    fi
    grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$1" | sed 's/^/  attested: /'
    return 0
}

# canary: host_map creates the production hlthunk launcher (the attestation
# line) and proves host-mapped operands work end to end -- the same mechanism
# the poll's `flag` operand needs. Small stream so it costs no real time.
canary() {
    local log="$OUT/h216_canary.${REV}.log" st
    echo "=== canary host_map begin $(date -Is) ==="
    # GGML_GAUDI_BATCH=0: the batch path is not exercised for host-mapped
    # operands (host_map x batch fails 4096/4096; the per-op path passed at
    # 95ff73a23). The poll arm keeps the defaults -- it uses the raw QMAN CB.
    GAUDI_HOSTMAP_RUNS=20 GAUDI_HOSTMAP_MB=1 GGML_GAUDI_BATCH=0 timeout 120 ./gaudi-bringup host_map > "$log" 2>&1
    st=$?
    grep -E '\[HOSTMAP (INFO|PASS|FAIL)\]' "$log" | tail -n 6 || true
    echo "=== canary exit $st ==="
    attest "$log" || return 1
    [ "$st" -eq 0 ] || { echo "canary host_map exit $st"; return "$st"; }
    return 0
}

poll_one() {
    local a="$1"
    local log="$OUT/h216_poll_${a}.${REV}.log" st
    echo "=== poll_gate arm $a begin $(date -Is) ==="
    # the rung has its own wall-clock budgets; `timeout` is the backstop for a
    # wedged queue so the container cannot hang the card host
    env GAUDI_TPC_TEXT="$ELF" GAUDI_POLL_ARM="$a" timeout 300 ./gaudi-bringup poll_gate \
        > "$log" 2>&1
    st=$?
    grep -E '\[POLL ' "$log" | head -n 40 || true
    echo "=== poll_gate arm $a exit $st (log $log) ==="
    return $st
}

case "$arm" in
both)
    canary || { echo "STOP: the canary did not pass (attestation or the host_map launch); a poll result off an unproven launch path would be a rumour"; exit 1; }
    poll_one both
    ;;
control) poll_one control ;;
wake)    poll_one wake ;;
*)       echo "usage: $0 both|control|wake" >&2; exit 2 ;;
esac
exit $?
EOS
    if [ ! -s "$w" ]; then
        echo "FAIL: wrapper $w was not written"
        return 1
    fi
    chmod +x "$w" 2>/dev/null || true
    if grep -q $'\r' "$w"; then
        echo "FAIL: wrapper has CRLF line endings ($w)"
        return 1
    fi
    bash -n "$w" || { echo "FAIL: wrapper is not bash -n clean"; return 1; }
    echo "wrapper: $w"
    return 0
}

# ---------------------------------------------------------------------------
# one arm = one run_device.sh container invocation
# ---------------------------------------------------------------------------
run_arm() {
    local arm="$1"
    echo "=== RUN h216 arm $arm ==="
    bash "$ROOT/docker-gaudi/run_device.sh" \
        --host "$HOST" \
        --build-dir "$TREE" \
        -- ./h216_arm.sh "$arm" \
        || { echo "FAIL: run_device.sh exited $? for arm $arm"; return 1; }
    echo "--- arm $arm done; logs fetched into $LOGDIR ---"
    return 0
}

# ---------------------------------------------------------------------------
# parse the fetched logs
# ---------------------------------------------------------------------------
latest() { ls -1t "$LOGDIR/h216_$1."*.log 2>/dev/null | head -n 1; }

parse_arm() {
    local arm="$1" canary_log poll_log rc=0 line
    canary_log="$(latest canary)"
    poll_log="$(latest "poll_${arm}")"
    echo "--- attestation"
    if [ -n "$canary_log" ] && [ -s "$canary_log" ]; then
        if grep -q '\[gaudi-device\] MOCK launcher' "$canary_log"; then
            echo "  !! MOCK launcher in $canary_log -- not a Gaudi2 run"
            rc=1
        elif line="$(grep -m1 '\[gaudi-device\] hlthunk launcher: card' "$canary_log")"; then
            echo "  $line"
        else
            echo "  !! no '[gaudi-device] hlthunk launcher: card' line in $canary_log"
            rc=1
        fi
    else
        echo "  !! no fetched canary log for this arm (run with --no-parse first?)"
        [ "$arm" = both ] && rc=1
    fi

    echo "--- poll result"
    if [ -n "$poll_log" ] && [ -s "$poll_log" ]; then
        grep -E '\[POLL (RESULT|SUMMARY|VERDICT|INFO|WARN|FAIL|SKIP)\]' "$poll_log" | tail -n 30
        if grep -q '\[POLL VERDICT\] FALSIFIER' "$poll_log"; then
            echo "  (a falsifier fired -- see the line above)"
        fi
        grep -q '\[POLL VERDICT\]' "$poll_log" || { echo "  !! no POLL VERDICT line"; rc=1; }
    else
        echo "  !! no fetched poll log for arm $arm"
        rc=1
    fi
    return $rc
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
if [ "$do_run" -eq 1 ]; then
    precheck_node || exit 1
    stage_elf     || exit 1
    make_wrapper  || exit 1
    run_arm "$ARM" || { echo "run failed"; exit 1; }
fi

if [ "$do_parse" -eq 1 ]; then
    parse_arm "$ARM"
    exit $?
fi
exit 0
