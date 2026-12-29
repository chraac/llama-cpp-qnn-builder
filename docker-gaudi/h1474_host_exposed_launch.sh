#!/bin/bash
# h1474 Phase-B launcher (dev box; ONE card owner). Runs the h1474 arms one arm
# per run_device invocation on build_gaudi_h1474_prof (profiling tree).
#
#   bash docker-gaudi/h1474_host_exposed_launch.sh [build-tree] [h1474|h1475] [arm ...]
#   default build-tree: build_gaudi_h1474_prof
#   default output tag: h1474 (also via H1474_TAG); h1475 writes under
#     run_logs/gaudi/device/h1475/ and passes the tag to the driver
#   default arms: p_r1 p_r2 (product arms: p_r1 p_r2 p_r3)
#   p_nop runs in its own launcher invocation:  ... [build-tree] [tag] p_nop
#   (the launcher refuses to mix p_nop with product arms, and every arm is its
#    own run_device.sh container invocation / one 27B load)
#
# Card etiquette: takes /tmp/gaudi_card.lock ON THE CARD HOST with mkdir, checks
# the card host is idle, drops the host page cache (posix_fadvise DONTNEED over
# ~/gaudi-device) before every arm, reads the kernel reset count before and
# after every arm, stops on the first gate FAIL or reset-count change. Never
# removes a lock it did not create; never removes a running container.
# Uses run_device.sh --sync-check --build-dir on this tree only.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1474_HOST:-chraac@192.168.1.115}"
TAG="${H1474_TAG:-h1474}"
TREE_ARG="${1:-build_gaudi_h1474_prof}"
shift 2>/dev/null || true
if [ "${1:-}" = "h1474" ] || [ "${1:-}" = "h1475" ]; then
    TAG="$1"
    shift
fi
ARMS=("$@")
[ "${#ARMS[@]}" -gt 0 ] || ARMS=(p_r1 p_r2)
case "$TAG" in
    h1474|h1475) ;;
    *) echo "h1474: bad output tag '$TAG' (usage: [build-tree] [h1474|h1475] [arm ...])" >&2; exit 2 ;;
esac

has_prof=0
has_nop=0
for a in "${ARMS[@]}"; do
    case "$a" in
        p_r1|p_r2|p_r3) has_prof=1 ;;
        p_nop)     has_nop=1 ;;
        *) echo "h1474: bad arm '$a' (usage: p_r1 p_r2 p_r3 | p_nop)" >&2; exit 2 ;;
    esac
done
if [ "$has_prof" = 1 ] && [ "$has_nop" = 1 ]; then
    echo "h1474: p_nop runs in its own invocation (do not mix it with p_r1/p_r2/p_r3)" >&2
    exit 2
fi

OUT="run_logs/gaudi/device/${TAG}"
LOG="$OUT/launch.log"
mkdir -p "$OUT" || exit 1

case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "h1474: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
if [ -z "$REV" ]; then
    echo "h1474: build_rev.txt missing or blank in $TREE (linked-worktree trap? write the rev first)" >&2
    exit 1
fi

[ -f docker-gaudi/h1474_host_exposed.sh ] || { echo "h1474: missing docker-gaudi/h1474_host_exposed.sh" >&2; exit 1; }
cp docker-gaudi/h1474_host_exposed.sh "$TREE/h1474_host_exposed.sh" || { echo "h1474: copy into tree failed" >&2; exit 1; }
chmod +x "$TREE/h1474_host_exposed.sh" "$TREE/llama-bench" "$TREE/test-backend-ops" 2>/dev/null || true
for f in "$TREE/llama-bench" "$TREE/test-backend-ops" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" \
         "$TREE/libhl_logger.so" "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/gguf_types.py"; do
    [ -f "$f" ] || { echo "h1474: missing staging file: $f" >&2; exit 1; }
done
perf_n=$(grep -ao 'PERF_LOGGER' "$TREE/libggml-gaudi.so" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${perf_n:-0}" -gt 0 ] || { echo "h1474: $TREE is not a profiling tree (no PERF_LOGGER strings)" >&2; exit 1; }

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }

reset_count() {
    sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1
}

card_busy() { # returns 1 only when verified idle; prints a reason and returns 0 on busy/unknown (fail closed)
    local out rc
    out=$(sshq '
        if ! command -v docker >/dev/null 2>&1; then echo "docker missing"; exit 0; fi
        if ! c=$(docker ps -q 2>&1); then echo "docker ps failed: $c"; exit 0; fi
        n=$(printf "%s\n" "$c" | grep -c . || true)
        if [ "${n:-0}" != 0 ]; then echo "containers=$n"; exit 0; fi
        if ! command -v pgrep >/dev/null 2>&1; then echo "pgrep missing"; exit 0; fi
        p=""
        for name in llama-bench llama-cli llama-perplexity test-backend-op gaudi-bringup; do
            if out=$(pgrep -x "$name" 2>/dev/null); then
                p="$p $(printf "%s" "$out" | tr "\n" " ")"
            else
                r=$?
                if [ "$r" -gt 1 ]; then echo "pgrep $name failed rc=$r"; exit 0; fi
            fi
        done
        if [ -n "$p" ]; then echo "procs=$p"; exit 0; fi
        exit 1' 2>&1); rc=$?
    if [ "$rc" = 1 ] && [ -z "$out" ]; then
        return 1
    fi
    if [ -n "$out" ]; then
        printf 'busy: %s (probe rc=%s)\n' "$out" "$rc"
    else
        printf 'busy: card-host probe failed rc=%s\n' "$rc"
    fi
    return 0
}

drop_page_cache() {
    ssh -o ConnectTimeout=120 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for root, dirs, files in os.walk(os.path.expanduser(\"~/gaudi-device\")):
    for f in files:
        p = os.path.join(root, f)
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
"' 2>/dev/null
}

OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD)
                if [ "$waited" -ge 3600 ]; then
                    say "STOP: card lock held after 60 min of polling; not running"
                    return 1
                fi
                sleep 10; waited=$((waited + 10))
                ;;
            *) sleep 10; waited=$((waited + 10)); [ "$waited" -le 3600 ] || { say "STOP: ssh/lock probe failed"; return 1; } ;;
        esac
    done
}
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1
        OUR_LOCK=0
    fi
}
trap 'lock_release' EXIT

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then
    say "STOP: card not idle ($why) -- another process is using the card; not touching it"
    exit 3
fi
say "START tag=$TAG tree=$TREE rev=$REV arms=${ARMS[*]} resets_before=$(reset_count) perf_logger_strings=$perf_n"
mem_free=$(sshq 'free -g 2>&1')
mem_swap=$(sshq 'swapon --show 2>&1')
{
    echo "[$(date -u +%FT%TZ)] CARD free -g:"
    printf '%s\n' "${mem_free:-(no output)}"
    echo "[$(date -u +%FT%TZ)] CARD swapon --show:"
    printf '%s\n' "${mem_swap:-(no output)}"
} | tee -a "$LOG"

for arm in "${ARMS[@]}"; do
    clog="$OUT/launch_${arm}.${REV}.log"
    drop_page_cache
    r0=$(reset_count)
    START=$(date +%s)
    rc=0
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        bash ./h1474_host_exposed.sh "$arm" "$TAG" >"$clog" 2>&1 || rc=$?
    ELAPSED=$(( $(date +%s) - START ))
    r1=$(reset_count)
    gate=$(grep -a '  gate:' "$clog" 2>/dev/null | tail -1 | tr -d '\r')
    bench=$(grep -a '  bench:' "$clog" 2>/dev/null | tail -1 | tr -d '\r' | cut -c1-200)
    l10=$(grep -a '  L10:' "$clog" 2>/dev/null | tail -1 | tr -d '\r' | cut -c1-200)
    say "ARM $arm rc=$rc elapsed_s=$ELAPSED resets=${r0:-?}->${r1:-?} ${gate:-gate:?} | ${bench} | ${l10}"
    if [ "${r0:-x}" != "${r1:-y}" ]; then
        say "STOP: card reset count changed ${r0:-?} -> ${r1:-?} at arm $arm"
        lock_release
        exit 4
    fi
    if [ "$rc" != 0 ] || ! printf '%s' "$gate" | grep -aq 'PASS'; then
        say "STOP: arm $arm gate not PASS (see $clog) -- nothing further is launched"
        lock_release
        exit 1
    fi
done
say "ALL ARMS DONE ($(reset_count))"
lock_release
exit 0
