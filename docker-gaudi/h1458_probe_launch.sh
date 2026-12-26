#!/bin/bash
# h1458 item 0 launcher (dev box; ONE card owner). Runs the h1458 probe arms
# one arm per run_device invocation on build_gaudi_h1458_prof (profiling tree).
#
#   bash docker-gaudi/h1458_probe_launch.sh [build-tree] [arm ...]
#   default build-tree: build_gaudi_h1458_prof
#   default arms: smoke sanity27 p_q4 o_q4 o_q4_r2 o_q4_0 l_q4 p_f8 o_f8 o_f8_0
#
# Card etiquette: takes /tmp/gaudi_card.lock ON THE CARD HOST with mkdir, checks
# the card host is idle, drops the host page cache (posix_fadvise DONTNEED over
# ~/gaudi-device) before every arm, reads the kernel reset count before and
# after every arm, stops on the first gate FAIL or reset-count change. Never
# removes a lock it did not create; never removes a running container.
# Uses run_device.sh --sync-check --build-dir on this tree only.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1458_HOST:-chraac@192.168.1.115}"
TREE_ARG="${1:-build_gaudi_h1458_prof}"
shift 2>/dev/null || true
ARMS=("$@")
[ "${#ARMS[@]}" -gt 0 ] || ARMS=(smoke sanity27 p_q4 o_q4 o_q4_r2 o_q4_0 l_q4 p_f8 o_f8 o_f8_0)

OUT=run_logs/gaudi/device/h1458
LOG="$OUT/launch.log"
mkdir -p "$OUT" || exit 1

case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "h1458: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1458_unknown"

[ -f docker-gaudi/h1458_probe.sh ] || { echo "h1458: missing docker-gaudi/h1458_probe.sh" >&2; exit 1; }
cp docker-gaudi/h1458_probe.sh "$TREE/h1458_probe.sh" || { echo "h1458: copy into tree failed" >&2; exit 1; }
chmod +x "$TREE/h1458_probe.sh" "$TREE/llama-bench" "$TREE/test-backend-ops" "$TREE/gguf_types.py" 2>/dev/null || true
for f in "$TREE/llama-bench" "$TREE/test-backend-ops" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" \
         "$TREE/libhl_logger.so" "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/gguf_types.py"; do
    [ -f "$f" ] || { echo "h1458: missing staging file: $f" >&2; exit 1; }
done

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }

reset_count() {
    sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1
}

card_busy() { # 0 = idle; prints what is running otherwise
    sshq '
        c=$(docker ps -q | wc -l)
        p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x test-backend-ops; pgrep -x gaudi-bringup)
        if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi
        exit 1' 2>/dev/null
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
say "START tree=$TREE rev=$REV arms=${ARMS[*]} resets_before=$(reset_count)"

for arm in "${ARMS[@]}"; do
    clog="$OUT/launch_${arm}.${REV}.log"
    drop_page_cache
    r0=$(reset_count)
    START=$(date +%s)
    rc=0
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
        bash ./h1458_probe.sh "$arm" >"$clog" 2>&1 || rc=$?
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
