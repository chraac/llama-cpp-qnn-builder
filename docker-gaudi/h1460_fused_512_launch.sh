#!/bin/bash
# h1460 launcher (dev box; ONE card owner) -- fused Q4_0 blk128 decode N sweep.
# Runs one run_device.sh invocation that runs the in-container sweep driver
# (docker-gaudi/h1460_fused_512_probe.sh, copied into the build tree): shipped
# 512-row body bias against the shipped 256-row body bias256c0x2 at K 5120,
# 6144 and 17408 over the N list.
#
#   bash docker-gaudi/h1460_fused_512_launch.sh [build-tree]
#   (default build-tree: build_gaudi_h1460)
#
# Card etiquette: takes /tmp/gaudi_card.lock ON THE CARD HOST with mkdir, checks
# the card host is idle, reads the kernel reset count before and after, stops on
# a reset-count change or a gate FAIL. Never removes a lock it did not create.
# Uses run_device.sh --build-dir on this lane's tree only.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1460_HOST:-chraac@192.168.1.115}"
TREE_ARG="${1:-build_gaudi_h1460}"
OUT=run_logs/gaudi/device/h1460
LOG="$OUT/launch.log"
mkdir -p "$OUT" || exit 1

case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "h1460: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 "$TREE/h1460_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1460_unknown"

[ -f docker-gaudi/h1460_fused_512_probe.sh ] || { echo "h1460: missing docker-gaudi/h1460_fused_512_probe.sh" >&2; exit 1; }
cp docker-gaudi/h1460_fused_512_probe.sh "$TREE/h1460_fused_512_probe.sh" || { echo "h1460: copy into tree failed" >&2; exit 1; }
chmod +x "$TREE/h1460_fused_512_probe.sh" 2>/dev/null || true

for f in "$TREE/gaudi-bringup" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/kernels/gemv_q4_0_blk128bias_xr_gaudi2.o" \
         "$TREE/kernels/gemv_q4_0_blk128bias_xr_r256_c0x2_gaudi2.o"; do
    [ -f "$f" ] || { echo "h1460: missing staging file: $f" >&2; exit 1; }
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

r0=$(reset_count)
say "START tree=$TREE rev=$REV resets_before=${r0:-?}"
START=$(date +%s)
clog="$OUT/launch_console.${REV}.log"
rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
    bash ./h1460_fused_512_probe.sh sweep >"$clog" 2>&1 || rc=$?
ELAPSED=$(( $(date +%s) - START ))
r1=$(reset_count)
say "END rc=$rc elapsed_s=$ELAPSED resets_after=${r1:-?}"
grep -aE '^ROW |^CMP |^  ATTEST|^  gate:' "$clog" 2>/dev/null | tee -a "$LOG"
if [ "${r0:-x}" != "${r1:-y}" ]; then
    say "STOP: card reset count changed ${r0:-?} -> ${r1:-?}"
    lock_release
    exit 4
fi
if [ "$rc" = 0 ] && grep -aq '  gate: PASS' "$clog" 2>/dev/null; then
    say "PASS  log=$(grep -a '^log file:' "$clog" 2>/dev/null | tail -1)"
    lock_release
    exit 0
fi
say "FAIL  rc=$rc (see $clog and run_logs/gaudi/device/h1460/)"
lock_release
exit 1
