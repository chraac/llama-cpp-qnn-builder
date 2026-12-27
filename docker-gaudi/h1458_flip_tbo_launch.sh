#!/bin/bash
# h1458 flip: registry-bite short arm (test-backend-ops MUL_MAT_ID, knob=1).
# Run after stage B (stage B had already started when the request arrived).
# Card lock, idle check, reset count before/after; one process.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1458_HOST:-chraac@192.168.1.115}"
TREE="$(cd build_gaudi_h1458_slot 2>/dev/null && pwd)"
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "tbo: tree missing" >&2; exit 1; }
TREE="${TREE%/}"
OUT=run_logs/gaudi/device/h1458_slot_flip
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/tbo_launch.log"
for f in "$TREE/test-backend-ops" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/kernels/moe_q4_0_slot_gemv_kc_gaudi2.o" "$TREE/h1458_flip_tbo_arm.sh" "$TREE/build_rev.txt"; do
    [ -f "$f" ] || { echo "tbo: missing staged file: $f" >&2; exit 1; }
done
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "tbo: build_rev.txt empty" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device'
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x test-backend-ops; pgrep -x gaudi-bringup); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi; exit 1' 2>/dev/null; }
OUR_LOCK=0
lock_acquire() {
    local waited=0 ans
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2 ;;
            HELD) [ "$waited" -ge 3600 ] && { say "STOP: card lock held 60 min"; return 1; }; sleep 10; waited=$((waited+10)) ;;
            *) sleep 10; waited=$((waited+10)); [ "$waited" -le 3600 ] || { say "STOP: ssh/lock probe failed"; return 1; } ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; exit 3; fi
R0=$(reset_count)
say "START tbo tree=$TREE rev=$REV resets_before=${R0:-?}"
raw=$(printf '%s' "bash ./h1458_flip_tbo_arm.sh" | tr ' /' '__')
rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
rc=0
bash docker-gaudi/run_device_flip.sh --host "$HOST" --sync-check \
    --build-dir ../build_gaudi_h1458_slot -- bash ./h1458_flip_tbo_arm.sh \
    > "$OUT/arms/tbo_$REV.log" 2>&1 || rc=$?
R1=$(reset_count)
fault=0
if [ -f "$rawlog" ] && grep -aqE "$FAULT_RE" "$rawlog"; then fault=1; fi
if grep -aqE "$FAULT_RE" "$OUT/arms/tbo_$REV.log" 2>/dev/null; then fault=1; fi
say "END tbo rc=$rc resets=${R0:-?}->${R1:-?} fault=$fault raw=$rawlog"
lock_release
[ "$rc" = 0 ] && [ "$fault" = 0 ] || exit 1
exit 0
