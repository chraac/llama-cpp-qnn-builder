#!/bin/bash
# h1458 slot flip profiled pair (diagnosis only): one new arm + one old arm on
# the profiling build of the flipped lane, 35B Q4, same recipe as the gate.
# Card lock around the pair; reset count before/after each arm; one process.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1458_HOST:-chraac@192.168.1.115}"
TREE="$(cd build_gaudi_h1458_slot_prof 2>/dev/null && pwd)"
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "flip-prof: tree missing" >&2; exit 1; }
TREE="${TREE%/}"
OUT=run_logs/gaudi/device/h1458_slot_flip
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/profile_launch.log"
for f in "$TREE/llama-bench" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/kernels/moe_q4_0_slot_gemv_kc_gaudi2.o" "$TREE/h1458_flip_prof_arm.sh" "$TREE/build_rev.txt"; do
    [ -f "$f" ] || { echo "flip-prof: missing staged file: $f" >&2; exit 1; }
done
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "flip-prof: build_rev.txt empty" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' "$TREE/libggml-gaudi.so" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${perf_n:-0}" -ge 1 ] || { echo "flip-prof: not a profiling tree (PERF_LOGGER=$perf_n)" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device'

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x gaudi-bringup); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi' 2>/dev/null; }
drop_page_cache() {
    ssh -o ConnectTimeout=120 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for base in (os.path.expanduser(\"~/gaudi-device/build_gaudi/models\"), os.path.expanduser(\"~/gaudi-device/models\")):
    for root, dirs, files in os.walk(base):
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
say "START profile pair tree=$TREE rev=$REV resets_before=$(reset_count)"

for A in new old; do
    raw=$(printf '%s' "bash ./h1458_flip_prof_arm.sh prof $A 1" | tr ' /' '__')
    rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    drop_page_cache
    r0=$(reset_count); t0=$(date +%s); rc=0
    say "ARM_START prof_$A resets_before=${r0:-?}"
    bash docker-gaudi/run_device_flip.sh --host "$HOST" --sync-check \
        --build-dir ../build_gaudi_h1458_slot_prof -- bash ./h1458_flip_prof_arm.sh prof "$A" 1 \
        > "$OUT/arms/prof_${A}.log" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 )); r1=$(reset_count); fault=0
    if [ -f "$rawlog" ] && grep -aqE "$FAULT_RE" "$rawlog"; then fault=1; fi
    if grep -aqE "$FAULT_RE" "$OUT/arms/prof_${A}.log" 2>/dev/null; then fault=1; fi
    say "ARM_END prof_$A rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault raw=$rawlog"
    if [ "${r0:-x}" != "${r1:-y}" ]; then say "STOP: reset count changed at prof_$A"; lock_release; exit 4; fi
    if [ "$fault" != 0 ]; then say "STOP: hard fault at prof_$A"; lock_release; exit 6; fi
    if [ "$rc" != 0 ]; then say "STOP: prof_$A failed rc=$rc"; lock_release; exit 1; fi
done
say "PROFILE_PAIR_DONE resets_after=$(reset_count)"
lock_release
exit 0
