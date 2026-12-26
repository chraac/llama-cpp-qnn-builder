#!/bin/bash
# h1458 slot stage 2 launcher (dev box; one card owner) -- 35B Q4 A/B on the
# profiling tree build_gaudi_h1458_slot_prof, via stage2_arm.sh.
#   1) 27B sanity27
#   2) 6 interleaved rounds timing base/slot (alternating order each round)
#   3) launch-proof trace base / trace slot (PASS_CACHE=0 Q8_TRACE=1)
#   4) text base / text slot (64 greedy tokens)
# Card lock around the whole sequence; reset count before/after every arm;
# stops on command failure, hard fault, or reset-count change.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1458_HOST:-chraac@192.168.1.115}"
TREE_ARG="${1:-build_gaudi_h1458_slot_prof}"
OUT=run_logs/gaudi/device/h1458_slot_stage2
LOG="$OUT/launch.log"
mkdir -p "$OUT" || exit 1
case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "stage2: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/test-backend-ops" "$TREE/libggml-gaudi.so" \
         "$TREE/libscal.so" "$TREE/libhl_logger.so" "$TREE/kernels/tpc_func_lut.bin" \
         "$TREE/kernels/tpc_func_lut32.bin" "$TREE/kernels/moe_q4_0_slot_gemv_kc_gaudi2.o" \
         "$TREE/stage2_arm.sh"; do
    [ -f "$f" ] || { echo "stage2: missing staged file: $f" >&2; exit 1; }
done
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1458_slot_unknown"
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device'

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x gaudi-bringup); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi; exit 1' 2>/dev/null; }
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
            HELD) [ "$waited" -ge 3600 ] && { say "STOP: card lock held 60 min; not running"; return 1; }; sleep 10; waited=$((waited+10)) ;;
            *) sleep 10; waited=$((waited+10)); [ "$waited" -le 3600 ] || { say "STOP: ssh/lock probe failed"; return 1; } ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; exit 3; fi
say "START tree=$TREE rev=$REV resets_before=$(reset_count)"

run_arm() { # <local-log-name> <raw-key> <stage2 args...>
    local name=$1 raw=$2; shift 2
    local rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    local r0 r1 rc=0 t0
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $name resets_before=${r0:-?}"
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check \
        --build-dir ../build_gaudi_h1458_slot_prof -- bash ./stage2_arm.sh "$@" \
        > "$OUT/${name}.log" 2>&1 || rc=$?
    local elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)
    local fault=0
    if [ -f "$rawlog" ] && grep -aqE "$FAULT_RE" "$rawlog"; then fault=1; fi
    if grep -aqE "$FAULT_RE" "$OUT/${name}.log" 2>/dev/null; then fault=1; fi
    say "ARM_END $name rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault log=$OUT/${name}.log raw=$rawlog"
    if [ "${r0:-x}" != "${r1:-y}" ]; then say "STOP: reset count changed at $name"; lock_release; exit 4; fi
    if [ "$fault" != 0 ]; then say "STOP: hard fault at $name"; lock_release; exit 6; fi
    if [ "$rc" != 0 ]; then say "STOP: arm $name failed rc=$rc"; lock_release; exit 1; fi
}

run_arm sanity27 "bash_._stage2_arm.sh_sanity27" sanity27
for R in 1 2 3 4 5 6; do
    if [ $((R % 2)) = 1 ]; then ARMS=(base slot); else ARMS=(slot base); fi
    for A in "${ARMS[@]}"; do
        run_arm "timing_${A}_r${R}" "bash_._stage2_arm.sh_timing_${A}_${R}" timing "$A" "$R"
    done
done
run_arm trace_base "bash_._stage2_arm.sh_trace_base" trace base
run_arm trace_slot "bash_._stage2_arm.sh_trace_slot" trace slot
run_arm text_base "bash_._stage2_arm.sh_text_base" text base
run_arm text_slot "bash_._stage2_arm.sh_text_slot" text slot
say "ALL ARMS DONE resets_after=$(reset_count)"
lock_release
exit 0
