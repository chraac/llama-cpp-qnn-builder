#!/bin/bash
# h1466 flagless A/B launcher (dev box; one card owner).
# Arms: off = GGML_GAUDI_ARC_DEBUG not exported at all (new default);
#       on  = exported as "1".  Set inside docker-gaudi/h1466_ab_arm.sh
#       (copied into build_gaudi_h1466 for shipping).
#
# Stages (one card-lock hold per invocation; lock released on exit):
#   smoke : 27B Q4 one run off, then one run on
#   rates : 27B Q4 4 interleaved rounds (off then on) + extra on (A/A)
#   corr  : 27B Q4 text pair (off, on); 1B Q4_0 pair; mixed F8/Q8 pair
set -u
cd "$(dirname "$0")/.." || exit 1
STAGE="${1:-}"
case "$STAGE" in smoke|rates|corr) ;;
    *) echo "usage: $0 smoke|rates|corr" >&2; exit 2 ;;
esac
HOST="${H1466_HOST:-chraac@192.168.1.115}"
TREE="$(cd build_gaudi_h1466 2>/dev/null && pwd)"
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "gate: build tree missing: build_gaudi_h1466" >&2; exit 1; }
TREE="${TREE%/}"
OUT=run_logs/gaudi/device/h1466_ab
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/launch_${STAGE}.log"
cp docker-gaudi/h1466_ab_arm.sh "$TREE/h1466_ab_arm.sh" || { echo "gate: cannot stage arm script" >&2; exit 1; }
for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/llama-perplexity" "$TREE/test-backend-ops" \
         "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/h1466_ab_arm.sh" "$TREE/build_rev.txt"; do
    [ -f "$f" ] || { echo "gate: missing staged file: $f" >&2; exit 1; }
done
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "gate: build_rev.txt empty" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed'

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x test-backend-ops; pgrep -x gaudi-bringup); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi; exit 1' 2>/dev/null; }
drop_page_cache() {
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
import os
root = os.path.expanduser(\"~/gaudi-device\")
for base, dirs, files in os.walk(root):
    for f in files:
        p = os.path.join(base, f)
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
            HELD) [ "$waited" -ge 1200 ] && { say "STOP: card lock held 20 min; not running"; return 1; }; sleep 10; waited=$((waited+10)) ;;
            *) sleep 10; waited=$((waited+10)); [ "$waited" -le 1200 ] || { say "STOP: ssh/lock probe failed"; return 1; } ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT

raw_name() { local joined="$*"; printf '%s' "bash ./h1466_ab_arm.sh $joined" | tr ' /' '__'; }

run_arm() { # <local-name> <arm-script-args...>
    local name=$1; shift
    local raw; raw="$(raw_name "$@")"
    local rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    local r0 r1 rc=0 t0 elapsed fault=0
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $name resets_before=${r0:-?} cmd=$*"
    bash docker-gaudi/run_device_h1466_ab.sh --host "$HOST" --sync-check \
        --build-dir ../build_gaudi_h1466 -- bash ./h1466_ab_arm.sh "$@" \
        > "$OUT/arms/${name}.log" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    r1=$(reset_count)
    if [ -f "$rawlog" ] && grep -aqE "$FAULT_RE" "$rawlog"; then fault=1; fi
    if grep -aqE "$FAULT_RE" "$OUT/arms/${name}.log" 2>/dev/null; then fault=1; fi
    say "ARM_END $name rc=$rc elapsed_s=$elapsed resets=${r0:-?}->${r1:-?} fault=$fault raw=$rawlog"
    if [ "${r0:-x}" != "${r1:-y}" ]; then say "STOP: reset count changed at $name"; lock_release; exit 4; fi
    if [ "$fault" != 0 ]; then say "STOP: hard fault at $name"; lock_release; exit 6; fi
    if [ "$rc" != 0 ]; then say "STOP: arm $name failed rc=$rc"; lock_release; exit 1; fi
    [ -f "$rawlog" ] || { say "STOP: raw log missing at $name ($rawlog)"; lock_release; exit 7; }
}

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; exit 3; fi
say "START stage=$STAGE tree=$TREE rev=$REV resets_before=$(reset_count)"

case "$STAGE" in
    smoke)
        run_arm smoke_off smoke off
        run_arm smoke_on  smoke on
        ;;
    rates)
        for R in 1 2 3 4; do
            echo "[$(date -u +%FT%TZ)] === rate round $R: off then on ===" | tee -a "$LOG"
            run_arm "rate_off_r${R}" rate off "$R"
            run_arm "rate_on_r${R}"  rate on  "$R"
        done
        echo "[$(date -u +%FT%TZ)] === extra on run (A/A pair) ===" | tee -a "$LOG"
        run_arm rate_on_aa rate on 5
        ;;
    corr)
        run_arm text_off text off
        run_arm text_on  text on
        run_arm guard1bq4_off guard1bq4 off
        run_arm guard1bq4_on  guard1bq4 on
        run_arm guardmixed_off guardmixed off
        run_arm guardmixed_on  guardmixed on
        ;;
esac
say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
exit 0
