#!/bin/bash
# h1458 Q8_0 slot kernel pre-registered gate launcher (dev box; one card owner).
# Same binary, two arms: on = GGML_GAUDI_MOE_SLOT_QUANT_Q8=1, off = knob unset.
# The knob is set inside build_gaudi_h1458_q8/h1458_q8_arm.sh (container-side),
# never on the run_device command line.
#
# Stages (one card-lock hold per invocation; the lock is released on exit):
#   stageA : mechanism runs, off then on   (-p 512 -n 128 -r 1, trace knobs on)
#   stageB1: rate rounds 1..3, each on then off  (-p 512 -n 128 -r 3)
#   stageB2: rate rounds 4..6, each on then off, then the extra off (A/A)
#   text   : greedy llama-cli text pair (info only)
#   ppl    : llama-perplexity pair (needs llama-perplexity in the tree)
# Q8 flagless flip gate (a8c6803a63; new = knob not exported, old = exported "0"):
#   flipA  : rate rounds 1..4, each new then old      (-p 512 -n 128 -r 3)
#   flipB  : rate rounds 5..8, each new then old, then extra old (A/A)
#   fliptext: greedy text pair (new then old)
#   flipppl: perplexity pair (new then old)
#   guards1: F7 guards guardq4 + guard27, each new, old, old, new
#   guards2: F7 guards guardb1 + guardf8, each new, old, old, new
#
# Card lock around every card process; idle check; reset count before/after
# every arm; stops on command failure, hard fault, or reset-count change.
set -u
cd "$(dirname "$0")/.." || exit 1
STAGE="${1:-}"
case "$STAGE" in stageA|stageB1|stageB2|text|ppl|flipA|flipB|fliptext|flipppl|guards1|guards2|guardsb1b) ;; *) echo "usage: $0 stageA|stageB1|stageB2|text|ppl|flipA|flipB|fliptext|flipppl|guards1|guards2|guardsb1b" >&2; exit 2 ;; esac
HOST="${H1458_HOST:-chraac@192.168.1.115}"
TREE="$(cd build_gaudi_h1458_q8 2>/dev/null && pwd)"
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "gate: build tree missing: build_gaudi_h1458_q8" >&2; exit 1; }
TREE="${TREE%/}"
OUT=run_logs/gaudi/device/h1458_q8_gate
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/launch_${STAGE}.log"
for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/kernels/moe_q8_0_slot_gemv_kc_gaudi2.o" "$TREE/h1458_q8_arm.sh" "$TREE/build_rev.txt"; do
    [ -f "$f" ] || { echo "gate: missing staged file: $f" >&2; exit 1; }
done
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "gate: build_rev.txt empty" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|slot arena failed|reading .* failed|upload failed|repack failed'

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x gaudi-bringup); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi; exit 1' 2>/dev/null; }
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

raw_name() { local joined="$*"; printf '%s' "bash ./h1458_q8_arm.sh $joined" | tr ' /' '__'; }

run_arm() { # <local-name> <arm-script-args...>
    local name=$1; shift
    local raw; raw="$(raw_name "$@")"
    local rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    local r0 r1 rc=0 t0 elapsed fault=0
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $name resets_before=${r0:-?} cmd=$*"
    bash docker-gaudi/run_device_h1458_q8.sh --host "$HOST" --sync-check \
        --build-dir ../build_gaudi_h1458_q8 -- bash ./h1458_q8_arm.sh "$@" \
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
    stageA)
        run_arm stageA_off stageA off 1
        run_arm stageA_on  stageA on  1
        ;;
    stageB1)
        for R in 1 2 3; do
            echo "[$(date -u +%FT%TZ)] === bench round $R: on then off ===" | tee -a "$LOG"
            run_arm "bench_on_r${R}"  bench on  "$R"
            run_arm "bench_off_r${R}" bench off "$R"
        done
        ;;
    stageB2)
        for R in 4 5 6; do
            echo "[$(date -u +%FT%TZ)] === bench round $R: on then off ===" | tee -a "$LOG"
            run_arm "bench_on_r${R}"  bench on  "$R"
            run_arm "bench_off_r${R}" bench off "$R"
        done
        echo "[$(date -u +%FT%TZ)] === extra off run (A/A pair) ===" | tee -a "$LOG"
        run_arm bench_off_aa bench off 7
        ;;
    text)
        run_arm text_on  text on
        run_arm text_off text off
        ;;
    ppl)
        run_arm ppl_on  ppl on
        run_arm ppl_off ppl off
        ;;
    flipA)
        for R in 1 2 3 4; do
            echo "[$(date -u +%FT%TZ)] === flip round $R: new then old ===" | tee -a "$LOG"
            run_arm "flip_new_r${R}" flip new "$R"
            run_arm "flip_old_r${R}" flip old "$R"
        done
        ;;
    flipB)
        for R in 5 6 7 8; do
            echo "[$(date -u +%FT%TZ)] === flip round $R: new then old ===" | tee -a "$LOG"
            run_arm "flip_new_r${R}" flip new "$R"
            run_arm "flip_old_r${R}" flip old "$R"
        done
        echo "[$(date -u +%FT%TZ)] === extra old run (A/A pair) ===" | tee -a "$LOG"
        run_arm flip_old_aa flip old 9
        ;;
    fliptext)
        run_arm fliptext_new fliptext new
        run_arm fliptext_old fliptext old
        ;;
    flipppl)
        run_arm flipppl_new flipppl new
        run_arm flipppl_old flipppl old
        ;;
    guards1|guards2)
        if [ "$STAGE" = guards1 ]; then KINDS="guardq4 guard27"; else KINDS="guardb1 guardf8"; fi
        for KIND in $KINDS; do
            echo "[$(date -u +%FT%TZ)] === $KIND round 1: new, old ===" | tee -a "$LOG"
            run_arm "${KIND}_new_r1" "$KIND" new 1
            run_arm "${KIND}_old_r1" "$KIND" old 1
            echo "[$(date -u +%FT%TZ)] === $KIND round 2: old, new ===" | tee -a "$LOG"
            run_arm "${KIND}_old_r2" "$KIND" old 2
            run_arm "${KIND}_new_r2" "$KIND" new 2
        done
        ;;
    guardsb1b)
        echo "[$(date -u +%FT%TZ)] === guardb1 round 3: new, old ===" | tee -a "$LOG"
        run_arm guardb1_new_r3 guardb1 new 3
        run_arm guardb1_old_r3 guardb1 old 3
        echo "[$(date -u +%FT%TZ)] === guardb1 round 4: old, new ===" | tee -a "$LOG"
        run_arm guardb1_old_r4 guardb1 old 4
        run_arm guardb1_new_r4 guardb1 new 4
        ;;
esac
say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
exit 0
