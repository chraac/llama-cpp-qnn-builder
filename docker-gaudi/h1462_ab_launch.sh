#!/bin/bash
# h1462 Item 3 product A/B launcher (dev box; one card owner).
# Arms: on = GGML_GAUDI_Q8_XP=1, off = knob not exported at all, set inside
# docker-gaudi/h1462_ab_arm.sh (copied into build_gaudi_h1462 for shipping).
#
# Stages (one card-lock hold per invocation; lock released on exit):
#   mech     : 4 mechanism runs (27bq8/1bq8 x on/off), Q8_TRACE+LAUNCH_TIMING
#   rate27   : 27B Q8 4 interleaved rounds (on then off) + extra off (A/A)
#   rate1b   : 1B Q8_0 4 interleaved rounds (on then off) + extra off (A/A)
#   text     : greedy text pair per model (27bq8, 1bq8; on/off)
#   ppl      : perplexity pair per model (27bq8, 1bq8; on/off)
#   battery  : test-backend-ops MUL_MAT battery (on, off)
#   guards1  : guard27q4 (on, off, off, on)
#   guards2  : guard1bq4km + guardf8 (each on, off, off, on)
#   guards3  : guardmixed (on, off, off, on)
# Flagless default gate (build_gaudi_h1462_flip; new = knob not exported, old = "0"):
#   flipmech, fliprate27, fliprate1b, fliptext, flipppl, flipbattery,
#   flipguards1, flipguards2, flipguards3  (same shapes as above, flip arms)
set -u
cd "$(dirname "$0")/.." || exit 1
STAGE="${1:-}"
case "$STAGE" in mech|rate27|rate1b|text|ppl|battery|guards1|guards2|guards3|flipmech|fliprate27|fliprate1b|fliptext|flipppl|flipbattery|flipguards1|flipguards2|flipguards3) ;;
    *) echo "usage: $0 mech|rate27|rate1b|text|ppl|battery|guards1|guards2|guards3|flipmech|fliprate27|fliprate1b|fliptext|flipppl|flipbattery|flipguards1|flipguards2|flipguards3" >&2; exit 2 ;;
esac
HOST="${H1462_HOST:-chraac@192.168.1.115}"
case "$STAGE" in
    flip*) TREE_NAME=build_gaudi_h1462_flip; OUT=run_logs/gaudi/device/h1462_flip; BUILD_REL=../build_gaudi_h1462_flip ;;
    *)     TREE_NAME=build_gaudi_h1462;      OUT=run_logs/gaudi/device/h1462_ab;   BUILD_REL=../build_gaudi_h1462 ;;
esac
TREE="$(cd "$TREE_NAME" 2>/dev/null && pwd)"
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "gate: build tree missing: $TREE_NAME" >&2; exit 1; }
TREE="${TREE%/}"
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/launch_${STAGE}.log"
cp docker-gaudi/h1462_ab_arm.sh "$TREE/h1462_ab_arm.sh" || { echo "gate: cannot stage arm script" >&2; exit 1; }
for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/llama-perplexity" "$TREE/test-backend-ops" \
         "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" \
         "$TREE/kernels/gemv_q8_0_lanes_xp_gaudi2.o" "$TREE/kernels/quantize_q8_1_pack_xp_gaudi2.o" \
         "$TREE/kernels/gemv_q8_0_lanes_c_gaudi2.o" "$TREE/kernels/gemv_q8_0_lanes_gu_gaudi2.o" \
         "$TREE/h1462_ab_arm.sh" "$TREE/build_rev.txt" "$TREE/h1363_ppl_corpus.txt"; do
    [ -f "$f" ] || { echo "gate: missing staged file: $f" >&2; exit 1; }
done
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "gate: build_rev.txt empty" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed'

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

raw_name() { local joined="$*"; printf '%s' "bash ./h1462_ab_arm.sh $joined" | tr ' /' '__'; }

run_arm() { # <local-name> <arm-script-args...>
    local name=$1; shift
    local raw; raw="$(raw_name "$@")"
    local rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    local r0 r1 rc=0 t0 elapsed fault=0
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $name resets_before=${r0:-?} cmd=$*"
    bash docker-gaudi/run_device_h1462_ab.sh --host "$HOST" --sync-check \
        --build-dir "$BUILD_REL" -- bash ./h1462_ab_arm.sh "$@" \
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
    mech)
        for KEY in 27bq8 1bq8; do
            for ARM in on off; do
                run_arm "mech_${KEY}_${ARM}" mech "$KEY" "$ARM" 1
            done
        done
        ;;
    rate27|rate1b)
        if [ "$STAGE" = rate27 ]; then KEY=27bq8; else KEY=1bq8; fi
        for R in 1 2 3 4; do
            echo "[$(date -u +%FT%TZ)] === $KEY rate round $R: on then off ===" | tee -a "$LOG"
            run_arm "rate_${KEY}_on_r${R}" rate "$KEY" on "$R"
            run_arm "rate_${KEY}_off_r${R}" rate "$KEY" off "$R"
        done
        echo "[$(date -u +%FT%TZ)] === $KEY extra off run (A/A pair) ===" | tee -a "$LOG"
        run_arm "rate_${KEY}_off_aa" rate "$KEY" off 5
        ;;
    text)
        for KEY in 27bq8 1bq8; do
            for ARM in on off; do
                run_arm "text_${KEY}_${ARM}" text "$KEY" "$ARM"
            done
        done
        ;;
    ppl)
        for KEY in 27bq8 1bq8; do
            for ARM in on off; do
                run_arm "ppl_${KEY}_${ARM}" ppl "$KEY" "$ARM"
            done
        done
        ;;
    battery)
        run_arm battery_on battery on
        run_arm battery_off battery off
        ;;
    guards1)
        KIND=guard27q4
        echo "[$(date -u +%FT%TZ)] === $KIND round 1: on, off ===" | tee -a "$LOG"
        run_arm "${KIND}_on_r1" "$KIND" on 1
        run_arm "${KIND}_off_r1" "$KIND" off 1
        echo "[$(date -u +%FT%TZ)] === $KIND round 2: off, on ===" | tee -a "$LOG"
        run_arm "${KIND}_off_r2" "$KIND" off 2
        run_arm "${KIND}_on_r2" "$KIND" on 2
        ;;
    guards2|guards3)
        if [ "$STAGE" = guards2 ]; then KINDS="guard1bq4km guardf8"; else KINDS="guardmixed"; fi
        for KIND in $KINDS; do
            echo "[$(date -u +%FT%TZ)] === $KIND round 1: on, off ===" | tee -a "$LOG"
            run_arm "${KIND}_on_r1" "$KIND" on 1
            run_arm "${KIND}_off_r1" "$KIND" off 1
            echo "[$(date -u +%FT%TZ)] === $KIND round 2: off, on ===" | tee -a "$LOG"
            run_arm "${KIND}_off_r2" "$KIND" off 2
            run_arm "${KIND}_on_r2" "$KIND" on 2
        done
        ;;
    flipmech)
        for KEY in 27bq8 1bq8; do
            for ARM in new old; do
                run_arm "flipmech_${KEY}_${ARM}" flipmech "$KEY" "$ARM" 1
            done
        done
        ;;
    fliprate27|fliprate1b)
        if [ "$STAGE" = fliprate27 ]; then KEY=27bq8; else KEY=1bq8; fi
        for R in 1 2 3 4; do
            echo "[$(date -u +%FT%TZ)] === $KEY fliprate round $R: new then old ===" | tee -a "$LOG"
            run_arm "fliprate_${KEY}_new_r${R}" fliprate "$KEY" new "$R"
            run_arm "fliprate_${KEY}_old_r${R}" fliprate "$KEY" old "$R"
        done
        echo "[$(date -u +%FT%TZ)] === $KEY extra old run (A/A pair) ===" | tee -a "$LOG"
        run_arm "fliprate_${KEY}_old_aa" fliprate "$KEY" old 5
        ;;
    fliptext)
        for KEY in 27bq8 1bq8; do
            for ARM in new old; do
                run_arm "fliptext_${KEY}_${ARM}" fliptext "$KEY" "$ARM"
            done
        done
        ;;
    flipppl)
        for KEY in 27bq8 1bq8; do
            for ARM in new old; do
                run_arm "flipppl_${KEY}_${ARM}" flipppl "$KEY" "$ARM"
            done
        done
        ;;
    flipbattery)
        run_arm flipbattery_new flipbattery new
        run_arm flipbattery_old flipbattery old
        ;;
    flipguards1|flipguards2|flipguards3)
        if [ "$STAGE" = flipguards1 ]; then KINDS="guard27q4"; elif [ "$STAGE" = flipguards2 ]; then KINDS="guard1bq4km guardf8"; else KINDS="guardmixed"; fi
        for KIND in $KINDS; do
            echo "[$(date -u +%FT%TZ)] === flip$KIND round 1: new, old ===" | tee -a "$LOG"
            run_arm "flip${KIND}_new_r1" "flip${KIND}" new 1
            run_arm "flip${KIND}_old_r1" "flip${KIND}" old 1
            echo "[$(date -u +%FT%TZ)] === flip$KIND round 2: old, new ===" | tee -a "$LOG"
            run_arm "flip${KIND}_old_r2" "flip${KIND}" old 2
            run_arm "flip${KIND}_new_r2" "flip${KIND}" new 2
        done
        ;;
esac
say "STAGE_DONE stage=$STAGE resets_after=$(reset_count)"
lock_release
exit 0
