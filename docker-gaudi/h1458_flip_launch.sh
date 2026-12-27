#!/bin/bash
# h1458 Q4 slot kernel flagless flip gate launcher (dev box; one card owner).
# Same binary, two arms: new = GGML_GAUDI_MOE_SLOT_QUANT unset (flagless
# default), old = exactly "0".  The knob is set inside
# build_gaudi_h1458_slot/h1458_flip_arm.sh (container-side), never on the
# run_device command line.
#
# Stages (coordinator card-sharing split):
#   A : preflight 27B sanity (new) + interleaved timing rounds 1..8, release lock
#   B : interleaved timing rounds 9..16, text pair, determinism (new), guards
#       (27B Q4, aligned F8, 1B; 2 interleaved rounds each), release lock
#   P : (after a profiling build of the flipped lane) one profiled pair
#
# Card lock around each stage; idle check; reset count before/after every arm;
# stops on command failure, hard fault, or reset-count change.
set -u
cd "$(dirname "$0")/.." || exit 1
STAGE="${1:-}"
case "$STAGE" in A|B) ;; *) echo "usage: $0 A|B" >&2; exit 2 ;; esac
HOST="${H1458_HOST:-chraac@192.168.1.115}"
TREE="$(cd build_gaudi_h1458_slot 2>/dev/null && pwd)"
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "flip: build tree missing: build_gaudi_h1458_slot" >&2; exit 1; }
TREE="${TREE%/}"
OUT=run_logs/gaudi/device/h1458_slot_flip
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/launch.log"
for f in "$TREE/llama-bench" "$TREE/llama-cli" "$TREE/test-backend-ops" "$TREE/libggml-gaudi.so" \
         "$TREE/libscal.so" "$TREE/libhl_logger.so" "$TREE/kernels/tpc_func_lut.bin" \
         "$TREE/kernels/tpc_func_lut32.bin" "$TREE/kernels/moe_q4_0_slot_gemv_kc_gaudi2.o" \
         "$TREE/h1458_flip_arm.sh" "$TREE/build_rev.txt"; do
    [ -f "$f" ] || { echo "flip: missing staged file: $f" >&2; exit 1; }
done
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "flip: build_rev.txt empty" >&2; exit 1; }
FAULT_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device'

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }
reset_count() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tr -d '\r' | tail -1; }
card_busy() { sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x gaudi-bringup); if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi; exit 1' 2>/dev/null; }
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
            HELD) [ "$waited" -ge 3600 ] && { say "STOP: card lock held 60 min; not running"; return 1; }; sleep 10; waited=$((waited+10)) ;;
            *) sleep 10; waited=$((waited+10)); [ "$waited" -le 3600 ] || { say "STOP: ssh/lock probe failed"; return 1; } ;;
        esac
    done
}
lock_release() { if [ "$OUR_LOCK" = 1 ]; then sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1; OUR_LOCK=0; fi; }
trap 'lock_release' EXIT

raw_name() { # args after script: raw log key matching run_device's tr ' /' '__'
    local joined="$*"
    printf '%s' "bash ./h1458_flip_arm.sh $joined" | tr ' /' '__'
}

run_arm() { # <local-name> <arm-script-args...>
    local name=$1; shift
    local raw; raw="$(raw_name "$@")"
    local rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    local r0 r1 rc=0 t0 elapsed fault=0
    drop_page_cache
    r0=$(reset_count)
    t0=$(date +%s)
    say "ARM_START $name resets_before=${r0:-?} cmd=$*"
    bash docker-gaudi/run_device_flip.sh --host "$HOST" --sync-check \
        --build-dir ../build_gaudi_h1458_slot -- bash ./h1458_flip_arm.sh "$@" \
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

bench_num() { # <rawlog> <test>
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" 2>/dev/null | tr -d '\r' | grep -aE "^\|.*\| *$2 *\|" | tail -1 | \
        awk -F'|' '{v=$(NF-1); gsub(/^[ \t]+/,"",v); if (match(v, /^[0-9.]+/)) print substr(v, RSTART, RLENGTH)}'
}

verify_sanity27() {
    local rawlog=$1 tg pp knob fills hits pc ok
    tg=$(bench_num "$rawlog" tg256)
    pp=$(bench_num "$rawlog" pp512)
    knob=$(grep -ao 'GGML_GAUDI_MOE_SLOT_QUANT=[^ ]*' "$rawlog" 2>/dev/null | head -1 | cut -d= -f2-)
    fills=$(grep -ac 'Q4_0 slot arena' "$rawlog" 2>/dev/null || true); fills=${fills:-0}
    hits=$(grep -a 'L10 pass cache FINAL' "$rawlog" 2>/dev/null | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p')
    pc=$(grep -ao 'GGML_GAUDI_PASS_CACHE=[^ ]*' "$rawlog" 2>/dev/null | head -1 | cut -d= -f2-)
    ok=1
    [ "${knob:-}" = "(unset)" ] || ok=0
    [ "$fills" = 0 ] || ok=0
    [ -n "$hits" ] && [ "$hits" -gt 0 ] || ok=0
    [ "$pc" = "1" ] || ok=0
    awk -v t="${tg:-0}" 'BEGIN{exit !(t>=21.0 && t<=23.5)}' || ok=0
    say "SANITY27 tg256=${tg:-none} pp512=${pp:-none} knob=${knob:-none} fills=$fills hits=${hits:-0} pass_cache=${pc:-none} ok=$ok"
    [ "$ok" = 1 ] || { say "STOP: preflight sanity27 out of bar"; lock_release; exit 8; }
}

lock_acquire || exit 5
why=$(card_busy)
if [ -n "$why" ]; then say "STOP: card not idle ($why)"; exit 3; fi
say "START stage=$STAGE tree=$TREE rev=$REV resets_before=$(reset_count)"

if [ "$STAGE" = A ]; then
    run_arm sanity27 sanity27 new
    sanity_raw="run_logs/gaudi/device/$(raw_name sanity27 new).${REV}.log"
    verify_sanity27 "$sanity_raw"
    for R in 1 2 3 4 5 6 7 8; do
        if [ $((R % 2)) = 1 ]; then ARMS=(new old); else ARMS=(old new); fi
        echo "[$(date -u +%FT%TZ)] === timing round $R: ${ARMS[*]} ===" | tee -a "$LOG"
        for A in "${ARMS[@]}"; do
            run_arm "timing_${A}_r${R}" timing "$A" "$R"
        done
    done
    say "STAGE_A_DONE rounds=1..8 resets_after=$(reset_count)"
    lock_release
    exit 0
fi

# Stage B: rounds 9..16, text pair, determinism (new), guards.
for R in 9 10 11 12 13 14 15 16; do
    if [ $((R % 2)) = 1 ]; then ARMS=(new old); else ARMS=(old new); fi
    echo "[$(date -u +%FT%TZ)] === timing round $R: ${ARMS[*]} ===" | tee -a "$LOG"
    for A in "${ARMS[@]}"; do
        run_arm "timing_${A}_r${R}" timing "$A" "$R"
    done
done
say "TIMING_ROUNDS_DONE resets_after=$(reset_count)"

for A in new old; do
    run_arm "text_${A}" text "$A"
done
say "TEXT_PAIR_DONE resets_after=$(reset_count)"

run_arm det_new det new
say "DET_DONE resets_after=$(reset_count)"

for KIND in guard27 guardf8 guardb1; do
    for R in 1 2; do
        if [ $((R % 2)) = 1 ]; then ARMS=(new old); else ARMS=(old new); fi
        echo "[$(date -u +%FT%TZ)] === $KIND round $R: ${ARMS[*]} ===" | tee -a "$LOG"
        for A in "${ARMS[@]}"; do
            run_arm "${KIND}_${A}_r${R}" "$KIND" "$A" "$R"
        done
    done
done
say "GUARDS_DONE resets_after=$(reset_count)"

# Diagnostic (not a gate clause): llama-perplexity pair on 35B Q4, 16 chunks.
for A in new old; do
    run_arm "ppl_${A}" ppl "$A"
done
say "PERPLEXITY_DIAG_DONE resets_after=$(reset_count)"

# Diagnostics (not a gate clause): one profiled pair on the profiling build.
PROF_TREE="$(cd build_gaudi_h1458_slot_prof 2>/dev/null && pwd)"
[ -n "$PROF_TREE" ] && [ -d "$PROF_TREE" ] || { say "STOP: profiling tree missing"; lock_release; exit 9; }
for f in "$PROF_TREE/llama-bench" "$PROF_TREE/libggml-gaudi.so" "$PROF_TREE/libscal.so" \
         "$PROF_TREE/libhl_logger.so" "$PROF_TREE/kernels/tpc_func_lut.bin" \
         "$PROF_TREE/kernels/tpc_func_lut32.bin" "$PROF_TREE/kernels/moe_q4_0_slot_gemv_kc_gaudi2.o" \
         "$PROF_TREE/h1458_flip_prof_arm.sh" "$PROF_TREE/build_rev.txt"; do
    [ -f "$f" ] || { say "STOP: profiling tree missing $f"; lock_release; exit 9; }
done
PROF_REV="$(head -n 1 "$PROF_TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ "$PROF_REV" = "$REV" ] || { say "STOP: profiling tree rev $PROF_REV != gate rev $REV"; lock_release; exit 9; }
perf_n=$(grep -ao 'PERF_LOGGER' "$PROF_TREE/libggml-gaudi.so" 2>/dev/null | wc -l | tr -d ' \r\n')
[ "${perf_n:-0}" -ge 1 ] || { say "STOP: profiling tree lacks PERF_LOGGER"; lock_release; exit 9; }
for A in new old; do
    raw=$(printf '%s' "bash ./h1458_flip_prof_arm.sh prof $A 1" | tr ' /' '__')
    rawlog="run_logs/gaudi/device/${raw}.${REV}.log"
    drop_page_cache
    r0=$(reset_count); t0=$(date +%s); rc=0
    say "ARM_START prof_$A resets_before=${r0:-?} cmd=prof $A 1"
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
    [ -f "$rawlog" ] || { say "STOP: raw log missing at prof_$A"; lock_release; exit 7; }
done
say "PROFILE_PAIR_DONE resets_after=$(reset_count)"
say "STAGE_B_DONE rounds=9..16 text det guards ppl prof resets_after=$(reset_count)"
lock_release
exit 0
