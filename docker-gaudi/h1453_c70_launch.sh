#!/bin/bash
# h1453 C70 dev-box launcher (one card owner; holds /tmp/gaudi_card.lock).
# ONE run_device.sh invocation per arm (or per driver mode that loops arms
# in-container); stops at the first arm whose gate is not PASS.
#
#   bash docker-gaudi/h1453_c70_launch.sh <build-tree> <stage>
# stages: preflight | textdet | f8all | pplboth | q4both | b27both | b1both
#         | all | one <mode> [args...]
#
# Run it from the builder root (h:/code/cpp/ml/llama-cpp-qnn-builder).
# Records the card host's kernel-log reset count before and after each arm.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1453_C70_HOST:-chraac@192.168.1.115}"
TREE_ARG="${1:-}"
STAGE="${2:-all}"
shift 2 2>/dev/null || true

case "$STAGE" in
    preflight|textdet|f8all|pplboth|q4both|b27both|b1both|all|one) ;;
    *) echo "usage: h1453_c70_launch.sh <build-tree> <preflight|textdet|f8all|pplboth|q4both|b27both|b1both|all|one <mode> [args...]>" >&2; exit 2 ;;
esac
[ -n "$TREE_ARG" ] || { echo "usage: h1453_c70_launch.sh <build-tree> <stage>" >&2; exit 2; }
case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "h1453_c70: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 "$TREE/h1453_c70_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || { echo "h1453_c70: no revision in $TREE (build_rev.txt and h1453_c70_rev.txt empty)" >&2; exit 1; }
OUT=run_logs/gaudi/device/h1453
LOG="$OUT/launch_c70_stage${STAGE}.log"
mkdir -p "$OUT" || exit 1

[ -f docker-gaudi/h1453_c70_gate.sh ] || { echo "h1453_c70: missing docker-gaudi/h1453_c70_gate.sh" >&2; exit 1; }
cp docker-gaudi/h1453_c70_gate.sh "$TREE/h1453_c70_gate.sh" || { echo "h1453_c70: could not copy gate driver into $TREE" >&2; exit 1; }
[ -f "$TREE/h1453_c70_rev.txt" ] || echo "$REV" > "$TREE/h1453_c70_rev.txt"
for f in "$TREE/h1363_ppl_corpus.txt" "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/softmax_f32_router_gaudi2.o" "$TREE/kernels/argsort_f32_router_gaudi2.o"; do
    [ -f "$f" ] || { echo "h1453_c70: missing staging file: $f" >&2; exit 1; }
done

LOCK=/tmp/gaudi_card.lock
if [ -d "$LOCK" ]; then
    now=$(date +%s); mt=$(stat -c %Y "$LOCK" 2>/dev/null || echo "$now")
    if [ $((now - mt)) -gt 2400 ]; then
        echo "h1453_c70: /tmp/gaudi_card.lock is older than 40 minutes -- stopping, tell the orchestrator" >&2
        exit 4
    fi
fi
acquired=0
until mkdir "$LOCK" 2>/dev/null; do sleep 20; done
acquired=1
trap '[ "$acquired" = 1 ] && rmdir "$LOCK" 2>/dev/null; true' EXIT

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

reset_count() {
    ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" \
        "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" 2>/dev/null | tail -1
}

card_busy() { # 0 = idle; prints what is running otherwise
    ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" '
        c=$(docker ps -q | wc -l)
        p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x llama-perplexity; pgrep -x test-backend-ops)
        if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$(echo $p | tr "\n" " ")"; exit 0; fi
        exit 1' 2>/dev/null
}

wait_card() {
    local n=0 why
    while :; do
        why=$(card_busy) || return 0
        n=$((n + 1))
        [ $((n % 10)) = 1 ] && say "card host not idle, waiting ($why)"
        [ "$n" -lt 480 ] || { say "card host still not idle after $n minutes -- giving up"; exit 3; }
        sleep 60
    done
}

drop_model_cache() {
    ssh -o ConnectTimeout=60 -o BatchMode=yes "$HOST" '
        free=$(awk "/MemFree/ {print \$2}" /proc/meminfo)
        [ "${free:-0}" -ge 3000000 ] && exit 0
        python3 -c "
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
"
        awk "/MemFree|MemAvailable/ {printf \"%s=%s kB \", \$1, \$2}" /proc/meminfo; echo' 2>/dev/null | tail -1
}

# run one driver mode via run_device; log under OUT/h1453_c70_launch_<label>.log
run_mode() { # <label> <mode> [args...]
    local label=$1; shift
    local log="$OUT/h1453_c70_launch_${label}.${REV}.log" rc tries=0 r0 r1 why
    while :; do
        wait_card
        why=$(drop_model_cache)
        [ -z "$why" ] || say "card host memory low: dropped cached pages under ~/gaudi-device ($why)"
        r0=$(reset_count)
        say "START $label resets_before=${r0:-?}"
        bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- \
            ./h1453_c70_gate.sh "$@" >"$log" 2>&1
        rc=$?
        r1=$(reset_count)
        if [ "$rc" = 0 ] && grep -aq 'gate: PASS\|: PASS' "$log" 2>/dev/null && ! grep -aq 'gate: FAIL' "$log" 2>/dev/null; then
            say "PASS  $label resets_after=${r1:-?} $(grep -aE 'tg128=|pp512=|ppl_value:|sched_debug:|router_ops:|per_token_flush|text_cmp:|det: |PASS' "$log" | tail -8 | tr '\n' ' ' | cut -c1-500)"
            return 0
        fi
        if [ "$tries" -lt 2 ] && grep -aqE 'Failed to create context|ctx_init failed|hlthunk_device_memory_alloc failed' "$log" 2>/dev/null \
           && ! grep -aqE 'Going to reset|reset device' "$log" 2>/dev/null; then
            tries=$((tries + 1))
            say "LOAD  $label: card host out of free memory for the device context; waiting 90 s, retry $tries of 2"
            sleep 90
            continue
        fi
        say "STOP  $label rc=$rc resets_after=${r1:-?} -- gate not PASS; nothing further is launched"
        grep -a -E 'gate: |FAIL|TIMED OUT|faults:|errors:|census:|tg128=|pp512=|ppl_value:' "$log" 2>/dev/null | tail -30 >>"$LOG"
        return 1
    done
}

# guard arm: one run_device invocation per arm/round (27B host-memory budget)
run_guard_arm() { # <kind> <arm> <round>
    local kind=$1 arm=$2 r=$3 label="${1}_${2}r${3}"
    run_mode "$label" "$kind" "$arm" "$r"
}

do_preflight() {
    run_mode attest_off attest || return 1
    run_mode sd_off sd off || return 1
    run_mode sd_on sd on || return 1
    say "preflight complete"
}
do_textdet() {
    run_mode textboth textboth || return 1
    run_mode deton textdet || return 1
    say "textdet complete"
}
do_f8all() {
    run_mode f8all f8all || return 1
    say "f8all complete"
}
do_pplb() {
    run_mode pplboth pplboth || return 1
    say "pplboth complete"
}
do_q4both() {
    run_mode q4both q4both || return 1
    say "q4both complete"
}
do_b1both() {
    run_mode b1both b1both || return 1
    say "b1both complete"
}
do_b27both() {
    local R A
    for R in 1 2; do
        if [ $((R % 2)) = 1 ]; then
            run_guard_arm b27 on "$R" || return 1
            run_guard_arm b27 off "$R" || return 1
        else
            run_guard_arm b27 off "$R" || return 1
            run_guard_arm b27 on "$R" || return 1
        fi
    done
    say "b27both complete"
}

case "$STAGE" in
    preflight) do_preflight || exit 1 ;;
    textdet)   do_textdet || exit 1 ;;
    f8all)     do_f8all || exit 1 ;;
    pplboth)   do_pplb || exit 1 ;;
    q4both)    do_q4both || exit 1 ;;
    b27both)   do_b27both || exit 1 ;;
    b1both)    do_b1both || exit 1 ;;
    one)       run_mode "one_${*// /_}" "$@" || exit 1 ;;
    all)
        do_preflight || exit 1
        do_textdet || exit 1
        do_f8all || exit 1
        do_pplb || exit 1
        do_q4both || exit 1
        do_b27both || exit 1
        do_b1both || exit 1
        ;;
esac
say "stage $STAGE complete"
