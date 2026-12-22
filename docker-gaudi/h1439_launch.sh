#!/bin/bash
# h1439 dev-box launcher. ONE run_device.sh invocation per process, in the
# order below; stops at the first arm whose gate is not PASS.
#
#   bash docker-gaudi/h1439_launch.sh 1     # stage 1: the hoist flip's flagless gate
#   bash docker-gaudi/h1439_launch.sh 2     # stage 2: cast cache and cast unroll A/B
#
# Before every arm the launcher checks that the card host is idle (no device
# container, no llama-bench / llama-cli / test-backend-ops process: exact-name
# pgrep, never pgrep -f, which matches the ssh shell itself) and waits while
# it is not. The card is shared: if someone else is using it, this launcher
# queues behind them.
#
# Stage 1 (24 processes): aligned off/hoist0 x6 interleaved, aligned text pair,
#   unaligned off/hoist0 x3 interleaved, unaligned text pair, Q4 off/hoist0 x1.
# Stage 2 (first probe, then the A/B): one r_a_cache process (the cast cache
#   has never run on a device); if it passes its gate, aligned off/cache/unroll
#   x4 interleaved, aligned text pair, Q4 cache/unroll x1. The unroll body is
#   not probed alone first: it is a per-cast kernel swap with exact cells.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1439_HOST:-chraac@192.168.1.115}"
STAGE="${1:-}"
OUT=run_logs/gaudi/device/h1439
LOG="$OUT/launch_stage${STAGE}.log"
REV=643eaeae1a
mkdir -p "$OUT" || exit 1
[ -f build_gaudi/h1439_gate_ab.sh ] || { echo "h1439: copy docker-gaudi/h1439_gate_ab.sh into build_gaudi/ first" >&2; exit 1; }
[ "$(head -n 1 build_gaudi/build_rev.txt | tr -d '\r\n')" = "$REV" ] || { echo "h1439: build_gaudi is not at $REV" >&2; exit 1; }

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

card_busy() { # 0 = idle; prints what is running otherwise
    ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" '
        c=$(docker ps -q | wc -l)
        p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x test-backend-ops)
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

arm() { # <arm> [repeat]
    local a=$1 r="${2:-}" log rc
    wait_card
    log="$OUT/h1439_${a}${r:+r$r}.$REV.log"
    say "START $a${r:+ r$r}"
    if [ -n "$r" ]; then
        bash docker-gaudi/run_device.sh --host "$HOST" --sync-check -- env "H1439_R=$r" ./h1439_gate_ab.sh "$a" >>"$LOG" 2>&1
    else
        bash docker-gaudi/run_device.sh --host "$HOST" --sync-check -- ./h1439_gate_ab.sh "$a" >>"$LOG" 2>&1
    fi
    rc=$?
    if [ "$rc" = 0 ] && grep -aq 'gate: PASS' "$log" 2>/dev/null; then
        say "PASS  $a${r:+ r$r}  $(grep -a 'bench tg128:\|perf_line:' "$log" | tail -1 | sed 's/^ *//' | cut -c1-80)"
        return 0
    fi
    say "STOP  $a${r:+ r$r} rc=$rc -- gate not PASS; nothing further is launched"
    grep -a -A12 -- "--- END $a" "$log" 2>/dev/null | tail -14 >>"$LOG"
    return 1
}

case "$STAGE" in
1)
    for r in 1 2 3 4 5 6; do arm r_a_off "$r" || exit 1; arm r_a_hoist0 "$r" || exit 1; done
    arm t_a_off || exit 1; arm t_a_hoist0 || exit 1
    for r in 1 2 3; do arm r_u_off "$r" || exit 1; arm r_u_hoist0 "$r" || exit 1; done
    arm t_u_off || exit 1; arm t_u_hoist0 || exit 1
    arm r_q4_off 1 || exit 1; arm r_q4_hoist0 1 || exit 1
    ;;
2)
    arm r_a_cache 1 || exit 1
    for r in 1 2 3 4; do arm r_a_off "$((r + 6))" || exit 1; arm r_a_cache "$((r + 1))" || exit 1; arm r_a_unroll "$r" || exit 1; done
    arm t_a_cache || exit 1; arm t_a_unroll || exit 1
    arm r_q4_cache 1 || exit 1; arm r_q4_unroll 1 || exit 1
    ;;
*) echo "usage: h1439_launch.sh 1|2" >&2; exit 2 ;;
esac
say "stage $STAGE complete"
