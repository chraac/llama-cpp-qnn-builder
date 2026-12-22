#!/bin/bash
# h1440 PROBE dev-box launcher (sibling of h1439_launch.sh; do not run the two
# at the same time -- one card owner). ONE run_device.sh invocation per
# process; stops at the first arm whose gate is not PASS. 11 processes:
#   aligned off/sig x4 interleaved, text pair, one scheduler dump (sig env).
# The existing sigmoid body is not bit-exact with the CPU: the text pair is
# recorded, and a text difference here is the expected result, not a failure.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1440_HOST:-chraac@192.168.1.115}"
STAGE="${1:-probe}"
OUT=run_logs/gaudi/device/h1440
LOG="$OUT/launch_${STAGE}.log"
REV=643eaeae1a
mkdir -p "$OUT" || exit 1
[ -f build_gaudi/h1440_probe.sh ] || { echo "h1440: copy docker-gaudi/h1440_probe.sh into build_gaudi/ first" >&2; exit 1; }
[ "$(head -n 1 build_gaudi/build_rev.txt | tr -d '\r\n')" = "$REV" ] || { echo "h1440: build_gaudi is not at $REV" >&2; exit 1; }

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
    log="$OUT/h1440_${a}${r:+r$r}.$REV.log"
    say "START $a${r:+ r$r}"
    if [ -n "$r" ]; then
        bash docker-gaudi/run_device.sh --host "$HOST" --sync-check -- env "H1440_R=$r" ./h1440_gate_ab.sh "$a" >>"$LOG" 2>&1
    else
        bash docker-gaudi/run_device.sh --host "$HOST" --sync-check -- ./h1440_gate_ab.sh "$a" >>"$LOG" 2>&1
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

case "${STAGE:-probe}" in
probe)
    for r in 1 2 3 4; do arm r_a_off "$r" || exit 1; arm r_a_sig "$r" || exit 1; done
    arm t_a_off || exit 1; arm t_a_sig || exit 1
    arm sd_a_sig || exit 1
    ;;
*) echo "usage: h1440_probe_launch.sh [probe]" >&2; exit 2 ;;
esac
say "probe complete"
