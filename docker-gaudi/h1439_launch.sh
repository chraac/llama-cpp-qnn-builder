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
# Host memory: the 59 GB model is mmap-loaded, so after a few loads the card
# host's free memory falls under what the device context needs and the load
# fails with "Failed to create context -12" / hlthunk_device_memory_alloc
# failed (no reset, no attestation). That is a host-memory stop, not a fault:
# the launcher drops the cached pages of the two model files with an
# unprivileged posix_fadvise(DONTNEED) when MemAvailable is under 3.5 GB, and
# retries an arm once when it fails that way; the cache drop triggers on MemFree < 3 GB. An arm whose log already says
# gate: PASS is skipped, so a stopped campaign resumes with the same command.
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
REV="$(head -n 1 build_gaudi/build_rev.txt 2>/dev/null | tr -d '\r\n')"
case "$REV" in 643eaeae1a|53f99a0da6) ;; *) echo "h1439: build_gaudi is not at 643eaeae1a or 53f99a0da6 (found '$REV')" >&2; exit 1 ;; esac
mkdir -p "$OUT" || exit 1
[ -f build_gaudi/h1439_gate_ab.sh ] || { echo "h1439: copy docker-gaudi/h1439_gate_ab.sh into build_gaudi/ first" >&2; exit 1; }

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

MODEL_CACHE_FILES=(
    "~/gaudi-device/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf"
    "~/gaudi-device/models/h1409_qwen4_lossless_l0_39_f8.gguf"
)

drop_model_cache() { # unprivileged posix_fadvise(DONTNEED) on the card host when memory is tight
    # Trigger: MemFree < 3 GB. MemAvailable counts the page cache and stays near 14 GB even when
    # the free memory is too fragmented for the device context's contiguous allocation
    # (ctx_init failed -12 with 179 MB free and 14 GB available).
    ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" '
        free=$(awk "/MemFree/ {print \$2}" /proc/meminfo)
        [ "${free:-0}" -ge 3000000 ] && exit 0
        python3 -c "
import os, sys
for p in sys.argv[1:]:
    fd = os.open(os.path.expanduser(p), os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
" "$@"
        awk "/MemFree|MemAvailable/ {printf \"%s=%s kB \", \$1, \$2}" /proc/meminfo; echo' \
        "${MODEL_CACHE_FILES[@]}" 2>/dev/null | tail -1
}

arm() { # <arm> [repeat]
    local a=$1 r="${2:-}" log rc tries=0 why
    log="$OUT/h1439_${a}${r:+r$r}.$REV.log"
    if [ -f "$log" ] && grep -aq 'gate: PASS' "$log"; then
        say "SKIP  $a${r:+ r$r}  (already PASS)"
        return 0
    fi
    while :; do
        wait_card
        if [ -f "$log" ]; then     # an earlier attempt failed to load: keep its log under another name
            mv "$log" "$log.loadfail$(date -u +%H%M%S)" || exit 1
        fi
        why=$(drop_model_cache)
        [ -z "$why" ] || say "card host memory low: dropped the cached model pages ($why)"
        # The driver refuses to overwrite a log, and its log lives on the card host,
        # root-owned (the container writes it): a failed attempt left one there. Its
        # copy is kept locally as <log>.loadfail<time>; the stale one is removed
        # through a container that runs as root.
        ssh -o ConnectTimeout=60 -o BatchMode=yes "$HOST" "docker run --rm -v ~/gaudi-device/run_logs:/logs --entrypoint rm chraac/llama-cpp-gaudi-builder:latest -f /logs/gaudi/h1439/${log##*/}" 2>/dev/null
        say "START $a${r:+ r$r}${tries:+ (retry $tries)}"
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
        # A host-memory load failure is not a gate failure (no reset, no attestation): retry once.
        if [ "$tries" = 0 ] && grep -aqE 'Failed to create context|ctx_init failed|hlthunk_device_memory_alloc failed' "$log" 2>/dev/null \
           && ! grep -aqE 'Going to reset|reset device' "$log" 2>/dev/null; then
            tries=1
            say "LOAD  $a${r:+ r$r}: the card host was out of free memory for the device context; waiting 90 s, retrying once"
            sleep 90
            continue
        fi
        say "STOP  $a${r:+ r$r} rc=$rc -- gate not PASS; nothing further is launched"
        grep -a -A12 -- "--- END $a" "$log" 2>/dev/null | tail -14 >>"$LOG"
        return 1
    done
}

case "$STAGE" in
1)
    for r in 1 2 3 4 5 6; do arm r_a_off "$r" || exit 1; arm r_a_hoist0 "$r" || exit 1; done
    arm t_a_off || exit 1; arm t_a_hoist0 || exit 1
    for r in 1 2 3; do arm r_u_off "$r" || exit 1; arm r_u_hoist0 "$r" || exit 1; done
    arm t_u_off || exit 1; arm t_u_hoist0 || exit 1
    arm r_q4_off 1 || exit 1; arm r_q4_hoist0 1 || exit 1
    ;;
cache8)
    # Powered repeat of the cast-cache A/B (stage 2 was n=4 flagless / n=5 cache with a 2 %
    # spread, so it could not resolve a sub-1 % effect). Decision rule fixed before this run,
    # the user's ship policy ("launch if no regression") rather than stage 2's +2.0 % bar:
    # the cast cache becomes the default iff (a) every one of the 8 cache processes is faster
    # than every one of the 8 flagless processes, (b) pp512 is within +-1 %, (c) greedy text is
    # identical (stage 2: 64/64), (d) the Q4 mean is not lower by more than 1 %. Otherwise it
    # stays opt-in. The cast unroll is not repeated: stage 2 read -1.39 % with overlap.
    for r in 1 2 3 4 5 6 7 8; do arm r_a_off "$((r + 10))" || exit 1; arm r_a_cache "$((r + 5))" || exit 1; done
    for r in 2 3 4; do arm r_q4_off "$r" || exit 1; arm r_q4_cache "$r" || exit 1; done
    ;;
cacheflip)
    # Flagless gate of the cast-cache default (h1442, tree 53f99a0da6): the new default
    # (flagless) against GGML_GAUDI_BF16_CAST_CACHE=0, same binary. Gate, fixed before the
    # run: greedy text identical, 0 faults, pp512 within 1 %, Q4 mean within 1 %, and the
    # flagless mean not lower than the =0 mean by more than 1 % (a lower mean is reported
    # as a regression of the flip, whatever the earlier A/B read).
    for r in 1 2 3 4 5 6 7 8; do arm r_a_off "$((r + 20))" || exit 1; arm r_a_cache0 "$r" || exit 1; done
    arm t_a_flagless || exit 1; arm t_a_cache0 || exit 1
    for r in 1 2 3; do arm r_q4_off "$((r + 4))" || exit 1; arm r_q4_cache0 "$r" || exit 1; done
    ;;
2)
    arm r_a_cache 1 || exit 1
    for r in 1 2 3 4; do arm r_a_off "$((r + 6))" || exit 1; arm r_a_cache "$((r + 1))" || exit 1; arm r_a_unroll "$r" || exit 1; done
    arm t_a_cache || exit 1; arm t_a_unroll || exit 1
    arm r_q4_cache 1 || exit 1; arm r_q4_unroll 1 || exit 1
    ;;
*) echo "usage: h1439_launch.sh 1|2|cache8|cacheflip" >&2; exit 2 ;;
esac
say "stage $STAGE complete"
