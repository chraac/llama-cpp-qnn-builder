#!/bin/bash
# h1440 dev-box launcher. ONE run_device.sh invocation per process, in the
# order below; stops at the first arm whose gate is not PASS.
#
#   bash docker-gaudi/h1440_probe_launch.sh probe
#     11 processes: aligned off/sig x4 interleaved, text pair, one scheduler
#     dump (sig env). sig = GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0
#     GGML_GAUDI_CLAIM_SOFTPLUS=0: every SIGMOID node claimed with the existing
#     v_sigmoid_f32 body, SILU and SOFTPLUS left on the CPU. The existing body
#     is not bit-exact with the CPU, so the text pair is recorded, and a text
#     difference is the expected result, not a failure.
#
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
HOST="${H1440_HOST:-chraac@192.168.1.115}"
STAGE="${1:-probe}"
OUT=run_logs/gaudi/device/h1440
LOG="$OUT/launch_stage${STAGE}.log"
REV=643eaeae1a
mkdir -p "$OUT" || exit 1
[ -f build_gaudi/h1440_probe.sh ] || { echo "h1440: copy docker-gaudi/h1440_gate_ab.sh into build_gaudi/ first" >&2; exit 1; }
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
    log="$OUT/h1440_${a}${r:+r$r}.$REV.log"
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
        ssh -o ConnectTimeout=60 -o BatchMode=yes "$HOST" "docker run --rm -v ~/gaudi-device/run_logs:/logs --entrypoint rm chraac/llama-cpp-gaudi-builder:latest -f /logs/gaudi/h1440/${log##*/}" 2>/dev/null
        say "START $a${r:+ r$r}${tries:+ (retry $tries)}"
        if [ -n "$r" ]; then
            bash docker-gaudi/run_device.sh --host "$HOST" --sync-check -- env "H1440_R=$r" ./h1440_probe.sh "$a" >>"$LOG" 2>&1
        else
            bash docker-gaudi/run_device.sh --host "$HOST" --sync-check -- ./h1440_probe.sh "$a" >>"$LOG" 2>&1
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
probe)
    for r in 1 2 3 4; do arm r_a_off "$r" || exit 1; arm r_a_sig "$r" || exit 1; done
    arm t_a_off || exit 1; arm t_a_sig || exit 1
    arm sd_a_sig || exit 1
    ;;
pure)
    # sigmoid only (CLAIM_OFF keeps SCALE, SSM_CONV and CONCAT on the CPU), with a fresh
    # flagless arm in the same window: repeats 5-8 for flagless, 1-4 for pure.
    for r in 1 2 3 4; do arm r_a_off "$((r + 4))" || exit 1; arm r_a_pure "$r" || exit 1; done
    arm t_a_pure || exit 1
    arm sd_a_pure || exit 1
    ;;
*) echo "usage: h1440_probe_launch.sh [probe|pure]" >&2; exit 2 ;;
esac
say "probe complete"
