#!/bin/bash
# h1472_launch.sh -- dev-box launcher for the h1472 Q8_0 -> f16 dequant strip
# gate (DQ8B rung, one invocation = one run_device.sh call).
# Adapted from build_gaudi_h1461k/h1461_launch_k.sh for build_gaudi_h1472:
#   - tree build_gaudi_h1472, logs run_logs/gaudi/device/h1472_q8
#   - arguments [runs] [warmup] [tag] (no rung: one kernel ELF,
#     dequant_q8_0_f16): runs = GAUDI_DQ8B_RUNS (default 30), warmup =
#     GAUDI_DQ8B_WARMUP (default 5), tag suffixes the log name
#   - gate: every shape line must print `[DQ8B PASS] shape ...`, the run must
#     end with `[DQ8B PASS]`, no `[DQ8B FAIL]` line, kernel echo matches, rc 0;
#     any `[DQ8B FAIL]` fails the gate.
#   - lock wait bounded at a UTC deadline (default today 23:59:00Z, override
#     with H1472_LOCK_DEADLINE=YYYY-MM-DDTHH:MM:SSZ): if the lock is still
#     HELD at the deadline, stop without taking the card (exit 6). A free lock
#     is taken whenever it is found, including after the deadline.
#
#   bash build_gaudi_h1472/h1472_launch.sh [runs] [warmup] [tag]
#   defaults: runs=30 warmup=5 tag=""
#
# Per run:
#   - wait for /tmp/gaudi_card.lock to be absent and take it with mkdir
#     (release with rmdir ONLY if this launcher created it; never remove a
#     foreign lock)
#   - refuse to start if a foreign benchmark process or container is running
#   - drop the card-host page cache with the unprivileged posix_fadvise
#     (DONTNEED) pass over ~/gaudi-device
#   - record the kernel-journal reset count before and after (read-only
#     `journalctl -k`, counted with tr/wc)
#   - stop immediately on a reset-count change, unreadable count, device
#     fault, mock launcher, or gate FAIL; nothing further is launched
#
# Exit: 0 PASS, 1 gate FAIL, 2 usage, 3 card busy, 4 reset count, 5 lock, 6 window missed.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="${H1472_HOST:-chraac@192.168.1.115}"
TREE="$(cd build_gaudi_h1472 2>/dev/null && pwd)" || { echo "h1472: build tree missing" >&2; exit 1; }
TREE="${TREE%/}"
OUT=run_logs/gaudi/device/h1472_q8
LOG="$OUT/launch.log"
mkdir -p "$OUT" || exit 1

USAGE="usage: h1472_launch.sh [runs] [warmup] [tag]"
RUNS="${1:-30}"; WARM="${2:-5}"; TAG="${3:-}"
case "$RUNS" in
    ''|*[!0-9]*|0) echo "$USAGE" >&2; echo "h1472: bad runs arg '$RUNS' (want positive integer)" >&2; exit 2 ;;
esac
case "$WARM" in
    ''|*[!0-9]*) echo "$USAGE" >&2; echo "h1472: bad warmup arg '$WARM' (want non-negative integer)" >&2; exit 2 ;;
esac

REV="$(head -n 1 "$TREE/h1472_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV="h1472_unknown"

for f in "$TREE/gaudi-bringup" "$TREE/h1472_probe.sh" "$TREE/h1472_rev.txt" \
         "$TREE/libggml-gaudi.so" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
         "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/dequant_q8_0_f16_gaudi2.o"; do
    [ -f "$f" ] || { echo "h1472: missing staging file: $f" >&2; exit 1; }
done

say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@"; }

DEADLINE_ISO="${H1472_LOCK_DEADLINE:-$(date -u +%Y-%m-%d)T23:59:00Z}"
DEADLINE_EPOCH="$(date -u -d "$DEADLINE_ISO" +%s 2>/dev/null)"
[ -n "$DEADLINE_EPOCH" ] || { echo "h1472: bad lock deadline '$DEADLINE_ISO'" >&2; exit 2; }

reset_count() {
    local n
    n=$(sshq "journalctl -k 2>/dev/null | tr -d '\r' | grep -F 'Successfully finished resetting' | wc -l" 2>/dev/null | tr -d ' \r\n')
    printf '%s' "$n"
}

card_busy() {
    sshq '
        c=$(docker ps -q | wc -l)
        p=$(ps -eo comm= | tr -d " " | grep -xE "llama-bench|llama-cli|llama-perplexity|llama-server|test-backend-ops|gaudi-bringup|p1_race\.sh|p1_race" | tr "\n" " ")
        if [ "$c" != 0 ] || [ -n "$p" ]; then echo "busy: containers=$c procs=$p"; fi' 2>/dev/null | tr -d '\r' | tail -1
}

mem_free_kb() {
    sshq "awk '/^MemFree:/ {print \$2}' /proc/meminfo" 2>/dev/null | tr -d '\r' | tail -1
}

drop_model_cache() {
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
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
    mem_free_kb
}

OUR_LOCK=0
lock_release() {
    if [ "$OUR_LOCK" = 1 ]; then
        sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true' >/dev/null 2>&1
        OUR_LOCK=0
    fi
}
trap 'lock_release' EXIT
trap 'lock_release; exit 130' INT TERM

lock_acquire() {
    local waited=0 ans now
    while :; do
        ans=$(sshq 'if [ ! -e /tmp/gaudi_card.lock ]; then mkdir /tmp/gaudi_card.lock 2>/dev/null && echo GOT || echo RACE; else echo HELD; fi' 2>/dev/null | tr -d '\r' | tail -1)
        case "$ans" in
            GOT) OUR_LOCK=1; return 0 ;;
            RACE) sleep 2; waited=$((waited + 2)) ;;
            HELD|*)
                now=$(date -u +%s)
                if [ "$now" -ge "$DEADLINE_EPOCH" ]; then
                    say "STOP: /tmp/gaudi_card.lock still held at $(date -u +%FT%TZ) (deadline ${DEADLINE_ISO}); window missed after ${waited}s wait"
                    return 1
                fi
                [ $((waited % 60)) -lt 10 ] && say "WAIT: /tmp/gaudi_card.lock held (${ans:-ssh-fail}); polling (waited ${waited}s, deadline ${DEADLINE_ISO})"
                sleep 5; waited=$((waited + 5))
                ;;
        esac
    done
}

TAGNAME="r${RUNS}_w${WARM}"
[ -n "$TAG" ] && TAGNAME="${TAGNAME}_${TAG}"
LABEL="$TAGNAME"
RLOG="$OUT/h1472_dq8b_${TAGNAME}.${REV}.log"
CLOG="$OUT/console_${LABEL}.${REV}.log"

if ! lock_acquire; then
    exit 6
fi
why=$(card_busy)
if [ -n "$why" ]; then
    lock_release
    say "STOP  $LABEL: card not idle ($why) -- refusing to start"
    exit 3
fi
free_kb=$(mem_free_kb); before=${free_kb:-?}
after=$(drop_model_cache)
say "CACHE $LABEL: fadvise(DONTNEED) over ~/gaudi-device; MemFree ${before} -> ${after:-?} kB"
r0=$(reset_count)
say "START $LABEL tree=$TREE rev=$REV resets_before=${r0:-?} args=$RUNS $WARM $TAG (deadline=${DEADLINE_ISO})"

RD_ARGS=(--host "$HOST" --sync-check --build-dir "$TREE")

rm -f "$RLOG"
START=$(date +%s)
rc=0
bash docker-gaudi/run_device.sh "${RD_ARGS[@]}" -- \
    env H1472_OUT=/mnt/run_logs/gaudi/h1472_q8 bash ./h1472_probe.sh dequant "$RUNS" "$WARM" "$TAG" >"$CLOG" 2>&1 || rc=$?
ELAPSED=$(( $(date +%s) - START ))
r1=$(reset_count)
if [ -z "$r0" ] || [ -z "$r1" ]; then
    say "STOP  $LABEL: reset count unavailable (before=${r0:-?} after=${r1:-?}) -- nothing further is launched"
    lock_release
    exit 4
fi
if [ "$r0" != "$r1" ]; then
    say "STOP  $LABEL: card reset count changed ${r0} -> ${r1}; nothing further is launched"
    lock_release
    exit 4
fi
lock_release
say "END   $LABEL rc=$rc elapsed_s=$ELAPSED resets_before=$r0 resets_after=$r1"

# probe output from the raw log (fetched into OUT) or the console copy
SRC="$RLOG"
[ -f "$SRC" ] || SRC="$CLOG"
SRCS=("$CLOG")
[ -f "$RLOG" ] && [ "$RLOG" != "$CLOG" ] && SRCS+=("$RLOG")
gate=$(grep -a '^  gate:' "${SRCS[@]}" 2>/dev/null | tail -1 | tr -d '\r')
fault=0
grep -aqE 'tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|!! DEVICE FAULT' "${SRCS[@]}" 2>/dev/null && fault=1
mock=0
grep -aq 'MOCK launcher' "${SRCS[@]}" 2>/dev/null && mock=1
grep -aE '^\[DQ8B|^  (attest|gate|log|faults|kernel echo|shapes):' "${SRCS[@]}" 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$LOG"
if [ "$fault" = 1 ]; then
    say "FAIL  $LABEL: DEVICE FAULT in log -- stop (resets_before=$r0 resets_after=$r1)"
    exit 1
fi
if [ "$mock" = 1 ]; then
    say "FAIL  $LABEL: MOCK launcher -- nothing ran on the card"
    exit 1
fi
anyfail=0
grep -aq '^\[DQ8B FAIL\]' "${SRCS[@]}" 2>/dev/null && anyfail=1
ntot=$(grep -acE '^\[DQ8B (PASS|FAIL)\] shape ' "$SRC" 2>/dev/null || true)
npass=$(grep -acE '^\[DQ8B PASS\] shape ' "$SRC" 2>/dev/null || true)
last=$(grep -aE '^\[DQ8B' "$SRC" 2>/dev/null | tail -1 | tr -d '\r')
if [ "$rc" = 0 ] && printf '%s\n' "$gate" | grep -aq 'gate: PASS' \
   && [ "$anyfail" = 0 ] && [ "$ntot" -gt 0 ] && [ "$npass" = "$ntot" ] \
   && [ "$last" = "[DQ8B PASS]" ]; then
    say "PASS  $LABEL rc=$rc shapes=$npass/$ntot resets_before=$r0 resets_after=$r1 log=$RLOG"
    exit 0
fi
say "FAIL  $LABEL rc=$rc ${gate:-gate=missing} shapes=${npass:-0}/${ntot:-0} last=${last:-none} resets_before=$r0 resets_after=$r1 log=$RLOG"
exit 1
