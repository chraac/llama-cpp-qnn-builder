#!/bin/bash
# h1484 bias-xp lane model-free card cell runner (dev box; ONE card owner).
#
#   bash docker-gaudi/h1484_bias_cell.sh [build-tree]
#   default build-tree: build_gaudi_h1484_bias (override with H1484_BIAS_TREE or the arg)
#
# Runs the standalone card cell `./test-gaudi-bias-splp-xp-card` inside the
# device container through run_device.sh (mode `cell` of the container-side
# h1484_bias_card.sh driver), one process, from the build tree root. The cell
# itself:
#   * loads ggml_gemv_q4_0_bias_splp, ggml_gemv_q4_0_bias_splp_xp,
#     ggml_quantize_q8_1 and ggml_quantize_q8_1_pack_xp (attribution lines);
#   * bit-compares shipped vs xp on the 27B alpha gate shape (K=5120, N=48)
#     and two diagnostic shapes, checks the producer plane contract, and proves
#     the xp body reads the plane only (poisoned x_q/x_d);
#   * times kernel-only (shipped reader vs xp reader) and producer+consumer
#     chains interleaved (BIASXP_WARMUP=10, BIASXP_RUNS=30);
#   * prints `[H1484 BIAS SPLP XP CELL] summary ... bar2=PASS|FAIL result=...`
#     (bar 2: bit-exact, guard <= +1 %, claimed shape >= 3 % kernel-only win).
#
# Card etiquette (same as h1479 L3): takes /tmp/gaudi_card.lock on the card
# host with mkdir, refuses if the card is busy, drops the host page cache
# before the arm, reads the kernel reset count before and after, stops on the
# first fault or reset-count change, never removes a lock it did not create,
# never removes a running container.
#
# Outputs: run_logs/gaudi/device/h1484bias/ (cell log h1484bias_cell.<rev>.log
# and arms/cell.console.log), launch_cell.log.
set -u
cd "$(dirname "$0")/.." || exit 1
TREE_ARG="${1:-${H1484_BIAS_TREE:-build_gaudi_h1484_bias}}"
HOST="${H1484_HOST:-chraac@192.168.1.115}"
TAG="h1484bias"
OUT="run_logs/gaudi/device/${TAG}"
mkdir -p "$OUT/arms" || exit 1
LOG="$OUT/launch_cell.log"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

case "$TREE_ARG" in
    /*|[A-Za-z]:[\\/]*) TREE="$TREE_ARG" ;;
    *) TREE="$(cd "$TREE_ARG" 2>/dev/null && pwd)" ;;
esac
[ -n "$TREE" ] && [ -d "$TREE" ] || { echo "h1484 bias cell: build tree missing: $TREE_ARG" >&2; exit 1; }
TREE="${TREE%/}"
REV="$(head -n 1 "$TREE/build_rev.txt" 2>/dev/null | tr -d '\r\n')"
if [ -z "$REV" ]; then
    echo "h1484 bias cell: build_rev.txt empty in $TREE" >&2
    exit 1
fi

for f in "$TREE/test-gaudi-bias-splp-xp-card" \
         "$TREE/kernels/gemv_q4_0_bias_splp_xp_gaudi2.o" \
         "$TREE/kernels/gemv_q4_0_bias_splp_gaudi2.o" \
         "$TREE/kernels/quantize_q8_1_pack_xp_gaudi2.o" \
         "$TREE/kernels/quantize_q8_1_gaudi2.o" \
         docker-gaudi/h1484_bias_card.sh; do
    [ -f "$f" ] || { echo "h1484 bias cell: missing $f" >&2; exit 2; }
done

sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
resets() { sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" | tr -d '\r' | tail -1; }

cp docker-gaudi/h1484_bias_card.sh "$TREE/" || exit 2
chmod +x "$TREE/h1484_bias_card.sh"
drop_cache() {
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for base, dirs, files in os.walk(os.path.expanduser(\"~/gaudi-device\")):
    for f in files:
        p = os.path.join(base, f)
        try:
            fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError:
            pass
"' >/dev/null 2>&1
}

if [ "$(sshq 'test -e /tmp/gaudi_card.lock && echo held || echo free')" != "free" ]; then
    say "STOP: /tmp/gaudi_card.lock already held before start"; exit 3
fi
if [ "$(sshq 'docker ps -q | wc -l' | tr -d ' \r\n')" != "0" ]; then
    say "STOP: containers running on card host at start"; exit 3
fi
sshq 'mkdir /tmp/gaudi_card.lock' || { say "STOP: lock mkdir failed"; exit 3; }
cleanup() { sshq 'rmdir /tmp/gaudi_card.lock 2>/dev/null || true'; say "lock released by cleanup trap"; }
trap cleanup EXIT
say "LOCK TAKEN rev=$REV resets=$(resets) tree=$TREE"

why=$(sshq 'c=$(docker ps -q | wc -l); p=$(pgrep -x llama-bench; pgrep -x llama-cli; pgrep -x test-gaudi-bias-splp-xp-card); if [ "$c" != 0 ] || [ -n "$p" ]; then echo busy; else echo idle; fi')
[ "$why" = "idle" ] || { say "STOP: card not idle before cell ($why)"; exit 4; }
sshq 'test -f ~/gaudi-device/build_gaudi/h1484_bias_card.sh' || sshq 'rm -f ~/gaudi-device/.sync_hash'
drop_cache
r0=$(resets); t0=$(date +%s)
say "ARM_START cell resets_before=$r0"
rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- bash ./h1484_bias_card.sh cell "$TAG" cell \
    > "$OUT/arms/cell.console.log" 2>&1 || rc=$?
el=$(( $(date +%s) - t0 ))
r1=$(resets)
dlog="$OUT/h1484bias_cell.${REV}.log"
gate=$(grep -a '^  gate: ' "$dlog" 2>/dev/null | tail -1 | sed 's/^  gate: //')
summary=$(grep -a '\[H1484 BIAS SPLP XP CELL\] summary' "$dlog" 2>/dev/null | tail -1)
rows=$(grep -a '\[H1484 BIAS SPLP XP CELL\] shape=' "$dlog" 2>/dev/null | tr '\n' '|' | cut -c1-400)
say "ARM_END cell rc=$rc elapsed_s=$el resets=$r0->$r1 gate=${gate:-MISSING}"
[ -n "$summary" ] && say "CELL $summary"
[ -n "$rows" ] && say "ROWS $rows"
echo "ARM cell rc=$rc resets=$r0->$r1 gate=${gate:-MISSING}" >> "$OUT/summary_arms.txt"

ok=1
[ "$r0" = "$r1" ] || { say "STOP: reset count changed $r0 -> $r1"; ok=0; }
[ "$rc" = 0 ] || ok=0
[ "$gate" = "PASS" ] || ok=0
if [ "$ok" = 1 ]; then say "CELL GATE PASS"; else say "CELL GATE FAIL"; fi
[ "$ok" = 1 ]
