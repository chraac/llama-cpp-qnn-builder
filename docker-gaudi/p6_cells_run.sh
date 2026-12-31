#!/bin/bash
# Phase 6 model-free Tier-1 cell window host runner (dev box). ONE card owner.
# Uses isolated remote dir ~/gaudi-device-phase6 and compose project gaudi-p6cells.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p6_base
RD='~/gaudi-device-phase6'
TAG=p6cells
OUT=run_logs/gaudi/device/p6_cells
mkdir -p "$OUT" || exit 1
LOG="$OUT/launch.log"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
resets() {
    local o; o=$(sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true") || { echo ERR; return; }
    o=$(printf '%s' "$o" | tr -d '\r' | tail -1)
    printf '%s' "${o:-ERR}"
}
busy_state() {
    local o; o=$(sshq 'test -e /tmp/gaudi_card.lock && printf "lock "; c=$(docker ps -q | wc -l); [ "$c" != 0 ] && printf "containers=%s " "$c"; p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); [ "$p" != 0 ] && printf "procs=%s" "$p"; true' 2>/dev/null) || { echo ssh_err; return; }
    o=$(printf '%s' "$o" | tr -d '\r')
    printf '%s' "$o"
}

for f in "$TREE/test-gaudi-gdn-vplane-card" "$TREE/test-gaudi-q8-pack-xp-card" "$TREE/test-gaudi-copy-packed-card" \
         run_logs/gaudi/device/h1488_cmake/gated_delta_net_f32_gaudi2.o \
         run_logs/gaudi/device/h1489_cmake/quantize_q8_1_pack_xp_gaudi2.o \
         run_logs/gaudi/device/h1490_cmake/copy_packed_f32_sqz0probe_gaudi2.o; do
    [ -f "$f" ] || { say "MISSING $f"; exit 2; }
done

# Stage candidate .o files on remote under our isolated run_logs (outside build_gaudi sync).
sshq "mkdir -p ~/gaudi-device-phase6/run_logs/_p6_assets/cand"
for pair in \
    "run_logs/gaudi/device/h1488_cmake/gated_delta_net_f32_gaudi2.o" \
    "run_logs/gaudi/device/h1489_cmake/quantize_q8_1_pack_xp_gaudi2.o" \
    "run_logs/gaudi/device/h1490_cmake/copy_packed_f32_sqz0probe_gaudi2.o"; do
    scp -o ConnectTimeout=15 -o BatchMode=yes "$pair" "$HOST:gaudi-device-phase6/run_logs/_p6_assets/cand/" >/dev/null || { say "scp failed $pair"; exit 2; }
done

cp docker-gaudi/p6_cells_card.sh "$TREE/p6_cells_card.sh" || exit 2
chmod +x "$TREE/p6_cells_card.sh"
printf 'e2f8eb0d36\n' > "$TREE/build_rev.txt"

# 3 consecutive idle polls 15 s apart
okp=0; waited=0
while [ "$okp" -lt 3 ]; do
    b=$(busy_state)
    if [ -z "$b" ]; then okp=$((okp+1)); else okp=0; say "card busy ($b) waiting..."; fi
    [ "$okp" -lt 3 ] && sleep 15
    waited=$((waited+15))
    if [ "$waited" -ge 1800 ]; then say "TIMEOUT waiting for card free"; exit 3; fi
done

TOKEN="p6cells-$(date +%s)-$$"
if [ "$(sshq "mkdir /tmp/gaudi_card.lock 2>/dev/null && echo $TOKEN > /tmp/gaudi_card.lock/owner && echo got || echo held")" != "got" ]; then
    say "STOP: lock acquire failed"; exit 4
fi
cleanup() {
    sshq "o=\$(cat /tmp/gaudi_card.lock/owner 2>/dev/null || true); if [ \"\$o\" = '$TOKEN' ]; then rm -f /tmp/gaudi_card.lock/owner && rmdir /tmp/gaudi_card.lock; fi; test -e /tmp/gaudi_card.lock || echo lock_absent" | tr -d '\r' | tail -1 | sed 's/^/lock cleanup: /' | tee -a "$LOG"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# recheck immediately after acquiring (ignore our own lock)
b2=$(sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); echo "c=$c p=$p"' | tr -d '\r')
say "LOCK TAKEN token=$TOKEN postcheck $b2"
[ "$b2" = "c=0 p=0" ] || { say "STOP: raced after mkdir ($b2)"; exit 4; }

r0=$(resets)
[ "$r0" != "ERR" ] && [ -n "$r0" ] || { say "STOP: could not read resets"; exit 4; }
t0=$(date +%s)
say "WINDOW_START resets_before=$r0"
rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir '~/gaudi-device-phase6' \
    --sync-check --build-dir "$TREE" \
    --env COMPOSE_PROJECT_NAME=gaudi-p6cells \
    -- bash ./p6_cells_card.sh "$TAG" > "$OUT/console.log" 2>&1 || rc=$?
el=$(( $(date +%s) - t0 ))
r1=$(resets)
say "WINDOW_END proc_rc=$rc elapsed_s=$el resets=$r0->$r1"
if [ "$r0" != "$r1" ]; then say "STOP: reset count changed $r0 -> $r1"; exit 4; fi

# run_device.sh fetches remote run_logs/gaudi/ into local run_logs/gaudi/device/
if [ -f "run_logs/gaudi/device/$TAG/summary.txt" ]; then
    cp "run_logs/gaudi/device/$TAG/summary.txt" "$OUT/summary_copy.txt"
    cat "run_logs/gaudi/device/$TAG/summary.txt"
elif [ -f "$OUT/summary_copy.txt" ]; then
    cat "$OUT/summary_copy.txt"
else
    say "SUMMARY MISSING locally — pulling directly via tar"
    sshq "tar -C ~/gaudi-device-phase6/run_logs/gaudi -cf - p6cells" | tar -C "$OUT" -xf - && cat "$OUT/p6cells/summary.txt"
fi
