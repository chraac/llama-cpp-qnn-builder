#!/bin/bash
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE="${P7_TREE:-/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_fused}"
TAG="${P7_TAG:-p7csuc}"
OUT="${P7_OUT:-run_logs/gaudi/device/p7_csu_gate_c}"
mkdir -p "$OUT" || exit 1
LOG="$OUT/launch.log"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
resets() {
    local o; o=$(sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true") || { echo ERR; return; }
    o=$(printf '%s' "$o" | tr -d '\r' | tail -1); printf '%s' "${o:-ERR}"
}
busy_state() {
    local o; o=$(sshq 'test -e /tmp/gaudi_card.lock && printf "lock "; c=$(docker ps -q | wc -l); [ "$c" != 0 ] && printf "containers=%s " "$c"; p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); [ "$p" != 0 ] && printf "procs=%s" "$p"; true') || { echo ssh_err; return; }
    o=$(printf '%s' "$o" | tr -d '\r'); printf '%s' "$o"
}
cp docker-gaudi/p7_csu_gate_c_card.sh "$TREE/p7_csu_gate_c_card.sh"
chmod +x "$TREE/p7_csu_gate_c_card.sh" "$TREE/test-gaudi-conv-fused"
printf 'ba6381802a\n' > "$TREE/build_rev.txt"

okp=0; waited=0
while [ "$okp" -lt 3 ]; do
    b=$(busy_state)
    if [ -z "$b" ]; then okp=$((okp+1)); else okp=0; say "card busy ($b) waiting..."; fi
    [ "$okp" -lt 3 ] && sleep 15
    waited=$((waited+15))
    [ "$waited" -ge 1800 ] && { say "TIMEOUT waiting for card"; exit 3; }
done
TOKEN="${TAG}-$(date +%s)-$$"
[ "$(sshq "mkdir /tmp/gaudi_card.lock 2>/dev/null && echo $TOKEN > /tmp/gaudi_card.lock/owner && echo got || echo held")" = "got" ] || { say "STOP lock held"; exit 4; }
release_lock() {
    sshq "o=\$(cat /tmp/gaudi_card.lock/owner 2>/dev/null || true); if [ \"\$o\" = '$TOKEN' ]; then rm -f /tmp/gaudi_card.lock/owner && rmdir /tmp/gaudi_card.lock; fi; test -e /tmp/gaudi_card.lock && echo lock_still_held || echo lock_absent" | tr -d '\r' | tail -1
}
trap 'release_lock >/dev/null 2>&1 || true' EXIT
b2=$(sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); echo "c=$c p=$p"' | tr -d '\r')
r0=$(resets)
say "WINDOW_START r0=$r0 postcheck=$b2 token=$TOKEN"
[ "$b2" = "c=0 p=0" ] || { say "STOP raced ($b2)"; exit 4; }
rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir '~/gaudi-device-phase6' \
    --sync-check --build-dir "$TREE" --env COMPOSE_PROJECT_NAME=gaudi-p6cells \
    -- bash "./p7_csu_gate_c_card.sh" "$TAG" > "$OUT/console.log" 2>&1 || rc=$?
r1=$(resets)
rm -rf "$OUT/raw"; mkdir -p "$OUT/raw"
sshq "tar -C ~/gaudi-device-phase6/run_logs/gaudi/$TAG -cf - . 2>/dev/null" | tar -C "$OUT/raw" -xf - 2>/dev/null || true
rl=$(release_lock); say "LOCK_RELEASED result=$rl"; trap - EXIT
sleep 2; st=$(busy_state)
say "WINDOW_END proc_rc=$rc r0=$r0 r1=$r1 post_release_busy='${st:-free}'"
cat "$OUT/raw/summary.txt" 2>/dev/null || true
[ "$r0" = "$r1" ] && grep -aq 'gate: HARNESS_OK' "$OUT/raw/summary.txt"
