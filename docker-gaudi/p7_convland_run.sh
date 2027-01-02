#!/bin/bash
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE="${P7_TREE:?set P7_TREE to the landed clean release tree}"
TAG="${P7_TAG:-p7convland}"
OUT="${P7_OUT:-run_logs/gaudi/device/p7_convland}"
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

[ -f "$TREE/llama-bench" ] && [ -f "$TREE/llama-perplexity" ] || { say "missing binaries in $TREE"; exit 2; }
sed -i 's/\r$//' docker-gaudi/p7_convland_card.sh
cp docker-gaudi/p7_convland_card.sh "$TREE/p7_convland_card.sh"
grep -q $'\r' "$TREE/p7_convland_card.sh" && { say "CRLF in staged card script"; exit 2; }
chmod +x "$TREE/p7_convland_card.sh" "$TREE/llama-bench" "$TREE/llama-perplexity"
[ -f "$TREE/build_rev.txt" ] || { say "missing build_rev.txt in $TREE"; exit 2; }
[ "$(md5sum "$TREE/libggml-gaudi.so" | cut -d' ' -f1)" = "$(md5sum "$TREE/libggml-gaudi.so.1" | cut -d' ' -f1)" ] || { say "so/.so.1 md5 mismatch"; exit 2; }
[ "$(md5sum "$TREE/libggml-gaudi.so" | cut -d' ' -f1)" = "$(md5sum "$TREE/libggml-gaudi.so.1.3.0" | cut -d' ' -f1)" ] || { say "so/.so.1.3.0 md5 mismatch"; exit 2; }

okp=0; waited=0
while [ "$okp" -lt 3 ]; do
    b=$(busy_state)
    if [ -z "$b" ]; then okp=$((okp+1)); else okp=0; say "card busy ($b) waiting..."; fi
    [ "$okp" -lt 3 ] && sleep 15
    waited=$((waited+15))
    [ "$waited" -ge 1800 ] && { say "TIMEOUT waiting for card"; exit 3; }
done

say "staging cpu8.bin from WSL to card host scratch..."
sshq 'mkdir -p ~/gaudi-device-phase6/run_logs/l1cpu_scratch && rm -f ~/gaudi-device-phase6/run_logs/l1cpu_scratch/cpu8.bin'
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' wsl bash -c 'cat "$HOME/l1_cpu_ref/cpu8.bin"' | ssh -o BatchMode=yes "$HOST" 'cat > ~/gaudi-device-phase6/run_logs/l1cpu_scratch/cpu8.bin' || { say "stream failed"; sshq 'rm -rf ~/gaudi-device-phase6/run_logs/l1cpu_scratch'; exit 3; }
W_SZ=$(MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' wsl bash -c 'stat -c %s "$HOME/l1_cpu_ref/cpu8.bin"' | tr -d '\r')
R_SZ=$(sshq 'stat -c %s ~/gaudi-device-phase6/run_logs/l1cpu_scratch/cpu8.bin 2>/dev/null || echo 0' | tr -d '\r')
say "cpu8.bin bytes local_wsl=$W_SZ remote=$R_SZ"
[ -n "$W_SZ" ] && [ "$W_SZ" = "$R_SZ" ] && [ "$W_SZ" = "1013178324" ] || { sshq 'rm -rf ~/gaudi-device-phase6/run_logs/l1cpu_scratch'; exit 3; }

TOKEN="${TAG}-$(date +%s)-$$"
[ "$(sshq "mkdir /tmp/gaudi_card.lock 2>/dev/null && echo $TOKEN > /tmp/gaudi_card.lock/owner && echo got || echo held")" = "got" ] || { say "STOP lock held"; sshq 'rm -rf ~/gaudi-device-phase6/run_logs/l1cpu_scratch'; exit 4; }
release_lock() {
    sshq "o=\$(cat /tmp/gaudi_card.lock/owner 2>/dev/null || true); if [ \"\$o\" = '$TOKEN' ]; then rm -f /tmp/gaudi_card.lock/owner && rmdir /tmp/gaudi_card.lock; fi; test -e /tmp/gaudi_card.lock && echo lock_still_held || echo lock_absent" | tr -d '\r' | tail -1
}
trap 'release_lock >/dev/null 2>&1 || true; sshq "rm -rf ~/gaudi-device-phase6/run_logs/l1cpu_scratch" >/dev/null 2>&1 || true' EXIT

b2=$(sshq 'c=$(docker ps -q | wc -l); p=$(ps -eo comm= | grep -cE "^(test-backend|llama-|gaudi-bringup)" || true); echo "c=$c p=$p"' | tr -d '\r')
r0=$(resets)
say "WINDOW_START r0=$r0 postcheck=$b2 token=$TOKEN"
[ "$b2" = "c=0 p=0" ] || { say "STOP raced ($b2)"; exit 4; }
rc=0
bash docker-gaudi/run_device.sh --host "$HOST" --remote-dir '~/gaudi-device-phase6' \
    --sync-check --build-dir "$TREE" --env COMPOSE_PROJECT_NAME=gaudi-p6cells \
    -- bash "./p7_convland_card.sh" "$TAG" > "$OUT/console.log" 2>&1 || rc=$?
r1=$(resets)
rm -rf "$OUT/raw"; mkdir -p "$OUT/raw"
sshq "tar -C ~/gaudi-device-phase6/run_logs/gaudi/$TAG -cf - . 2>/dev/null" | tar -C "$OUT/raw" -xf - 2>/dev/null || true
sshq 'rm -rf ~/gaudi-device-phase6/run_logs/l1cpu_scratch' || true

rl=$(release_lock); say "LOCK_RELEASED result=$rl"; trap - EXIT
sleep 2; st=$(busy_state)
say "WINDOW_END proc_rc=$rc r0=$r0 r1=$r1 post_release_busy='${st:-free}'"
[ "$r0" != "ERR" ] && [ "$r0" = "$r1" ] || { say "STOP resets changed"; exit 4; }
[ -f "$OUT/raw/summary.txt" ] || { say "STOP no summary"; exit 5; }
cat "$OUT/raw/summary.txt"
python -I docker-gaudi/tools/p7_convland_analyze.py --raw "$OUT/raw" --out "$OUT" | tee -a "$LOG"
exit ${PIPESTATUS[0]}
