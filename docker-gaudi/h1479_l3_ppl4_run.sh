#!/bin/bash
# h1479 L3: off/on/off decode-exercising perplexity (-b 1 --chunks 4) after phase 12 releases the lock.
set -u
cd "$(dirname "$0")/.." || exit 1
HOST="chraac@192.168.1.115"
TREE=/h/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_h1479_l3_prof
TAG=h1479l3; REV=3455f8f9a2
OUT=run_logs/gaudi/device/h1479l3
LOG=$OUT/launch_ppl4.log
sshq() { ssh -o ConnectTimeout=15 -o BatchMode=yes "$HOST" "$@" 2>/dev/null; }
echo "[$(date -u +%FT%TZ)] waiting for phase 12 card lock to free" >> "$LOG"
waited=0
while [ "$(sshq 'test -e /tmp/gaudi_card.lock && echo held || echo free')" != "free" ]; do
    sleep 30; waited=$((waited+30))
    if [ "$waited" -ge 7200 ]; then echo "[$(date -u +%FT%TZ)] TIMEOUT waiting for lock (2h) -- not running" >> "$LOG"; exit 3; fi
done
if [ "$(sshq 'docker ps -q | wc -l' | tr -d ' \r\n')" != "0" ]; then
    echo "[$(date -u +%FT%TZ)] lock free but containers running -- not starting, will retry in 60s" >> "$LOG"
    sleep 60
fi
sshq 'mkdir /tmp/gaudi_card.lock 2>/dev/null' || { echo "[$(date -u +%FT%TZ)] lost lock race -- exiting" >> "$LOG"; exit 4; }
trap 'ssh -o BatchMode=yes '"$HOST"' "rmdir /tmp/gaudi_card.lock 2>/dev/null || true"' EXIT
cp docker-gaudi/h1479_l3_ppl.sh "$TREE/"
echo "[$(date -u +%FT%TZ)] LOCK TAKEN by L3 ppl4 runner" >> "$LOG"
# driver uses PPL_CHUNKS / PPL_BS and label; output files named h1479l3_<label>.<rev>.log
run_one() { # <label> <mode>
    local label=$1 mode=$2 r0 r1 rc=0
    ssh -o ConnectTimeout=180 -o BatchMode=yes "$HOST" 'python3 -c "
import os
for base, dirs, files in os.walk(os.path.expanduser(\"~/gaudi-device\")):
    for f in files:
        p = os.path.join(base, f)
        try:
            fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError: pass
"' >/dev/null 2>&1
    r0=$(sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" | tr -d '\r' | tail -1)
    echo "[$(date -u +%FT%TZ)] START $label resets=$r0" >> "$LOG"
    bash docker-gaudi/run_device.sh --host "$HOST" --sync-check --build-dir "$TREE" -- env PPL_CHUNKS=4 PPL_BS=1 bash ./h1479_l3_ppl.sh "$mode" "$TAG" "$label" > "$OUT/arms/${label}.console.log" 2>&1 || rc=$?
    r1=$(sshq "journalctl -k | tr -d '\r' | grep -c 'Successfully finished resetting' || true" | tr -d '\r' | tail -1)
    D=$OUT/h1479l3_${label}.${REV}.log
    echo "[$(date -u +%FT%TZ)] END $label rc=$rc resets=$r0->$r1 gate=$(grep -a '^  gate:' "$D" | tail -1) ppl=$(grep -a 'Final estimate' "$D" | tail -1)" >> "$LOG"
    if [ "$r0" != "$r1" ] || [ "$rc" != 0 ] || ! grep -aq '^  gate: PASS' "$D" 2>/dev/null; then
        echo "STOP: ppl4 arm $label failed" >> "$LOG"; exit 1
    fi
}
run_one ppl4_off1 off
run_one ppl4_on on
run_one ppl4_off2 off
echo "[$(date -u +%FT%TZ)] ALL PPL4 DONE (lock released by trap)" >> "$LOG"
