#!/bin/bash
# Outer local runner for h1496 Q4_0 per-op n-grid on current-dev code tree
# (build_gaudi_p3_sp8flag = dev b871e1d code). Holds /tmp/gaudi_card.lock with
# owner token and releases owner-checked. Reads reset baseline dynamically
# from journalctl (do NOT hardcode a count) and requires it unchanged.
set -u
LOCK=/tmp/gaudi_card.lock
HOST=chraac@192.168.1.115
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1496q4g_$$_$(date +%s)"
our=0
rel() { if [ "$our" = 1 ]; then ssh -o BatchMode=yes "$HOST" "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi" >/dev/null 2>&1; fi }
trap rel EXIT INT TERM

t0=$(date +%s)
while :; do
    if ! ssh -o BatchMode=yes "$HOST" "test -e $LOCK" 2>/dev/null; then
        busy=$(ssh -o BatchMode=yes "$HOST" "(docker ps --format '{{.Names}}' | grep -c 'gaudi-device' || true); (ps -eo comm | grep -cE '^(llama-|test-backend|gaudi-bringup)' || true)" 2>/dev/null | tr -d '\r' | tr '\n' ' ')
        set -- $busy
        if [ "${1:-1}" = 0 ] && [ "${2:-1}" = 0 ]; then
            if ssh -o BatchMode=yes "$HOST" "mkdir $LOCK 2>/dev/null && echo '$TOKEN' > $LOCK/owner"; then our=1; break; fi
        fi
    fi
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { echo "LOCK_TIMEOUT"; exit 5; }
    sleep 15
done

R0=$(ssh -o BatchMode=yes "$HOST" 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
echo "R0_RESETS=$R0"
cd "$ROOT" || exit 1
cp docker-gaudi/h1496_q4grid_arm.sh build_gaudi_p3_sp8flag/ || exit 1

./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$ROOT/build_gaudi_p3_sp8flag" \
    --remote-dir '~/gaudi-device-p3sp8flag' --env COMPOSE_PROJECT_NAME=gaudi-p3sp8flag --sync-check -- \
    bash ./h1496_q4grid_arm.sh grid > run_logs/gaudi/h1496_q4grid_arm_stdout.log 2>&1
GRC=$?
echo "GRID_RUN_DEVICE_RC=$GRC"
grep -E "GRID_DONE|RUN_DONE|FAULT_HIT|MISSING_ROW" run_logs/gaudi/h1496_q4grid_arm_stdout.log || true

REND=$(ssh -o BatchMode=yes "$HOST" 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"' | tr -d '\r')
echo "REND_RESETS=$REND"
# run_device.sh already fetched logs into run_logs/gaudi/device/h1496q4grid/; also place a summary copy at top of device/
if [ -s run_logs/gaudi/device/h1496q4grid/summary.tsv ]; then
    cp run_logs/gaudi/device/h1496q4grid/summary.tsv run_logs/gaudi/device/h1496q4grid_summary.tsv
fi
exit 0
