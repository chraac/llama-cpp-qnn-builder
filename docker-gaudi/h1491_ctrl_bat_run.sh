#!/bin/bash
set -u
LOCK=/tmp/gaudi_card.lock
HOST=chraac@192.168.1.115
TOKEN="h1491ctrlbat_$$_$(date +%s)"
our=0
rel() { if [ "$our" = 1 ]; then ssh -o BatchMode=yes "$HOST" "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi" >/dev/null 2>&1; fi }
trap rel EXIT INT TERM
t0=$(date +%s)
while :; do
    if ! ssh -o BatchMode=yes "$HOST" "test -e $LOCK" 2>/dev/null; then
        busy=$(ssh -o BatchMode=yes "$HOST" "(docker ps --format '{{.Names}}' | grep -c gaudi-device || true); (ps -eo comm | grep -cE '^(llama-|test-backend|gaudi-bringup)' || true)" 2>/dev/null | tr -d '\r' | tr '\n' ' ')
        set -- $busy
        if [ "${1:-1}" = 0 ] && [ "${2:-1}" = 0 ]; then
            if ssh -o BatchMode=yes "$HOST" "mkdir $LOCK 2>/dev/null && echo '$TOKEN' > $LOCK/owner"; then
                our=1; break
            fi
        fi
    fi
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { echo "LOCK_TIMEOUT"; exit 5; }
    sleep 15
done
cd h:/code/cpp/ml/llama-cpp-qnn-builder || exit 1
./docker-gaudi/run_device.sh --host "$HOST" --build-dir h:/code/cpp/ml/llama-cpp-qnn-builder/build_gaudi_p3_ctrl \
    --remote-dir '~/gaudi-device-p3fctrl' --env COMPOSE_PROJECT_NAME=gaudi-p3fctrl --sync-check -- \
    env H1491_BAT_TAG=battery_ctrl_once bash ./h1491_ctrl_bat_arm.sh
echo "RUN_DEVICE_RC=$?"
