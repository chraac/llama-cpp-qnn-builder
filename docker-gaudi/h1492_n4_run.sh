#!/bin/bash
set -u
LOCK=/tmp/gaudi_card.lock
HOST=chraac@192.168.1.115
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1492n4_$$_$(date +%s)"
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
cd "$ROOT" || exit 1
cp docker-gaudi/h1492_gridn_arm.sh docker-gaudi/h1492_pp456_arm.sh build_gaudi_p3_sp8flag/ || exit 1
echo "STAGE grid start"
./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$ROOT/build_gaudi_p3_sp8flag" \
    --remote-dir '~/gaudi-device-p3sp8flag' --env COMPOSE_PROJECT_NAME=gaudi-p3sp8flag --sync-check -- \
    bash ./h1492_gridn_arm.sh grid
echo "GRID_RUN_DEVICE_RC=$?"
echo "STAGE pp456 start"
./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$ROOT/build_gaudi_p3_sp8flag" \
    --remote-dir '~/gaudi-device-p3sp8flag' --env COMPOSE_PROJECT_NAME=gaudi-p3sp8flag --sync-check -- \
    bash ./h1492_pp456_arm.sh
echo "PP456_RUN_DEVICE_RC=$?"
exit 0
