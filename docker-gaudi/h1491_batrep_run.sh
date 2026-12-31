#!/bin/bash
set -u
LOCK=/tmp/gaudi_card.lock
HOST=chraac@192.168.1.115
ROOT=/h/code/cpp/ml/llama-cpp-qnn-builder
TOKEN="h1491batrep_$$_$(date +%s)"
our=0
rel() { if [ "$our" = 1 ]; then ssh -o BatchMode=yes "$HOST" "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi" >/dev/null 2>&1; fi }
trap rel EXIT INT TERM
t0=$(date +%s)
while :; do
    if ! ssh -o BatchMode=yes "$HOST" "test -e $LOCK" 2>/dev/null; then
        busy=$(ssh -o BatchMode=yes "$HOST" "(docker ps --format '{{.Names}}' | grep -c 'gaudi-device' || true); (ps -eo comm | grep -cE '^(llama-|test-backend|gaudi-bringup)' || true)" 2>/dev/null | tr -d '\r' | tr '\n' ' ')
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
cd "$ROOT" || exit 1
R0=$(ssh -o BatchMode=yes "$HOST" 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"')
echo "RESETS_R0=$R0"
i=0
for role in ctrl cand ctrl cand ctrl cand; do
    i=$((i+1))
    if [ "$role" = ctrl ]; then tree=build_gaudi_p3_ctrl; rem='~/gaudi-device-p3fctrl'; proj=gaudi-p3fctrl; else tree=build_gaudi_p3_cand; rem='~/gaudi-device-p3fcand'; proj=gaudi-p3fcand; fi
    tag="batrep_${role}_r${i}"
    echo "=== BREP_START tag=$tag tree=$tree ==="
    ./docker-gaudi/run_device.sh --host "$HOST" --build-dir "$ROOT/$tree" \
        --remote-dir "$rem" --env COMPOSE_PROJECT_NAME=$proj --sync-check -- \
        env H1491_BAT_TAG="$tag" bash ./h1491_batrep_arm.sh
    echo "BREP_RUN_RC=$? tag=$tag"
    R=$(ssh -o BatchMode=yes "$HOST" 'journalctl -k -b --no-pager | grep -c "Successfully finished resetting"')
    if [ "$R" != "$R0" ]; then echo "STOP reset count changed $R0 -> $R"; exit 4; fi
done
ssh -o BatchMode=yes "$HOST" "if [ -f $LOCK/owner ] && [ \"\$(cat $LOCK/owner)\" = '$TOKEN' ]; then rm -rf $LOCK; fi"
our=0
echo "BREP_DONE resets=$R0 lock=free"
exit 0
