#!/bin/bash
# h1192: wait for the card to be exclusive, stage the probe into build_gaudi/
# (run_device does NOT ship docker-gaudi/ probes -- it only syncs build_gaudi/),
# then run h1192_probe.sh with all args.
# Exclusivity: no compute process in hl-smi AND `docker ps` empty. Load is
# printed for context only (peers share the host).
LABEL="${1:-x}"
HOST=chraac@192.168.1.115
free_now() {
    local R; R=$(ssh -o ConnectTimeout=10 "$HOST" \
        'docker ps -q | wc -l; hl-smi 2>/dev/null | sed -n "/Compute Processes:/,/^+====/p" | grep -cE "\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]"' \
        2>/dev/null | tr '\n' ' ')
    set -- $R
    [ "${1:-9}" = 0 ] && [ "${2:-9}" = 0 ]
}
i=0
while [ $i -lt 240 ]; do
    if free_now; then break; fi
    sleep 5; i=$((i+1))
done
if ! free_now; then
    echo "CARD_BUSY_GIVEUP after $((i*5))s: $(ssh -o ConnectTimeout=10 "$HOST" 'echo containers=$(docker ps -q|wc -l); cat /proc/loadavg' 2>&1 | tr '\n' ' ')"
    exit 3
fi
echo "CARD_FREE $(ssh -o ConnectTimeout=10 "$HOST" 'cat /proc/loadavg' 2>/dev/null) -> h1192 $*"
cd /h/code/cpp/ml/llama-cpp-qnn-builder || exit 2
cp -f docker-gaudi/h1192_probe.sh build_gaudi/h1192_probe.sh || { echo "stage probe failed"; exit 2; }
./docker-gaudi/run_device.sh --host "$HOST" -- bash h1192_probe.sh "$@" > "/tmp/h1192_${LABEL}.out" 2>&1
echo "RC_${LABEL}=$?"
echo "--- tail /tmp/h1192_${LABEL}.out ---"
tail -60 "/tmp/h1192_${LABEL}.out"
