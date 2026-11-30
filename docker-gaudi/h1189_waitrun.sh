#!/bin/bash
# h1189: wait for the card to be exclusive, then run h1189_probe.sh <ARM>.
# Exclusivity is the PRIMARY signals per the plan: no compute process in hl-smi
# AND `docker ps` empty. Load(1m) is secondary (the host idles at 0.65-1.17 and
# peers share it) - printed for context, not gated.
ARM="${1:?arm}"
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
echo "CARD_FREE $(ssh -o ConnectTimeout=10 "$HOST" 'cat /proc/loadavg' 2>/dev/null) -> arm $ARM"
cd /h/code/cpp/ml/llama-cpp-qnn-builder || exit 2
./docker-gaudi/run_device.sh --host "$HOST" -- bash h1189_probe.sh "$ARM" > "/tmp/h1189_arm${ARM}.out" 2>&1
echo "RC_${ARM}=$?"
