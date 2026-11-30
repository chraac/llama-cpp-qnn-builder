#!/bin/bash
# h1188: wait for the card to be exclusive (load(1m)<1.30 AND 0 containers),
# re-verify, then immediately run h1188_probe.sh <PAIR>. One card run.
PAIR="${1:?pair}"
HOST=chraac@192.168.1.115
free_now() {
    local R; R=$(ssh "$HOST" 'cut -d" " -f1 /proc/loadavg; docker ps -q | wc -l' 2>/dev/null | tr '\n' ' ')
    set -- $R
    awk -v a="${1:-9}" -v c="${2:-9}" 'BEGIN{exit !(a<1.30 && c==0)}'
}
i=0
while [ $i -lt 240 ]; do
    if free_now; then break; fi
    sleep 5; i=$((i+1))
done
if ! free_now; then
    echo "CARD_BUSY_GIVEUP after $((i*5))s: $(ssh "$HOST" 'cat /proc/loadavg; docker ps -q|wc -l' 2>&1 | tr '\n' ' ')"
    exit 3
fi
echo "CARD_FREE $(ssh "$HOST" 'cat /proc/loadavg' 2>/dev/null) -> running pair $PAIR"
cd /h/code/cpp/ml/llama-cpp-qnn-builder || exit 2
./docker-gaudi/run_device.sh --host "$HOST" -- bash h1188_probe.sh "$PAIR" > "/tmp/h1188_pair${PAIR}.out" 2>&1
echo "RC_${PAIR}=$?"
