#!/bin/bash
# h1199: one-slot run for route A (decode-gated conv cluster claim).
# Waits for card exclusivity (no compute process in hl-smi AND `docker ps`
# empty), stages the probe into build_gaudi/ (run_device ships only
# build_gaudi/ plus three docker-gaudi files), runs ONE device invocation
# (2 text cells + 4 bench runs = 6 27B loads), then health + fault protocol.
HOST=chraac@192.168.1.115
cd /h/code/cpp/ml/llama-cpp-qnn-builder || exit 2

health() {
    ssh -o ConnectTimeout=12 "$HOST" '
        c=$(docker ps -q | wc -l)
        p=$(hl-smi 2>/dev/null | sed -n "/Compute Processes:/,/^+====/p" | grep -cE "\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]")
        m=$(hl-smi 2>/dev/null | grep -oE "[0-9]+MiB / +[0-9]+MiB" | head -1)
        j=$(hl-smi 2>/dev/null | grep -cE "In reset|NOT usable|N/A *//")
        t=$(hl-smi 2>/dev/null | grep -oE "[0-9]+C" | head -1)
        echo "containers=$c compute=$p mem=[$m] temp=$t bad=$j"' 2>&1 | tr '\n' ' '
}
free_now() {
    local R; R=$(ssh -o ConnectTimeout=10 "$HOST" \
        'docker ps -q | wc -l; hl-smi 2>/dev/null | sed -n "/Compute Processes:/,/^+====/p" | grep -cE "\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]"' \
        2>/dev/null | tr '\n' ' ')
    set -- $R
    [ "${1:-9}" = 0 ] && [ "${2:-9}" = 0 ]
}
jmark() { ssh -o ConnectTimeout=12 "$HOST" "date '+%Y-%m-%d %H:%M:%S'" 2>/dev/null; }
faults_since() {
    ssh -o ConnectTimeout=12 "$HOST" "journalctl -k --since '$1' --no-pager 2>/dev/null \
        | grep -aiE 'habanalabs|PAGE_FAULT|hard reset|Performing reset|Successfully finished resetting|tpc_hbw|not completed|NOT usable|fatal|rresp' | tail -25" 2>&1
}
wait_recover() {
    local i=0
    while [ $i -lt 45 ]; do
        local h; h=$(health)
        local m; m=$(echo "$h" | grep -oE "mem=\[[0-9]+MiB" | grep -oE "[0-9]+")
        local bad; bad=$(echo "$h" | grep -oE "bad=[0-9]+" | grep -oE "[0-9]+")
        local t; t=$(echo "$h" | grep -oE "temp=[0-9]+C")
        if [ -n "$t" ] && [ "${bad:-9}" = 0 ] && [ -n "$m" ] && [ "$m" -lt 2048 ]; then
            echo "RECOVERED after $((i*4))s: $h"; return 0
        fi
        sleep 4; i=$((i+1))
    done
    echo "RECOVER_TIMEOUT after $((i*4))s: $(health)"; return 1
}

i=0
while [ $i -lt 240 ]; do
    if free_now; then break; fi
    sleep 5; i=$((i+1))
done
if ! free_now; then
    echo "CARD_BUSY_GIVEUP after $((i*5))s: $(health)"
    exit 3
fi

echo "########## h1199 ONE-SLOT RUN (route A: decode-gated conv cluster) ##########"
echo "PRE  $(health)"
T0=$(jmark)
echo "t0=$T0"

cp -f docker-gaudi/h1199_probe.sh build_gaudi/h1199_probe.sh || { echo "STAGE_FAIL"; exit 2; }
./docker-gaudi/run_device.sh --host "$HOST" -- bash h1199_probe.sh > /tmp/h1199_all.out 2>&1
RC=$?
echo "RUN_RC=$RC"
echo "--- run_device tail ---"; tail -60 /tmp/h1199_all.out

echo "--- H1199 SUMMARY ---"
grep -aE 'TEXT_SHA_|TEXT_MATCH_|bench rows|ARM_DONE_|H1199_COMPLETE|split census|conv-cluster op backends|\[OFF-|\[ON-|\[off1\]|\[on1\]|\[on2\]|\[off2\]|ERRDUMP|SIG\b' /tmp/h1199_all.out | sed 's/^/  SUM /'

echo "POST $(health)"
echo "--- kernel log since $T0 ---"
KLOG=$(faults_since "$T0")
if [ -n "$KLOG" ]; then echo "$KLOG" | sed 's/^/  KLOG /'; else echo "  KLOG (clean)"; fi

if echo "$KLOG" | grep -qiE 'PAGE_FAULT|hard reset|Performing reset|NOT usable|fatal' \
   || grep -qaE 'FAULT_SIG|PAGE_FAULT|ggml_abort' /tmp/h1199_all.out; then
    echo "VERDICT_H1199=FAULT"
    echo "waiting for auto-reset / recovery..."
    wait_recover
    echo "POST_RECOVER $(health)"
else
    if [ "$RC" -eq 0 ] && grep -qa "H1199_COMPLETE" /tmp/h1199_all.out; then
        echo "VERDICT_H1199=COMPLETE"
    else
        echo "VERDICT_H1199=ABORTED_RC${RC}"
    fi
fi
echo "########## h1199 END ##########"
