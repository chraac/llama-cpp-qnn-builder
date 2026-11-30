#!/bin/bash
# h1191 host-side per-arm driver: one arm per run_device.sh invocation, with the
# fault protocol around it -- pre/post hl-smi (memory + compute processes),
# `docker ps`, and the kernel log for the arm's window; on a fault, wait for the
# driver's auto-reset (can't sudo hard_reset without a password) and prove the
# memory is back before the next arm. Stage the probe into build_gaudi/ first
# (run_device ships only build_gaudi/, not docker-gaudi/).
#
# usage: h1191_arm.sh <b|a|c|f|sbench|stext|dbench|dtext>
MODE="${1:?arm: b|a|c|f|sbench|stext|dbench|dtext}"
HOST=chraac@192.168.1.115
cd /h/code/cpp/ml/llama-cpp-qnn-builder || exit 2

health() {  # prints: containers=<n> compute=<n> mem=<MiB> temp state
    ssh -o ConnectTimeout=12 "$HOST" '
        c=$(docker ps -q | wc -l)
        p=$(hl-smi 2>/dev/null | sed -n "/Compute Processes:/,/^+====/p" | grep -cE "\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]")
        m=$(hl-smi 2>/dev/null | grep -oE "[0-9]+MiB / +[0-9]+MiB" | head -1)
        j=$(hl-smi 2>/dev/null | grep -cE "In reset|NOT usable|N/A *//")
        t=$(hl-smi 2>/dev/null | grep -oE "[0-9]+C" | head -1)
        echo "containers=$c compute=$p mem=[$m] temp=$t bad=$j"' 2>&1 | tr '\n' ' '
}

jmark() { ssh -o ConnectTimeout=12 "$HOST" "date '+%Y-%m-%d %H:%M:%S'" 2>/dev/null; }

faults_since() {  # journalctl -k since $1, grep fault signatures
    ssh -o ConnectTimeout=12 "$HOST" "journalctl -k --since '$1' --no-pager 2>/dev/null \
        | grep -aiE 'habanalabs|PAGE_FAULT|hard reset|Performing reset|Successfully finished resetting|tpc_hbw|not completed|NOT usable|fatal|rresp' | tail -25" 2>&1
}

wait_recover() {  # poll hl-smi until the device is operational and memory drained
    local i=0
    while [ $i -lt 45 ]; do
        local h; h=$(health)
        # operational: has a temperature and not flagged bad, memory below 2 GiB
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

echo "########## ARM $MODE ##########"
echo "PRE  $(health)"
T0=$(jmark)
echo "t0=$T0"

cp -f docker-gaudi/h1191_probe.sh build_gaudi/h1191_probe.sh || { echo "STAGE_FAIL"; exit 2; }
./docker-gaudi/run_device.sh --host "$HOST" -- bash h1191_probe.sh "$MODE" > "/tmp/h1191_arm${MODE}.out" 2>&1
RC=$?
echo "RUN_RC=$RC"
echo "--- run_device tail ---"; tail -40 "/tmp/h1191_arm${MODE}.out"

FAULT=$(grep -aE "submit_at_group|Device or resource busy|prepared pass submission failed|PAGE_FAULT|ioctl failed|res = -3" "/tmp/h1191_arm${MODE}.out" | head -8)
HASROW=$(grep -acE '\| *[0-9]+ *\|' "/tmp/h1191_arm${MODE}.out")
echo "HAS_BENCH_ROW=$HASROW"
if [ -n "$FAULT" ]; then echo "FAULT_SIG:"; echo "$FAULT" | sed 's/^/  /'; else echo "FAULT_SIG: (none)"; fi

echo "POST $(health)"
echo "--- kernel log since $T0 ---"
KLOG=$(faults_since "$T0")
if [ -n "$KLOG" ]; then echo "$KLOG" | sed 's/^/  KLOG /'; else echo "  KLOG (clean)"; fi

if [ -n "$FAULT" ] || echo "$KLOG" | grep -qiE 'PAGE_FAULT|hard reset|Performing reset|NOT usable|fatal'; then
    echo "VERDICT_$MODE=FAULT"
    echo "waiting for auto-reset / recovery..."
    wait_recover
    echo "POST_RECOVER $(health)"
else
    if [ "${HASROW:-0}" -gt 0 ]; then echo "VERDICT_$MODE=RAN"; else echo "VERDICT_$MODE=NO_ROW_NO_FAULT"; fi
fi
echo "########## ARM $MODE END ##########"
