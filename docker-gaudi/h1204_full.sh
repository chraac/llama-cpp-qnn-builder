#!/bin/bash
# h1204 items 2+3 in ONE slot: run the flagless A/B (item 2), and only if it
# passes (decode >= +2 %, pp512 within -2 %, text REF both arms) run the full
# gate (item 3). A failed A/B stops before the expensive gate -- the flips are
# not worth gating if the A/B already shows the gate did not hold prefill.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1204_full: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1

echo "===================== H1204 FULL (item 2 A/B then item 3 gate) ====================="
echo "rev=$(cat build_rev.txt 2>/dev/null || echo unknown)  $(date +%H:%M:%S)"

bash h1204_ab.sh > /tmp/h1204_ab_stdout 2>&1; ABRC=$?
cat /tmp/h1204_ab_stdout

ab_ok=1
grep -qaE 'DECODE PASS'  /tmp/h1204_ab_stdout || { echo "AB: decode did not pass"; ab_ok=0; }
grep -qaE 'PREFILL PASS' /tmp/h1204_ab_stdout || { echo "AB: prefill did not pass"; ab_ok=0; }
grep -qaE 'TEXT_MATCH=BOTH_REF PASS' /tmp/h1204_ab_stdout || { echo "AB: text not both-ref"; ab_ok=0; }
grep -qaE '!! ' /tmp/h1204_ab_stdout && { echo "AB: a !! row fired"; ab_ok=0; }

if [ "$ab_ok" -eq 1 ]; then
    echo "===================== AB PASS (rc=$ABRC) -> ITEM 3 GATE ====================="
    bash h1204_gate.sh all > /tmp/h1204_gate_stdout 2>&1; GRC=$?
    cat /tmp/h1204_gate_stdout
    echo "GATE_RC=$GRC"
else
    echo "===================== AB FAIL (rc=$ABRC) -> SKIP GATE (record + revert) ====================="
    exit 1
fi
echo "H1204_FULL_COMPLETE"
