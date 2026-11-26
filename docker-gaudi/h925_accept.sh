#!/bin/bash
# h925: the CS<->CB acceptance run (safe arm). h842_repro.sh is copied here by hand:
# run_device.sh does not ship scripts from docker-gaudi/.
set -u
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt)"; OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
L="$OUT/h925_accept.$REV.log"; : > "$L"
[ -x ./h842_repro.sh ] || { echo "h842_repro.sh missing or not executable" | tee -a "$L"; exit 1; }
echo "  rev $REV  fixture: $(ls -l ./test-gaudi-mulmat-shipped 2>/dev/null | awk '{print $6,$7,$8}')" | tee -a "$L"
GGML_GAUDI_CS_TRACE=1 ./h842_repro.sh --expect-fixed > "$OUT/h925_repro.$REV.log" 2>&1
rc=$?
echo "repro rc=$rc" | tee -a "$L"
echo "--- cs-live (first 20) ---" | tee -a "$L"
grep -a "cs-live" "$OUT/h925_repro.$REV.log" | head -20 | tee -a "$L"
echo "--- assertions ---" | tee -a "$L"
grep -aE "ASSERT|PASS|FAIL|still in use|active CS|Going to reset|livecs" "$OUT/h925_repro.$REV.log" | tail -15 | tee -a "$L"
echo "[h925] done" | tee -a "$L"
