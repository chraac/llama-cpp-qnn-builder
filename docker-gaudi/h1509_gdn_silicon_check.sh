#!/bin/bash
set -u
cd /mnt/build_gaudi || exit 1
OUT=/mnt/run_logs/gaudi/gdn_silicon
mkdir -p "$OUT" || exit 1
CLEAR=()
while IFS="=" read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)
ENV=("${CLEAR[@]}" LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk \
     GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 \
     GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_BATCH=1)
chmod +x ./gaudi-bringup 2>/dev/null || true
smoke_ok=0
for i in $(seq 1 12); do
    s_rc=0
    timeout 30 env "${ENV[@]}" ./gaudi-bringup smoke > "$OUT/smoke.log" 2>&1 || s_rc=$?
    if [ "$s_rc" = 0 ] && grep -aq "smoke OK" "$OUT/smoke.log" && grep -aq "card: HL225" "$OUT/smoke.log"; then
        smoke_ok=1; echo "PREFLIGHT smoke OK attempt $i"; break
    fi
    echo "preflight attempt $i not ready rc=$s_rc"; sleep 5
done
rc1=0; rc2=0
if [ "$smoke_ok" = 1 ]; then
    env "${ENV[@]}" ./gaudi-bringup gdn_probe > "$OUT/probe_default.log" 2>&1 || rc1=$?
    echo "probe_default rc=$rc1"
    cat "$OUT/probe_default.log" | tail -n 6
    env "${ENV[@]}" GAUDI_GDN_SV=128 GAUDI_GDN_HK=16 GAUDI_GDN_HQ=16 GAUDI_GDN_HV=48 ./gaudi-bringup gdn_probe > "$OUT/probe_27b.log" 2>&1 || rc2=$?
    echo "probe_27b rc=$rc2"
    cat "$OUT/probe_27b.log" | tail -n 6
fi
p1=$(grep -c "^\[GDN PASS\]" "$OUT/probe_default.log" 2>/dev/null || true)
p2=$(grep -c "^\[GDN PASS\]" "$OUT/probe_27b.log" 2>/dev/null || true)
f1=$(grep -c "\[GDN FAIL\]" "$OUT/probe_default.log" 2>/dev/null || true)
f2=$(grep -c "\[GDN FAIL\]" "$OUT/probe_27b.log" 2>/dev/null || true)
attest=$(grep -ahE "hlthunk launcher: card \"HL225\"|card: HL225" "$OUT"/*.log | wc -l)
mock=$(grep -ahc "MOCK launcher" "$OUT"/probe_*.log 2>/dev/null | awk '{s+=$1} END {print s+0}')
[ -n "$mock" ] || mock=0
verdict=PASS
if [ "$smoke_ok" != 1 ] || [ "$rc1" != 0 ] || [ "$rc2" != 0 ] || [ "$p1" != 1 ] || [ "$p2" != 1 ] || [ "$f1" != 0 ] || [ "$f2" != 0 ] || [ "$attest" -lt 1 ] || [ "$mock" != 0 ]; then
    verdict=FAIL
fi
echo "GDN_SILICON verdict=$verdict smoke_ok=$smoke_ok rc1=$rc1 pass1=$p1 fail_lines1=$f1 rc2=$rc2 pass2=$p2 fail_lines2=$f2 attest=$attest mock=$mock" | tee "$OUT/summary.txt"
[ "$verdict" = PASS ] && exit 0
exit 1
