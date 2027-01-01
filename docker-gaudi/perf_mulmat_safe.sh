#!/bin/bash
# perf_mulmat_safe.sh -- normal MUL_MAT perf without the NemoChonk 1-TPC 8-33 min cases.
# Safe across back-to-back runs: first polls until a REAL device smoke run passes
# (waits out ~40-60 s post-reset firmware reload windows), then runs filtered perf.
# Never kills compute processes (timeout on smoke uses TERM only, before compute).
set -u
cd /mnt/build_gaudi || exit 1
OUT="/mnt/run_logs/gaudi/mmsafe_default"
mkdir -p "$OUT" || exit 1
TAG="mulmat_safe"
LOG="$OUT/$TAG.log"

CLEAR=()
while IFS='=' read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)
ENV=("${CLEAR[@]}" LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk \
     GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 \
     GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_BATCH=1)

echo "=== perf_mulmat_safe preflight: waiting for real HL225 device readiness ==="
smoke_ok=0
chmod +x ./gaudi-bringup ./test-backend-ops 2>/dev/null || true
if [ -x ./gaudi-bringup ]; then
    for i in $(seq 1 36); do
        s_rc=0
        timeout 30 env "${ENV[@]}" ./gaudi-bringup smoke > "$OUT/preflight_smoke.out" 2>&1 || s_rc=$?
        if [ "$s_rc" = 0 ] && grep -aq "gaudi-bringup: smoke OK" "$OUT/preflight_smoke.out" && grep -aq "card: HL225" "$OUT/preflight_smoke.out"; then
            smoke_ok=1
            echo "preflight smoke PASS on attempt $i"
            break
        fi
        echo "preflight smoke attempt $i not ready (rc=$s_rc) — waiting 5 s for device/firmware"
        sleep 5
    done
fi
if [ "$smoke_ok" != 1 ]; then
    echo "PERF_MULMAT_SAFE FAIL preflight: HL225 device not ready after retries (do not run perf on a resetting device)"
    cat "$OUT/preflight_smoke.out" 2>/dev/null | tail -10
    exit 2
fi

CMD=(./test-backend-ops perf -b GAUDI0 -o MUL_MAT -p '^(?!.*n=(3072|1572864),).*$')
{
    echo "=== perf_mulmat_safe $(date -u +%FT%TZ) ==="
    md5sum ./test-backend-ops ./libggml-gaudi.so
    echo "build_rev=$(cat build_rev.txt)"
    printf 'cmd:'; printf ' %q' "${CMD[@]}"; echo
} > "$LOG"

# No timeout wrapper on perf on purpose: never SIGKILL/TERM mid-compute-CS.
rc=0
env "${ENV[@]}" bash -c 'o=$1; e=$2; shift 2; "$@" > "$o" 2> "$e"' _ "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" "${CMD[@]}" </dev/null || rc=$?
cat "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" >> "$LOG"

TIMED=$(grep -acE 'MUL_MAT\(.*\): +[0-9]+ runs -' "$LOG" || true)
NEMO=$(grep -acE 'MUL_MAT\(.*n=(3072|1572864),' "$LOG" || true)
FAULTS=$(grep -acE 'Compute error|MOCK launcher|page fault|tpc_hbw_rresp_err|PMMU|HMMU' "$LOG" || true)
ATTEST=$(grep -ac 'hlthunk launcher: card "HL225"' "$LOG" || true)
STATUS=$(grep -aE 'tests passed|backends passed|Backend GAUDI:' "$LOG" | sed -E 's/\x1b\[[0-9;]*m//g' | tr '\n' ' ' || true)
verdict=PASS
if [ "$rc" != 0 ] || [ "$TIMED" -lt 100 ] || [ "$NEMO" != 0 ] || [ "$FAULTS" != 0 ] || [ "$ATTEST" -lt 1 ]; then
    verdict=FAIL
fi
echo "PERF_MULMAT_SAFE verdict=$verdict bin_rc=$rc timed=$TIMED nemo=$NEMO faults=$FAULTS attest=$ATTEST status=[$STATUS]"
grep -aE "MUL_MAT\(.*\): +[0-9]+ runs -" "$LOG" | tail -3 | sed -E 's/\x1b\[[0-9;]*m//g' || true
[ "$verdict" = PASS ] && exit 0
exit 1
