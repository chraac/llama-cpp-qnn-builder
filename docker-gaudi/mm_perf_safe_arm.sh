#!/bin/bash
# mm_perf_safe_arm.sh -- container-side smoke or filtered MUL_MAT perf (no NemoChonk).
set -u
cd /mnt/build_gaudi || exit 1
MODE="${MMSAFE_M:?need mode}"
TAG="${MMSAFE_T:?need tag}"
RUN="${MMSAFE_R:-run}"
OUT="/mnt/run_logs/gaudi/mmsafe_${RUN}"
mkdir -p "$OUT" || exit 1
LOG="$OUT/$TAG.log"

CLEAR=()
while IFS='=' read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)
ENV=("${CLEAR[@]}" LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk \
     GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 \
     GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_BATCH=1)

if [ "$MODE" = smoke ]; then
    CMD=(./gaudi-bringup smoke)
else
    # Exclude NemoChonk hyper-connection shapes (n=3072 and n=3072*512=1572864);
    # keep every other MUL_MAT perf case (regex over tc->vars()).
    CMD=(./test-backend-ops perf -b GAUDI0 -o MUL_MAT -p '^(?!.*n=(3072|1572864),).*$')
fi

{
    echo "=== mmsafe arm tag=$TAG mode=$MODE @ $(date -u +%FT%TZ) ==="
    md5sum ./test-backend-ops ./gaudi-bringup ./libggml-gaudi.so
    echo "build_rev=$(cat build_rev.txt)"
    printf 'cmd:'; printf ' %q' "${CMD[@]}"; echo
} > "$LOG"

# Deliberately NO `timeout` wrapper: killing mid-compute-CS is what triggers HMMU teardown faults.
rc=0
env "${ENV[@]}" bash -c 'o=$1; e=$2; shift 2; "$@" > "$o" 2> "$e"' _ "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" "${CMD[@]}" </dev/null || rc=$?
cat "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" >> "$LOG"
echo "--- END $TAG rc=$rc ---" >> "$LOG"

FAULTS=$(grep -acE 'Compute error|MOCK launcher|\[PROF FAIL\]|page fault|device fault|tpc_hbw_rresp_err|completion STALLED|no usable device|exceeds LUT cache|PMMU|HMMU' "$LOG" || true)
TIMED_N=$(grep -acE 'MUL_MAT\(.*\): +[0-9]+ runs -' "$LOG" || true)
NEMO_N=$(grep -acE 'MUL_MAT\(.*n=(3072|1572864),' "$LOG" || true)
NOTSUP_N=$(grep -ac 'MUL_MAT(.*not supported' "$LOG" || true)
BAT_LINE=$(grep -aE 'tests passed|backends passed|Backend GAUDI:' "$LOG" | tail -3 | tr '\n' ' ' || true)
{
    echo "TAG=$TAG"
    echo "MODE=$MODE"
    echo "ARM_RC=$rc"
    echo "TBO_MD5=$(md5sum ./test-backend-ops | awk '{print $1}')"
    echo "LIB_MD5=$(md5sum ./libggml-gaudi.so | awk '{print $1}')"
    echo "BUILD_REV=$(cat build_rev.txt | tr -d '\r\n')"
    echo "FAULT_LINES=$FAULTS"
    echo "MOCK_LINES=$(grep -ac 'MOCK launcher' "$LOG" || true)"
    echo "HL225_ATTEST=$(grep -ac 'hlthunk launcher\|^card: HL225' "$LOG" || true)"
    echo "TIMED_MULMAT=$TIMED_N"
    echo "NEMO_ROWS=$NEMO_N"
    echo "NOT_SUPPORTED_ROWS=$NOTSUP_N"
    echo "SMOKE_OK=$(grep -ac 'gaudi-bringup: smoke OK' "$LOG" || true)"
    echo "STATUS_LINES=$BAT_LINE"
    echo "L10_FINAL=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g')"
} > "$OUT/$TAG.summary.txt"
exit 0
