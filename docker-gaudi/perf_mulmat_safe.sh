#!/bin/bash
# perf_mulmat_safe.sh -- multi-op Gaudi perf sweep without the 8-33 min NemoChonk n=1572864 cases.
# Default ops: ADD, MUL_MAT, FLASH_ATTN_EXT, GATED_DELTA_NET, GATED_LINEAR_ATTN
# Default filter (-p): ^(?!.*n=1572864,).*$  (excludes biggest n=3072*512; keeps all normal
# MUL_MAT + the 3 fast n=3072 rows and all other ops' vars).
# Optional overrides: $1 = -p regex, $2 = comma-separated -o op list.
# Safe across back-to-back runs: waits for real HL225 smoke before starting compute.
# Never kills compute processes (no timeout on perf; smoke uses TERM only before compute).
set -u
cd /mnt/build_gaudi || exit 1
OUT="/mnt/run_logs/gaudi/mmsafe_default"
mkdir -p "$OUT" || exit 1
TAG="ops_perf_safe"
LOG="$OUT/$TAG.log"
SUM="$OUT/${TAG}_summary.txt"

FILTER="${1:-^(?!.*n=1572864,).*$}"
OPS="${2:-ADD,MUL_MAT,FLASH_ATTN_EXT,GATED_DELTA_NET,GATED_LINEAR_ATTN}"

CLEAR=()
while IFS='=' read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)
ENV=("${CLEAR[@]}" LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk \
     GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 \
     GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_BATCH=1)

echo "=== ops_perf_safe preflight: waiting for real HL225 device readiness ==="
chmod +x ./gaudi-bringup ./test-backend-ops 2>/dev/null || true
smoke_ok=0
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
    echo "OPS_PERF_SAFE verdict=FAIL preflight: HL225 device not ready (refusing to run perf on resetting device)"
    tail -10 "$OUT/preflight_smoke.out" 2>/dev/null || true
    exit 2
fi

CMD=(./test-backend-ops perf -b GAUDI0 -o "$OPS" -p "$FILTER")
{
    echo "=== ops_perf_safe $(date -u +%FT%TZ) ==="
    md5sum ./test-backend-ops ./libggml-gaudi.so
    echo "build_rev=$(cat build_rev.txt)"
    printf 'cmd:'; printf ' %q' "${CMD[@]}"; echo
} > "$LOG"

# No timeout wrapper on perf: never SIGKILL/TERM mid-compute-CS.
rc=0
env "${ENV[@]}" bash -c 'o=$1; e=$2; shift 2; "$@" > "$o" 2> "$e"' _ "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" "${CMD[@]}" </dev/null || rc=$?
cat "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" >> "$LOG"

TIMED=$(grep -acE '^[[:space:]]*[A-Z_]+\(.*\): +[0-9]+ runs -' "$LOG" || true)
BIG_N=$(grep -acE '^[[:space:]]*MUL_MAT\(.*n=1572864,' "$LOG" || true)
ALLOCF=$(grep -ac 'alloc failed\|failed to allocate tensors' "$LOG" || true)
FAULTS=$(grep -acE 'Compute error|MOCK launcher|page fault|tpc_hbw_rresp_err|PMMU|HMMU' "$LOG" || true)
ATTEST=$(grep -ac 'hlthunk launcher: card "HL225"' "$LOG" || true)

verdict=PASS
if [ "$rc" != 0 ] || [ "$TIMED" -lt 100 ] || [ "$BIG_N" != 0 ] || [ "$ALLOCF" != 0 ] || [ "$FAULTS" != 0 ] || [ "$ATTEST" -lt 1 ]; then
    verdict=FAIL
fi

{
    echo "verdict=$verdict bin_rc=$rc filter=$FILTER ops=$OPS timed_total=$TIMED big_n_rows=$BIG_N alloc_fail_lines=$ALLOCF faults=$FAULTS attest=$ATTEST"
    for op in ADD MUL_MAT FLASH_ATTN_EXT GATED_DELTA_NET GATED_LINEAR_ATTN; do
        t=$(grep -acE "^[[:space:]]*${op}\(.*\): +[0-9]+ runs -" "$LOG" || true)
        ns=$(grep -acE "^[[:space:]]*${op}\(.*not supported" "$LOG" || true)
        echo "OP $op timed=$t not_supported=$ns"
    done
} | tee "$SUM"

[ "$verdict" = PASS ] && exit 0
exit 1
