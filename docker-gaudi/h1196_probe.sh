#!/bin/bash
# h1196 -- numerical exactness + flake census of the three claimed unaries
# (SILU / SIGMOID / SOFTPLUS).
#
# Load budget: THREE process loads total (one per repeat), each invocation
# driving all three ops through test-backend-ops' CPU comparator. That yields
# each op THREE measured runs (one per repeat) while staying inside the plan's
# "<= 6 loads" budget.
#
# GGML_GAUDI_CLAIM_EXTRA=1  -> the backend claims SILU/SIGMOID/SOFTPLUS, so the
#                              comparator actually exercises the device bodies
#                              (otherwise every case is "not supported [GAUDI0]"
#                              and the test is CPU-vs-CPU). The other two ops are
#                              left ON (no GGML_GAUDI_CLAIM_<op>=0 knobs).
# GGML_TEST_PRINT_ERR=1     -> the callback prints "[ERRDBG] <nmse> <vars>" for
#                              EVERY case, including ones that pass, so a
#                              passing-but-off-ref body still yields a number.
#
# Output protocol: per run, the ERRDBG lines and the "  OP(params): OK|FAIL"
# verdict lines are re-emitted in original order (so each error pairs with the
# case printed right after it), plus a fail/determinism scan and the summary.
# Full raw logs are copied into $RUN_LOG_PATH/gaudi/ and fetched.
# test-backend-ops also runs a 4x backend-vs-itself check (determinism); a racy
# body would print "not deterministic" there and be caught without a cross-run
# flip.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1196: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
rev=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT=/tmp/h1196
mkdir -p "$OUT"
strip() { sed -E 's/\x1b\[[0-9;]*m//g'; }

echo "===================== H1196 UNARY EXACTNESS ====================="
echo "rev=$rev  $(date +%H:%M:%S)  $(grep MemAvailable /proc/meminfo)"
echo "bin: $(ls -l test-backend-ops | awk '{print $5" bytes  "$6" "$7" "$8}')"
echo "backend: GAUDI0   ops: SILU,SIGMOID,SOFTPLUS   3 repeats (3 loads total)"
echo "env: GGML_GAUDI_CLAIM_EXTRA=1  GGML_TEST_PRINT_ERR=1  (GGML_GAUDI_LAUNCH from driver)"

base="GGML_GAUDI_CLAIM_EXTRA=1 GGML_TEST_PRINT_ERR=1"
OPS="SILU,SIGMOID,SOFTPLUS"

for k in 1 2 3; do
    log="$OUT/all_run${k}.log"
    # shellcheck disable=SC2086
    env $base ./test-backend-ops -o "$OPS" -b GAUDI0 > "$log" 2>&1
    rc=$?
    echo "===== run ${k} rc=$rc bytes=$(wc -c < "$log") ====="
    echo "----- run ${k} per-case (ERRDBG nmse, then verdict line) -----"
    grep -aE '\[ERRDBG\]|^  [A-Z0-9_]+\(' "$log" | strip | sed 's/^/  /'
    echo "----- run ${k} fail/determinism -----"
    grep -aE 'ERR =|not deterministic|NaN |inf mismatch|compare failed' "$log" | strip | sed 's/^/  /'
    echo "----- run ${k} summary -----"
    grep -aE 'tests passed|backends passed|Failing tests' "$log" | strip | sed 's/^/  /'
    if [ -n "${RUN_LOG_PATH:-}" ] && mkdir -p "$RUN_LOG_PATH/gaudi" 2>/dev/null; then
        cp -f "$log" "$RUN_LOG_PATH/gaudi/h1196_all_run${k}.${rev}.log" \
            && echo "  SAVED=$RUN_LOG_PATH/gaudi/h1196_all_run${k}.${rev}.log"
    fi
done

echo "----- fault scan -----"
f=$(grep -ahE 'PAGE_FAULT|ioctl failed| res = -|ggml_abort|GGML_ASSERT|memory fault|not completed|Device or resource busy|Segmentation' "$OUT"/*.log | head -10)
if [ -n "$f" ]; then echo "$f" | sed 's/^/  /'; else echo "  (none)"; fi

echo "H1196_COMPLETE"
exit 0
