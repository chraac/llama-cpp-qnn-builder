#!/bin/bash
# h242 card queue — the blk128 sweep-7 A/B, two env-only arms, ONE container.
#   1) spmu q4x anchor (ggml_gemv_q4_0_lanes, no kernel knob) — the h238 anchor
#   2) spmu q4x blk128 (GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128shuf)
# Same shape K=14336 N=4096, sweep [0,24), 100 launches, warmup 3 — the h238
# settings verbatim. Stops on the first failing arm: a device fault ends the
# session and is not retried. Per-arm logs land in $RUN_LOG_PATH/gaudi/.
#
# NB the GAUDI_SPMU_*/GAUDI_Q4X_* knobs are NOT in docker-compose-run.yml's
# environment allowlist, so run_device.sh --env would drop them silently; the
# env rides the command line inside the container (the h239/h155/h160 pattern).
set -u
rev="$(cat build_rev.txt 2>/dev/null || echo unknown)"
logdir="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$logdir"
last_log=""

echo "=== h242 queue rev $rev cwd $(pwd) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
if command -v hl-smi >/dev/null 2>&1; then
    hl-smi -L 2>&1 || true
fi

arm() { # <tag> <log-stem> <cmd...>
    local tag="$1" stem="$2" rc=0
    shift 2
    last_log="$logdir/$stem.$rev.log"
    echo "=== ARM $tag start $(date -u +%H:%M:%S) -> $last_log ==="
    "$@" 2>&1 | tee "$last_log"
    rc=${PIPESTATUS[0]}
    echo "=== ARM $tag rc=$rc ==="
    return "$rc"
}

# ---- 1. anchor: the h238 shipped-body control (no kernel knob) -------------
arm q4x_sweep_anchor h242_q4x_sweep_anchor env GAUDI_SPMU_STIM=q4x GAUDI_SPMU_SWEEP=24 \
    GAUDI_SPMU_RUNS=100 GAUDI_SPMU_WARMUP=3 GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 \
    ./gaudi-bringup spmu_probe
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "=== STOP: q4x sweep anchor rc=$rc (fault) — no retry ==="
    exit "$rc"
fi

# ---- 2. blk128: the h238 body ----------------------------------------------
arm q4x_sweep_blk128 h242_q4x_sweep_blk128 env GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128shuf \
    GAUDI_SPMU_STIM=q4x GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_WARMUP=3 \
    GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096 ./gaudi-bringup spmu_probe
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "=== STOP: q4x sweep blk128 rc=$rc (fault) — no retry ==="
    exit "$rc"
fi
echo "=== h242 blk128 spot-check + sweep-7 rows ==="
grep -E "spot-check|sweep +7 \||stimulus: kernel" "$last_log" || echo "NO LINES"
echo "=== h242 queue done rc=$rc ==="
exit "$rc"
