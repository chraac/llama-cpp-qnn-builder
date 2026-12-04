#!/bin/bash
# h307 card queue — the 46-cw blk128 arm (wright addressing) against its 51-cw
# parent and the shipped 256-row body. ONE container, one shape.
#
# SUPERSEDED by h1265 (2026-12-04): gemv_q4_0_blk128c4 was retired with its
# source, and the stage-probe arms that loaded it by name are gone, so
# GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128c4 now fails to load. Kept for the
# round's log only; do not re-run against a post-h1265 build.
#
#   zp      shipped 256-row int32+zp body (GAUDI_SPMU_Q4X_BODY=q4_0_zp)
#   shuf    gemv_q4_0_blk128shuf, the 51-cw parent (39 VRF, 0 spill)
#   c4      gemv_q4_0_blk128c4, 46 cw (41 VRF, 512 B VLM)   <- the arm
#   c4_again  c4 repeated AFTER the other arms, so VLM holds their spills —
#             the FA hazard class ("only after a large op sweep")
#
# Shape/settings verbatim from h223/h242: K=14336 N=4096, sweep [0,24),
# 100 launches, warmup 3. Stops on the first failing arm; a device fault ends
# the session and is not retried.
set -u
rev="$(cat build_rev.txt 2>/dev/null || echo unknown)"
logdir="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$logdir"
last_log=""

echo "=== h307 queue rev $rev cwd $(pwd) $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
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

common="GAUDI_SPMU_STIM=q4x GAUDI_SPMU_SWEEP=24 GAUDI_SPMU_RUNS=100 GAUDI_SPMU_WARMUP=3 GAUDI_Q4X_K=14336 GAUDI_Q4X_N=4096"

run_arm() { # <tag> <stem> <extra env...>
    local tag="$1" stem="$2" rc=0
    shift 2
    # shellcheck disable=SC2086
    arm "$tag" "$stem" env $common "$@" ./gaudi-bringup spmu_probe
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "=== STOP: $tag rc=$rc (fault or spot FAIL) — no retry ==="
        exit "$rc"
    fi
    grep -E "spot-check|spot FAIL|sweep +7 \||stimulus: kernel|hlthunk launcher|MOCK launcher" "$last_log" | head -12
}

run_arm zp       h307_q4x_zp        GAUDI_SPMU_Q4X_BODY=q4_0_zp
run_arm shuf     h307_q4x_shuf      GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128shuf
run_arm c4       h307_q4x_c4        GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128c4
run_arm c4_again h307_q4x_c4_again  GAUDI_SPMU_Q4X_KERNEL=ggml_gemv_q4_0_blk128c4

echo "=== h307 queue done ==="
