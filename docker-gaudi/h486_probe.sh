#!/bin/bash
# h486 -- THE BIAS-EPILOGUE CARD PRICE (model-free).
#
# Plan: plans/llama.cpp/gaudi/plans/h486-bias-epilogue-card-price-handover.md
# The lane has ONE decision: at the census shape (m=48, k=5120, one column),
# does the fused `gemv_q4_0_bias` launch (glue id 69, registered h481) separate
# from the shipped two-launch `gemv_q4_0_zp + add_f32` chain by >= 15 % in us
# per PAIR? Under 15 % the lane CLOSES -- the standing ADD launch is cheaper
# than the census priced it and the pre-registered 0.8-1.1 ms does not survive.
#
# The measurement is the `gemv_bias_perf` rung (gaudi-bringup), which stages the
# sim test's repacked Q4_0 planes once, times both arms in 2 blocks of 30 runs
# with the arm order REVERSED in the second block, and checks the fused output
# against the two-launch fl(acc)+b BITWISE (plus a double CPU reference) before
# it prints any timing.
#
# ARMS
#   sep    item 0 (the decision): 30 runs/block x 2 blocks, production shape.
#   exact  item 1: the same rung at RUNS=1/WARMUP=1 -- the exactness control
#          only (identical code path; a shorter fixture).
#   price  item 2, CARD-FREE: parses the fetched sep log and projects
#          (sep - fused) us/pair x 48 pairs to a token figure, labelled
#          PROJECTED, against the pre-registered 0.8-1.1 ms.
#   all    sep then exact then price, one container (the ordinary invocation).
#   1b     item 3: NOT RUN. Prints the 27B-cell handoff to h494 (the 27B band
#          is ~3.3 %; it cannot resolve 0.7-1.0 %). No model is loaded.
#
# WHAT THIS SCRIPT DOES NOT DO
#   No model load, no 27B cell, no fault arm, no build. The ELF is the
#   registered gemv_q4_0_bias_gaudi2.o (id 69); the dispatch seam
#   GGML_GAUDI_GEMV_BIAS is not touched (the rung launches the body directly).
#
# Exit: 0 = gate cleared / card-free arm / under-gate but measured;
#       1 = hard failure (no attestation, rung failure, missing log).
set -u

LOG_DIR=/mnt/run_logs/gaudi
BRINGUP=./gaudi-bringup
K=5120
N=48
# item 2 pre-registration (h481): the price of 48 ADD launches + enqueues
PREREG_LO=0.8   # ms/token
PREREG_HI=1.1   # ms/token
PAIRS=48

usage() {
    sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "usage: $0 <sep|exact|price|1b|all> [log]"
}

# the rung's exit codes: 0 = separation >= 15 %, 2 = measured but under,
# 1 = hard failure. Remember the verdict in the log so `price` can read it.
run_rung() {
    local arm=$1 runs=$2 warm=$3 log="$LOG_DIR/h486_$1.log"
    mkdir -p "$LOG_DIR"
    echo "== h486 arm=$arm: K=$K N=$N runs=$runs warmup=$warm $(date -u +%FT%TZ)"
    echo "== h486 binaries: $(ls -l "$BRINGUP" 2>/dev/null | awk '{print $5, $6, $7, $8}')"
    env GAUDI_GEMV_K=$K GAUDI_GEMV_N=$N GAUDI_GEMV_RUNS=$runs GAUDI_GEMV_WARMUP=$warm \
        "$BRINGUP" gemv_bias_perf 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    echo "== h486 arm=$arm rc=$rc log=$log"
    case "$rc" in
        0) echo "== h486 arm=$arm VERDICT: separation CLEARS the 15 % gate" ;;
        2) echo "== h486 arm=$arm VERDICT: measured, separation UNDER the 15 % gate -> CLOSE" ;;
        *) echo "== h486 arm=$arm VERDICT: HARD FAILURE (rc=$rc)"; return 1 ;;
    esac
    return 0
}

arm_sep() {
    # Attestation gate: a real device run prints the hlthunk launcher banner;
    # a mock launcher means nothing was computed.
    run_rung sep "${GAUDI_GEMV_RUNS:-30}" "${GAUDI_GEMV_WARMUP:-5}" || return 1
    if ! grep -q "hlthunk launcher: card" "$LOG_DIR/h486_sep.log"; then
        echo "== h486 sep: NO CARD ATTESTATION in h486_sep.log -- discard the run"
        return 1
    fi
    return 0
}

arm_exact() {
    run_rung exact 1 1 || return 1
    if ! grep -q "GEMV BIAS PERF EXACT PASS" "$LOG_DIR/h486_exact.log"; then
        echo "== h486 exact: the EXACT PASS line is absent -- item 1 FAILED"
        return 1
    fi
    return 0
}

# item 2: card-free. Reads the fetched sep log (container path, or the dev-box
# path when run outside the container) and applies the pre-registered band.
arm_price() {
    local log=${1:-$LOG_DIR/h486_sep.log}
    if [ ! -f "$log" ]; then
        log="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)/run_logs/gaudi/device/h486_sep.log"
    fi
    if [ ! -f "$log" ]; then
        echo "== h486 price: no sep log found (run ./h486_probe.sh sep first)" >&2
        return 1
    fi
    local sep_med fus_med
    sep_med=$(awk '/arm=sep\]/ && /median/ {for (i=1;i<=NF;i++) if ($i=="median") {print $(i+1); exit}}' "$log")
    fus_med=$(awk '/arm=fused\]/ && /median/ {for (i=1;i<=NF;i++) if ($i=="median") {print $(i+1); exit}}' "$log")
    if [ -z "${sep_med:-}" ] || [ -z "${fus_med:-}" ]; then
        echo "== h486 price: the pooled median lines are missing from $log" >&2
        return 1
    fi
    awk -v s="$sep_med" -v f="$fus_med" -v lo="$PREREG_LO" -v hi="$PREREG_HI" -v p="$PAIRS" '
        BEGIN {
            save_us = p * (s - f);
            save_ms = save_us / 1000.0;
            pct     = 100.0 * save_ms / 112.23;   # 27B decode, h447
            printf("[H486 PRICE] sep %.3f us/pair, fused %.3f us/pair, saving %.3f us/pair\n", s, f, s-f);
            printf("[H486 PRICE] PROJECTED (not measured): %d pairs x %.3f us = %.3f ms/token saved, %.2f %% of 112.23 ms\n", p, s-f, save_ms, pct);
            band = (save_ms >= lo && save_ms <= hi) ? "INSIDE" : (save_ms < lo ? "BELOW" : "ABOVE");
            printf("[H486 PRICE] pre-registered band %.1f-%.1f ms -> projection is %s the band\n", lo, hi, band);
        }'
    echo "[H486 PRICE] source: $log (labelled PROJECTED; the 27B cell is NOT RUN)"
    return 0
}

arm_1b() {
    echo "== h486 item 3: the 27B cell is NOT RUN -- one 27B load handed forward"
    echo "   the 27B decode band is ~3.3 %% (h447); the pre-registered price is"
    echo "   0.7-1.0 %% of 112.23 ms, so the cell cannot resolve it. Hand to h494"
    echo "   with 1 x 27B load if a later round has the slot. No model was loaded."
    return 0
}

case "${1:---help}" in
    sep)   arm_sep ;;
    exact) arm_exact ;;
    price) shift; arm_price "$@" ;;
    1b)    arm_1b ;;
    all)   arm_sep && arm_exact && arm_price ;;
    --help|-h|*) usage ;;
esac
