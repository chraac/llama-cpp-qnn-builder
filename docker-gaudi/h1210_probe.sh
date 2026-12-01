#!/bin/bash
# h1210 — price the EXACT L13 softplus x scale GEMV epilogue body
# (ggml_gemv_q4_0_bias_splp, log1p) against the INEXACT body
# (ggml_gemv_q4_0_bias_sp, max(x,0)+log(1+exp(-|x|))).
#
# Model-free. The GaudiExactDevice.BiasSoftplusScale rung builds the model's own
# gate chain at the decode GEMV shape (Q4_0 mul_mat K=5120 N=48 x {K,1}, then
# +bias, softplus, *scale) — the only shipped harness that drives the fused
# softplus epilogue. GGML_GAUDI_GEMV_SP_KERNEL selects the body by name at the
# MUL epilogue (gaudi-ops.cpp:3260-3263); the seam is a process-lifetime static,
# so each body is one process.
#
#   anchor  : GAUDI_EXACT_SWEEP=1 (the h971 anchor). record the shipped chain,
#             verify splp and sp. Exact must read 0 ulp / max_abs 0; the inexact
#             body is the control that should FAIL the 2^-19 bar.
#   perf    : GAUDI_EXACT_SWEEP=N, interleaved A/B/B/A (splp, sp, sp, splp).
#             Each process is timed by GGML_GAUDI_LAUNCH_TIMING (compute + wait
#             us/launch). The quantize launch per draw is identical in both arms
#             and cancels in the delta; split by the launch count.
#   all     : anchor then perf (default).
#
# Model-free: no GGUF is loaded. One model-free slot.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1210: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/h1210.$REV.log"; : > "$LOG"

export GGML_GAUDI_KERNEL_PATH="${GGML_GAUDI_KERNEL_PATH:-/mnt/build_gaudi/kernels}"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
BIN=./test-gaudi-exact-device
[ -x "$BIN" ] || { echo "h1210: $BIN missing" | tee -a "$LOG"; exit 1; }
[ -x ./gaudi-bringup ] || { echo "h1210: ./gaudi-bringup missing" | tee -a "$LOG"; exit 1; }

DUMP="$OUT/h1210_chain.dump"
ANCHOR_SWEEP="${H1210_ANCHOR_SWEEP:-1}"
PERF_SWEEP="${H1210_SWEEP:-512}"
EXACT="ggml_gemv_q4_0_bias_splp"
INEXACT="ggml_gemv_q4_0_bias_sp"

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|completion STALLED|spills to VLM'

realdev() { grep -aq 'hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }

smoke() {
    ./gaudi-bringup smoke > "$OUT/h1210_smoke.$REV.log" 2>&1
    if grep -aqE 'card: HL[0-9]' "$OUT/h1210_smoke.$REV.log"; then
        echo "  smoke: card attested" | tee -a "$LOG"
    else
        echo "  !! smoke: no card attestation" | tee -a "$LOG"; exit 2
    fi
}

record() { # shipped chain (GEMV_SP off) -> the CPU-side reference dump
    local sweep="$1" tag="$2"
    env -u GGML_GAUDI_GEMV_SP -u GGML_GAUDI_GEMV_SP_KERNEL \
        GAUDI_EXACT_DUMP="$DUMP" GAUDI_EXACT_PHASE=record GAUDI_EXACT_SWEEP="$sweep" \
        "$BIN" --gtest_filter=GaudiExactDevice.BiasSoftplusScale \
        > "$OUT/h1210_rec_${tag}.$REV.log" 2> "$OUT/h1210_rec_${tag}.$REV.err"
    echo "  record[$tag] sweep=$sweep rc=$?" | tee -a "$LOG"
    grep -aE '\[exact\] bias-softplus-scale' "$OUT/h1210_rec_${tag}.$REV.log" | tail -1 \
        | sed 's/^/   rec /' | tee -a "$LOG"
}

verify() { # tag, kernel name, sweep  (runs the fused body, times it)
    local tag="$1" kn="$2" sweep="$3"
    local lo="$OUT/h1210_${tag}.$REV.log" le="$OUT/h1210_${tag}.$REV.err"
    env GGML_GAUDI_GEMV_SP=1 GGML_GAUDI_GEMV_SP_KERNEL="$kn" \
        GGML_GAUDI_LAUNCH_TIMING=1 \
        GAUDI_EXACT_DUMP="$DUMP" GAUDI_EXACT_PHASE=verify GAUDI_EXACT_SWEEP="$sweep" \
        "$BIN" --gtest_filter=GaudiExactDevice.BiasSoftplusScale > "$lo" 2> "$le"
    local rc=$?
    echo "  verify[$tag $kn] sweep=$sweep rc=$rc" | tee -a "$LOG"
    # correctness (printed before the EXPECT, so present even when the gtest FAILS)
    grep -aE '\[exact\] bias-softplus-scale sweep' "$lo" | tail -1 | sed 's/^/   /' | tee -a "$LOG"
    # launch-timing buckets: the LAST summary block (cumulative, may print twice)
    local L COMP WAIT
    L=$(grep -aE '\[gaudi-timing\] --- .*: [0-9]+ launches ---' "$le" | tail -1 | grep -oE '[0-9]+ launches' | grep -oE '[0-9]+')
    COMP=$(grep -aE '\[gaudi-timing\] compute' "$le" | tail -1 | awk '{print $3}')
    WAIT=$(grep -aE '\[gaudi-timing\] wait '   "$le" | tail -1 | awk '{print $3}')
    echo "   [$tag] launches=${L:-?} compute_us_per_launch=${COMP:-?} wait_us_per_launch=${WAIT:-?}" | tee -a "$LOG"
    if [ -n "$L" ] && [ -n "$COMP" ] && [ -n "$WAIT" ]; then
        awk -v L="$L" -v c="$COMP" -v w="$WAIT" -v d="$sweep" \
            'BEGIN{printf "   [%s] compute_total=%.1f us  wait_total=%.1f us  per_draw=(%.3f+%.3f)/2=%.3f us\n", "'"$tag"'", c*L, w*L, c*L/d, w*L/d, (c*L+w*L)/(2*d)}' \
            | tee -a "$LOG"
    fi
    if grep -aEq "$FAULT_RE" "$le"; then
        echo "   !! FAULT in $tag" | tee -a "$LOG"; grep -aEm1 "$FAULT_RE" "$le" | sed 's/^/   !! /' | tee -a "$LOG"
    fi
}

case "${1:-all}" in
anchor)
    smoke
    echo "== h1210 anchor (sweep=$ANCHOR_SWEEP): exact must be 0 ulp, inexact is the control ==" | tee -a "$LOG"
    record "$ANCHOR_SWEEP" anchor
    verify anchor_exact "$EXACT"   "$ANCHOR_SWEEP"
    verify anchor_inex  "$INEXACT" "$ANCHOR_SWEEP"
    ;;
perf)
    smoke
    echo "== h1210 perf (sweep=$PERF_SWEEP): 4 blocks, order flips each (A B B A A B B A) ==" | tee -a "$LOG"
    record "$PERF_SWEEP" perf
    verify perf_a1_exact "$EXACT"   "$PERF_SWEEP"
    verify perf_b1_inex  "$INEXACT" "$PERF_SWEEP"
    verify perf_b2_inex  "$INEXACT" "$PERF_SWEEP"
    verify perf_a2_exact "$EXACT"   "$PERF_SWEEP"
    verify perf_a3_exact "$EXACT"   "$PERF_SWEEP"
    verify perf_b3_inex  "$INEXACT" "$PERF_SWEEP"
    verify perf_b4_inex  "$INEXACT" "$PERF_SWEEP"
    verify perf_a4_exact "$EXACT"   "$PERF_SWEEP"
    ;;
all)
    "$0" anchor && "$0" perf
    exit $?
    ;;
tbo)
    # Literal test-backend-ops perf --ops MUL_MAT, fusion OFF vs ON (splp).
    # A bare MUL_MAT graph has no downstream bias-ADD, so gemv_sp_on()'s hold at
    # gaudi-ops.cpp:3198 is never reached: the two runs must be IDENTICAL, which
    # is the empirical proof the op filter does not activate the fused body.
    smoke
    echo "== h1210 tbo: test-backend-ops perf MUL_MAT, GEMV_SP off vs on ==" | tee -a "$LOG"
    opts="-b GAUDI0 -o MUL_MAT"
    env -u GGML_GAUDI_GEMV_SP -u GGML_GAUDI_GEMV_SP_KERNEL \
        ./test-backend-ops perf $opts > "$OUT/h1210_tbo_off.$REV.log" 2>&1
    echo "  tbo_off rc=$?" | tee -a "$LOG"
    env GGML_GAUDI_GEMV_SP=1 GGML_GAUDI_GEMV_SP_KERNEL="$EXACT" \
        ./test-backend-ops perf $opts > "$OUT/h1210_tbo_on.$REV.log" 2>&1
    echo "  tbo_on rc=$?" | tee -a "$LOG"
    # comparison: the perf result lines (type/k/n/us/t-s) must match word for word
    grep -aE 'MUL_MAT|runs -' "$OUT/h1210_tbo_off.$REV.log" | sed 's/[[:space:]]\+$//' > "$OUT/h1210_tbo_off.rows"
    grep -aE 'MUL_MAT|runs -' "$OUT/h1210_tbo_on.$REV.log"  | sed 's/[[:space:]]\+$//' > "$OUT/h1210_tbo_on.rows"
    echo "  off rows=$(wc -l < "$OUT/h1210_tbo_off.rows") on rows=$(wc -l < "$OUT/h1210_tbo_on.rows")" | tee -a "$LOG"
    if diff -q "$OUT/h1210_tbo_off.rows" "$OUT/h1210_tbo_on.rows" >/dev/null 2>&1; then
        echo "  VERDICT: off == on — fusion INERT on bare MUL_MAT (confirmed)" | tee -a "$LOG"
    else
        echo "  VERDICT: off != on — fusion FIRED on bare MUL_MAT (unexpected)" | tee -a "$LOG"
        diff "$OUT/h1210_tbo_off.rows" "$OUT/h1210_tbo_on.rows" | head -20 | sed 's/^/   /' | tee -a "$LOG"
    fi
    # a couple of representative rows (the biggest MUL_MAT case: us/op + t/s)
    grep -aE 'MUL_MAT' "$OUT/h1210_tbo_off.$REV.log" | grep -aE 'runs - ' | tail -3 | sed 's/^/   off /' | tee -a "$LOG"
    ;;
*) echo "usage: h1210_probe.sh anchor|perf|all" >&2; exit 2 ;;
esac
echo "== h1210 done ==" | tee -a "$LOG"
