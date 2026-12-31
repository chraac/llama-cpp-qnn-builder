#!/bin/bash
# h1493 model-free host_cast_stage gate: 3 fresh `gaudi-bringup host_cast_stage`
# processes, run sequentially inside the device container.
#
# Runs INSIDE the device container with cwd /mnt/build_gaudi (the synced
# build_gaudi_p3_hcgate tree; the launcher stages this file into it).
#
# Source of truth for the rung contract:
#   llama.cpp-p3-hc-gate/ggml/src/ggml-gaudi/tests/gaudi-bringup.cpp
#   rung_host_cast_stage() (~:43551-43892), branch p3-hc-gate @ 4444879ed.
#
# Selector: ./gaudi-bringup host_cast_stage
# Env (defaults; passed explicitly): GAUDI_HCAST_K=6144 GAUDI_HCAST_NTOK=512
#   GAUDI_HCAST_RUNS=30 GAUDI_HCAST_WARMUP=5 GAUDI_HCAST_PARTS=1
# Output lines (exact printf formats from rung_host_cast_stage):
#   [HCAST_GATE] mode=%s mean_us=%.2f median_us=%.2f min_us=%.2f p90_us=%.2f cpu_mismatches=%llu direct_vs_staged_bitdiff=%llu guard_bad=%llu result=%s
#   [HCAST_GATE RATIO] mode=%s speedup_vs_direct=%.3f
#   [HCAST_GATE BAR] staged_best_us=%.2f direct_us=%.2f speedup=%.3f bar_pass=%d
# Process exit codes: 0 bits+bar pass; 1 fault/bit/guard fail; 2 correct but bar
#   missed (staged_best_us > 1200.0 or speedup < 2.0).
#
# Env contract (verified at gaudi-bringup.cpp:43578-43596,43582-43584):
#   The rung sets its own product pass carrier before opening the device via
#   env_writer::setenv: GAUDI_SUBMIT=legacy, GGML_GAUDI_BATCH=1,
#   GGML_GAUDI_BATCH_WAIT=words (env_writer is the only writer written against
#   the process env snapshot, knob_env.h:3-11), and then calls
#   scal_operands_open(fd). GGML_GAUDI_SCAL_OPERANDS and GGML_GAUDI_SCAL_COPY
#   default ON when unset (gaudi-scal-operands.h:30, gaudi-ops.h:53-58), so
#   neither is required in the external environment and this arm sets neither.
#   GAUDI_HCAST_* are read with libc getenv (gemv_env_u32, :2392-2398).
#
# Every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first; base env is set
# clean below. GGML_GAUDI_BATCH=1 explicit. Pass cache is left UNSET (default
# ON; never GGML_GAUDI_PASS_CACHE=0). GGML_GAUDI_Q8_KXN is UNSET (not read by
# this rung).
#
# Per-process logs: ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1493gate/gate_p<P>.log
# Status file:      ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1493gate/verdict.txt
#   GATE_VERDICT=PROCEED | BAR_FAIL | FATAL | HANG
# Arm exit codes: 0 PROCEED (all 3 rc=0, all bits+guard 0, bar_pass=1);
#                 2 BAR_FAIL (>=1 pass rc=2, rest finished, no fatal);
#                 1 FATAL (rc=1, fault token, result=FAIL, nonzero counter,
#                   missing/malformed rows, [HCAST_GATE FAIL]);
#                 42 HANG (timeout 600 -> rc 124).
#
# H1493_TREE overrides /mnt/build_gaudi only for offline parser tests.
set -u

TREE="${H1493_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1493gate"
mkdir -p "$OUT" || exit 1
VERDICT="$OUT/verdict.txt"
rm -f "$VERDICT"

write_verdict() { # write_verdict <GATE_VERDICT=...>
    printf '%s\n' "$1" > "$VERDICT"
}

fatal() { # fatal <pass> <reason>
    echo "GATE_FATAL pass=$1 reason=$2" >&2
    write_verdict "GATE_VERDICT=FATAL"
    echo "GATE_VERDICT=FATAL"
    exit 1
}

# Clear every inherited backend knob; pass cache stays at its default (ON).
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

# Clean base env. GAUDI_SUBMIT=legacy / GGML_GAUDI_BATCH_WAIT=words are set by
# the rung itself (env_writer::setenv) before it opens the device; do not set
# them here. No GGML_GAUDI_PASS_CACHE (default ON), no GGML_GAUDI_Q8_KXN.
BASE=(
    "LD_LIBRARY_PATH=/mnt/build_gaudi"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_BATCH=1"
    "GAUDI_HCAST_K=6144"
    "GAUDI_HCAST_NTOK=512"
    "GAUDI_HCAST_RUNS=30"
    "GAUDI_HCAST_WARMUP=5"
    "GAUDI_HCAST_PARTS=1"
)

# FAULT token set (phase3 1.1) + MOCK launcher; identical to h1491_grid_arm.sh
# (validated 0 hits on historical logs and the stub logs).
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher'

BARFAIL=0

for P in 1 2 3; do
    LOG="$OUT/gate_p${P}.log"
    {
        echo "=== h1493 host_cast_stage gate pass=$P $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "cmd: ./gaudi-bringup host_cast_stage"
        for _e in "${BASE[@]}"; do echo "  env $_e"; done
        echo "--- BEGIN gate_p${P} ---"
    } > "$LOG" 2>&1

    # Fresh process per pass; real rc captured with no pipe masking.
    env "${BASE[@]}" timeout 600 ./gaudi-bringup host_cast_stage </dev/null >> "$LOG" 2>&1
    rc=$?
    echo "--- END gate_p${P} rc=$rc ---" >> "$LOG"

    # Print this process's raw rung lines to stdout (captured by run_device.sh).
    echo "===== gate_p${P} rc=${rc} raw [HCAST_GATE lines ====="
    grep -a '\[HCAST_GATE' "$LOG" | tr -d '\r' || true

    if [ "$rc" = 124 ]; then
        echo "HANG pass=$P rc=124 (timeout 600)"
        write_verdict "GATE_VERDICT=HANG"
        exit 42
    fi
    if [ "$rc" = 1 ]; then
        fatal "$P" "process rc=1"
    fi
    if [ "$rc" != 0 ] && [ "$rc" != 2 ]; then
        fatal "$P" "unexpected rc=$rc"
    fi

    # fault tokens anywhere in the process log
    if grep -aqE "$FAULT_RE" "$LOG"; then
        fhit="$(grep -aE "$FAULT_RE" "$LOG" | head -1 | tr -d '\r' | tr '\t' ' ' | cut -c1-200)"
        fatal "$P" "fault token: $fhit"
    fi
    # rung-level FAIL lines (also covers rc=2/0 inconsistency)
    if tr -d '\r' < "$LOG" | grep -aq '\[HCAST_GATE FAIL\]'; then
        fl="$(tr -d '\r' < "$LOG" | grep -a '\[HCAST_GATE FAIL\]' | head -1 | cut -c1-200)"
        fatal "$P" "[HCAST_GATE FAIL]: $fl"
    fi

    # exactly 4 mode rows: all PASS, all counters 0, all 4 modes present once
    rows="$(tr -d '\r' < "$LOG" | grep -a '^\[HCAST_GATE\] mode=' || true)"
    nrows="$(printf '%s\n' "$rows" | grep -c . || true)"
    if [ "$nrows" != 4 ]; then
        fatal "$P" "mode_rows=$nrows (want 4)"
    fi
    row_bad=0
    printf '%s\n' "$rows" | awk '
        {
            delete f
            for (i = 1; i <= NF; i++) { split($i, kv, "="); f[kv[1]] = kv[2] }
            m = f["mode"]
            if (m == "") { bad = 1; next }
            if (seen[m]++) bad = 1
            if (f["mean_us"] == "" || f["median_us"] == "" || f["min_us"] == "" || f["p90_us"] == "") bad = 1
            if (f["cpu_mismatches"] != "0") bad = 1
            if (f["direct_vs_staged_bitdiff"] != "0") bad = 1
            if (f["guard_bad"] != "0") bad = 1
            if (f["result"] != "PASS") bad = 1
        }
        END {
            if (seen["direct_pcie"] != 1) bad = 1
            if (seen["stage_copy_h2d"] != 1) bad = 1
            if (seen["stage_copy_h2d_direct"] != 1) bad = 1
            if (seen["hbm_cast_only"] != 1) bad = 1
            exit bad ? 1 : 0
        }' || row_bad=1
    if [ "$row_bad" != 0 ]; then
        fatal "$P" "mode row check failed (result=FAIL / nonzero cpu_mismatches|direct_vs_staged_bitdiff|guard_bad / missing or duplicate mode)"
    fi

    # exactly one BAR line; bar_pass agrees with the process rc
    bars="$(tr -d '\r' < "$LOG" | grep -a '^\[HCAST_GATE BAR\] ' || true)"
    nbar="$(printf '%s\n' "$bars" | grep -c . || true)"
    if [ "$nbar" != 1 ]; then
        fatal "$P" "bar_lines=$nbar (want 1)"
    fi
    barpass="$(printf '%s\n' "$bars" | sed -n 's/.* bar_pass=\([01]\)$/\1/p')"
    if [ "$rc" = 0 ]; then
        if [ "$barpass" != 1 ]; then
            fatal "$P" "rc=0 but bar_pass='$barpass'"
        fi
        echo "PASS_OK pass=$P rc=0 bar_pass=$barpass"
    else
        if [ "$barpass" != 0 ]; then
            fatal "$P" "rc=2 but bar_pass='$barpass'"
        fi
        BARFAIL=1
        echo "PASS_BAR_FAIL pass=$P rc=2 (bits ok, bar missed; continuing remaining passes)"
    fi
done

if [ "$BARFAIL" = 1 ]; then
    write_verdict "GATE_VERDICT=BAR_FAIL"
    echo "GATE_VERDICT=BAR_FAIL"
    exit 2
fi
write_verdict "GATE_VERDICT=PROCEED"
echo "GATE_VERDICT=PROCEED"
exit 0
