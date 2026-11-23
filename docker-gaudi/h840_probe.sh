#!/bin/bash
# h840 -- the mid-graph drain. ONE binary, two arms, the recorded h829 claim env.
#
# The claim (`mme_mul_mat_claim`) calls drain_claim_cast() instead of a full
# synchronize() before it dispatches. Default: drain_claim_cast() == synchronize()
# (byte-identical shipped path). Arm ON sets GGML_GAUDI_CLAIM_SCOPED_DRAIN=1: the
# hlthunk launcher flushes the pass and waits ONLY the words the claim's own cast
# op appended, leaving the graph's batch_inflight_expected_/words for the normal
# drain -- so a neighbour op's unreached word does not fail the claim.
#
# Population (the exact graph that printed `activation cast did not drain` x853 in
# run_logs/gaudi/device/test-backend-ops-perf-gaudi-GAUDI0.bbcb55670.log):
#   test-backend-ops perf -o MUL_MAT -b GAUDI0 \
#       -p "type_a=bf16,type_b=f32,m=4096,n=1,k=14336"
# n_runs = 100 GFLOP / (2*4096*14336) + 1 = 853 duplicated MUL_MAT nodes; the
# bf16 weight is the MME seam's operand dtype (MME_DT=bf16).
#
# Steps (in order, each its own binary invocation):
#   1. guard-on   test-gaudi-mulmat-shipped  ON   -- must stay PASS(0/0) nmse 0
#   2. sched-on   the perf population        ON   -- the money measurement
#   3. sched-off  the perf population        OFF  -- only if step 2 was clean
# Step 3 is the OFF A/B on the exact same graph; it is expected to reproduce the
# wedge (`submit_at: ioctl failed`), which is the one permitted fault -> stop.
# h838 established the guard's fd-close KMD reset (8 un-retired CS) is inherent
# and NOT this campaign's target.
#
# GGML_GAUDI_BATCH_TIMEOUT_US=5s bounds a failed word wait (default 60 s) so a
# failing arm cannot run for hours; a healthy cast publishes in ~ms.
#
# Usage: h840_probe.sh [on|off|all]   (default all)
set -u
[ -d /mnt/build_gaudi ] || { echo "h840: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

BIN_TBO=./test-backend-ops;              [ -f "$BIN_TBO" ] || BIN_TBO=./bin/test-backend-ops
BIN_MME=./test-gaudi-mulmat-shipped;     [ -f "$BIN_MME" ] || BIN_MME=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN_TBO" ] || { echo "h840: test-backend-ops not found" >&2; exit 1; }
[ -f "$BIN_MME" ] || { echo "h840: test-gaudi-mulmat-shipped not found" >&2; exit 1; }
chmod +x "$BIN_TBO" "$BIN_MME" 2>/dev/null || true

ATTR='hlthunk launcher: card'
# a mid-run device fault; the fd-close reset is filtered out by _midrun_fault
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|no pass snapshot|submit_at: ioctl failed|MME.*fault|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
CLOSE_RE='Going to reset|reset device'
FILTER='type_a=bf16,type_b=f32,m=4096,n=1,k=14336'

# h829 claim env, VERBATIM + MME_DT=bf16 (the brief's env) + CS_TRACE (the [cs-live]
# line / first_available_cq). CS_TIMEOUT_S=900 is the KMD per-submission budget.
BASE_ENV=( GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_MME_DT=bf16
           GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
           GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
           GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
           GGML_GAUDI_CS_TRACE=1 )
ENV_ON=(  "${BASE_ENV[@]}" GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 )
ENV_OFF=( "${BASE_ENV[@]}" GGML_GAUDI_CLAIM_SCOPED_DRAIN=0 )
# bound a failed word wait to 5 s on the scheduler arms (default 60 s) so a
# failing arm cannot run for hours; a healthy cast publishes in ~ms. The guard
# keeps the full budget (it is a single pass; the host ref is the long part).
ENV_ON_SCHED=(  "${ENV_ON[@]}"  GGML_GAUDI_BATCH_TIMEOUT_US=5000000 )
ENV_OFF_SCHED=( "${ENV_OFF[@]}" GGML_GAUDI_BATCH_TIMEOUT_US=5000000 )

# The FAITHFUL arm: the recorded x853 OFF log (bbcb55670) and the h829/h838
# PASS(0/0) guard were both measured WITHOUT GGML_GAUDI_MME_DT (the fp16 seam),
# i.e. the type_a=f16 case. The brief's env adds MME_DT=bf16, which selects the
# bf16 arm (NMSE<=1e-5, not bit-exact) -- a plan<->source contradiction. This
# mode reproduces the recorded population exactly.
FENV_ON=(   GGML_GAUDI_MME_MUL_MAT=1
            GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
            GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
            GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
            GGML_GAUDI_CS_TRACE=1 GGML_GAUDI_CLAIM_SCOPED_DRAIN=1
            GGML_GAUDI_BATCH_TIMEOUT_US=5000000 )
FENV_GUARD=( GGML_GAUDI_MME_MUL_MAT=1
            GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
            GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
            GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
            GGML_GAUDI_CS_TRACE=1 GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 )
FENV_OFF=( GGML_GAUDI_MME_MUL_MAT=1
            GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
            GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
            GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
            GGML_GAUDI_CS_TRACE=1 GGML_GAUDI_CLAIM_SCOPED_DRAIN=0
            GGML_GAUDI_BATCH_TIMEOUT_US=5000000 )
FFILTER='type_a=f16,type_b=f32,m=4096,n=1,k=14336'

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL"

# _run <tag> <budget_s> <env-array-name> -- <cmd...>
# Runs one arm, monitors it, appends a per-arm summary, echoes the verdict line.
declare -A ARM_RC ARM_DRAIN ARM_ENGAGED ARM_STUCK ARM_SCOPED ARM_FAULT
_run() {
    local tag=$1 bud=$2 envname=$3; shift 3
    [ "$1" = "--" ] && shift
    local -n _env=$envname
    local log="$OUT/h840_${tag}.${REV}.log"
    {
        echo "=== h840 $tag @ rev=$REV $(date -u +%FT%TZ) budget=${bud}s ==="
        echo "env: ${_env[*]}"
        echo "cmd: $*"
    } >"$log" 2>&1
    # shellcheck disable=SC2086
    $linebuf env "${_env[@]}" "$@" </dev/null >>"$log" 2>&1 &
    local pid=$!
    ( sleep "$bud"; kill -9 "$pid" 2>/dev/null ) & local wd=$!
    local t0=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
        local st; st=$(ps -o stat= -o pcpu= -p "$pid" 2>/dev/null | tr -s ' ')
        [ -n "$st" ] && echo "[h840-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$log"
        sleep 3
    done
    wait "$pid"; local rc=$?
    kill "$wd" 2>/dev/null
    local wall=$(( $(date +%s) - t0 ))

    ARM_RC[$tag]=$rc
    ARM_DRAIN[$tag]=$(grep -ac 'activation cast did not drain' "$log")
    ARM_ENGAGED[$tag]=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")
    ARM_STUCK[$tag]=$(grep -ac 'word STUCK' "$log")
    ARM_SCOPED[$tag]=$(grep -ac '\[h840-scoped\].*ENGAGED' "$log")
    # a fault that is NOT the guard's fd-close reset: any FAULT_RE hit before the
    # last 40 lines (the close happens at the tail)
    local mid; mid=$(head -n -40 "$log" 2>/dev/null | grep -aEc "$FAULT_RE" || true)
    ARM_FAULT[$tag]=${mid:-0}

    {
        echo "---- h840 $tag summary rev=$REV rc=$rc wall=${wall}s ----"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  drain-fail=$(grep -ac 'activation cast did not drain' "$log")" \
             "ENGAGED=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")" \
             "RETIRED=$(grep -ac 'mme-mulmat seam RETIRED' "$log")" \
             "wordSTUCK=$(grep -ac 'word STUCK' "$log")" \
             "scoped-ENGAGED=$(grep -ac '\[h840-scoped\].*ENGAGED' "$log")" \
             "midrun-fault=$mid"
        echo "  cs-live(first): $(grep -am1 '\[cs-live\]' "$log" || echo '(none)')"
        grep -aE '^\[MULMAT (AXIS_N|AXIS_K)\]' "$log" | sed 's/^/    /'
        grep -aE 'h840-scoped\] op [0-9]+:' "$log" | tail -2 | sed 's/^/    /'
        grep -aE 'seam ENGAGED' "$log" | tail -2 | sed 's/^/    /'
        if grep -aqE "$FAULT_RE" "$log"; then
            echo "  FAULT lines ($(grep -acE "$FAULT_RE" "$log")):"
            grep -aE "$FAULT_RE" "$log" | sort | uniq -c | head -6 | sed 's/^/    /'
        fi
        echo "  last 6 lines:"
        tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
    echo "  log=$log"
}

MODE="${1:-all}"
FAIL=0
case "$MODE" in
    on)
        _run guard-on  600 ENV_ON  -- "$BIN_MME"
        _run sched-on  900 ENV_ON_SCHED  -- "$BIN_TBO" perf -o MUL_MAT -b GAUDI0 -p "$FILTER"
        ;;
    off)
        _run sched-off 900 ENV_OFF_SCHED -- "$BIN_TBO" perf -o MUL_MAT -b GAUDI0 -p "$FILTER"
        ;;
    faithful)
        # scheduler arm FIRST: a crashing guard starves the device (0 MB free)
        # for the next process, so the two-empty scheduler arms of run 1 taught
        # this ordering. Guard LAST (it close-crashes by the h838 contract).
        _run sched-f16-on 900 FENV_ON -- "$BIN_TBO" perf -o MUL_MAT -b GAUDI0 -p "$FFILTER"
        if [ "${ARM_FAULT[sched-f16-on]:-1}" -eq 0 ] && [ "${ARM_DRAIN[sched-f16-on]:-1}" -eq 0 ] \
           && [ "${ARM_ENGAGED[sched-f16-on]:-0}" -ge 1 ]; then
            _run guard-f16-on 600 FENV_GUARD -- "$BIN_MME"
        else
            echo "=== sched-f16-on NOT clean (fault=${ARM_FAULT[sched-f16-on]:-?}" \
                 "drain=${ARM_DRAIN[sched-f16-on]:-?} engaged=${ARM_ENGAGED[sched-f16-on]:-?})" \
                 "-> skipping the guard; device likely wedged"
            FAIL=1
        fi
        ;;
    full)
        # The coordinator's arm: the FULL perf MUL_MAT sweep (the bbcb55670
        # population), OFF first to prove the x853 route still fires, then ON.
        # Both arms are the faithful fp16-seam env (no MME_DT).
        _run full-off 900 FENV_OFF -- "$BIN_TBO" perf -o MUL_MAT -b GAUDI0
        if [ "${ARM_DRAIN[full-off]:-0}" -gt 0 ] || [ "${ARM_ENGAGED[full-off]:-0}" -gt 0 ]; then
            _run full-on 900 FENV_ON -- "$BIN_TBO" perf -o MUL_MAT -b GAUDI0
        else
            echo "=== FINDING: the x853 population no longer routes (full OFF: 0 drains, 0 ENGAGED)"
            FAIL=1
        fi
        ;;
    all|'')
        # 1. correctness guard (the h829 denominator), ON
        _run guard-on  600 ENV_ON  -- "$BIN_MME"
        # 2. the money measurement, ON
        _run sched-on  900 ENV_ON_SCHED  -- "$BIN_TBO" perf -o MUL_MAT -b GAUDI0 -p "$FILTER"
        # 3. OFF A/B on the exact graph -- only if the ON arm was clean
        if [ "${ARM_FAULT[sched-on]:-1}" -eq 0 ] && [ "${ARM_DRAIN[sched-on]:-1}" -eq 0 ]; then
            echo "=== step 2 clean -> running the OFF A/B (expected to wedge: the one fault)"
            _run sched-off 900 ENV_OFF_SCHED -- "$BIN_TBO" perf -o MUL_MAT -b GAUDI0 -p "$FILTER"
        else
            echo "=== step 2 NOT clean (midrun-fault=${ARM_FAULT[sched-on]:-?} drain=${ARM_DRAIN[sched-on]:-?})" \
                 "-> skipping the OFF arm; the recorded bbcb55670 log is the OFF baseline"
            FAIL=1
        fi
        ;;
    *) echo "usage: h840_probe.sh [on|off|all]" >&2; exit 2 ;;
esac

echo "=== h840 MODE=$MODE rev=$REV DONE ==="
for t in guard-on sched-on sched-off sched-f16-on guard-f16-on full-off full-on; do
    [ -n "${ARM_RC[$t]:-}" ] || continue
    echo "  $t: rc=${ARM_RC[$t]} drain=${ARM_DRAIN[$t]} ENGAGED=${ARM_ENGAGED[$t]}" \
         "wordSTUCK=${ARM_STUCK[$t]} scoped=${ARM_SCOPED[$t]} midrun-fault=${ARM_FAULT[$t]}"
done
# a non-clean scheduler arm is a hard failure; the guard's fd-close crash is expected
[ "${ARM_RC[guard-on]:-0}" -eq 0 ] || FAIL=1
[ "${ARM_RC[guard-f16-on]:-0}" -eq 0 ] || true   # 139 is the known close crash
if grep -aq 'FAIL' "$OUT/h840_guard-on.${REV}.log" 2>/dev/null; then FAIL=1; fi
[ "$FAIL" -eq 0 ] || exit 1
exit 0
