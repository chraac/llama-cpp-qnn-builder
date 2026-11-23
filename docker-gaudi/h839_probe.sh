#!/bin/bash
# h839 -- the claim's multi-op publish. ONE binary, one arm, the recorded fp16
# claim env. The fixture (test-gaudi-mulmat-shipped, GaudiMulMatShipped.
# MultiOp_Publish_F16_512x5120x5120) is the guard's fp16 seam followed IN THE
# SAME GRAPH by a plain TPC op (dst2 = dst + dst). The claim appends its
# activation cast as its own pass (drain_claim_cast, CLAIM_SCOPED_DRAIN=1); the
# claim's C widen + the ADD share the next pass. The verdict is read off:
#   [MULMAT MULTIOP] multi-op: dst2 vs 2*dst ...   -> the ADD observed the widen
#   mme-mulmat seam ENGAGED                        -> the claim dispatched
#   [h840-scoped] op N: ... reached WANT ...        -> the cast's own word target
#   [h839-poll1] / [h839-drain] op part qid va = v   -> the word VA + its value
#   batch op K: <kernel> parts P ... slots 0xS       -> the pass partition count
#   [gaudi-h667-words] N ... reached value X         -> the following pass's wait
#   word STUCK / copy qid 0 / Device or resource busy -> the two known walls
#
# Ordering (h840's lesson): the FIXTURE first. If it fd-close resets the device
# (the h838 contract), the guard is starved -> skip it and report. The guard
# (both axes, PASS(0/0)) runs LAST and only when the fixture was clean.
#
# Usage: h839_probe.sh [fixture|guard|all]   (default all)
set -u
[ -d /mnt/build_gaudi ] || { echo "h839: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

BIN_MME=./test-gaudi-mulmat-shipped; [ -f "$BIN_MME" ] || BIN_MME=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN_MME" ] || { echo "h839: test-gaudi-mulmat-shipped not found" >&2; exit 1; }
chmod +x "$BIN_MME" 2>/dev/null || true

ATTR='hlthunk launcher: card'
# a mid-run device fault (the guard/claim fd-close reset is filtered by position)
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
RESET_RE='Going to reset|reset device|no usable device|fd=-1|Device or resource busy'

# the faithful fp16 claim env (NO MME_DT), + CLAIM_SCOPED_DRAIN + the batch
# traces (all set in-container, so the compose allowlist does not apply). A 5 s
# word-wait budget bounds a never-published word instead of the 60 s default.
FENV=( GGML_GAUDI_MME_MUL_MAT=1
       GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
       GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
       GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
       GGML_GAUDI_CLAIM_SCOPED_DRAIN=1
       GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_BATCH_WAIT_TRACE=1
       GGML_GAUDI_BATCH_TIMEOUT_US=5000000 GGML_GAUDI_CS_TRACE=1 )
GENV=( GGML_GAUDI_MME_MUL_MAT=1
       GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
       GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
       GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
       GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 GGML_GAUDI_CS_TRACE=1 )

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL"

# _run <tag> <budget_s> <env-array-name> -- <cmd...>
declare -A ARM_RC ARM_ENGAGED ARM_SCOPED ARM_STUCK ARM_FAULT ARM_RESET
_run() {
    local tag=$1 bud=$2 envname=$3; shift 3
    [ "$1" = "--" ] && shift
    local -n _env=$envname
    local log="$OUT/h839_${tag}.${REV}.log"
    {
        echo "=== h839 $tag @ rev=$REV $(date -u +%FT%TZ) budget=${bud}s ==="
        echo "env: ${_env[*]}"
        echo "cmd: $*"
    } >"$log" 2>&1
    $linebuf env "${_env[@]}" "$@" </dev/null >>"$log" 2>&1 &
    local pid=$!
    ( sleep "$bud"; kill -9 "$pid" 2>/dev/null ) & local wd=$!
    local t0=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
        local st; st=$(ps -o stat= -o pcpu= -p "$pid" 2>/dev/null | tr -s ' ')
        [ -n "$st" ] && echo "[h839-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$log"
        sleep 3
    done
    wait "$pid"; local rc=$?
    kill "$wd" 2>/dev/null
    local wall=$(( $(date +%s) - t0 ))

    ARM_RC[$tag]=$rc
    ARM_ENGAGED[$tag]=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")
    ARM_SCOPED[$tag]=$(grep -ac '\[h840-scoped\].*ENGAGED' "$log")
    ARM_STUCK[$tag]=$(grep -ac 'word STUCK' "$log")
    local mid; mid=$(head -n -40 "$log" 2>/dev/null | grep -aEc "$FAULT_RE" || true)
    ARM_FAULT[$tag]=${mid:-0}
    ARM_RESET[$tag]=$(grep -acE "$RESET_RE" "$log")

    {
        echo "---- h839 $tag summary rev=$REV rc=$rc wall=${wall}s ----"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  ENGAGED=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")" \
             "scoped-ENGAGED=$(grep -ac '\[h840-scoped\].*ENGAGED' "$log")" \
             "wordSTUCK=$(grep -ac 'word STUCK' "$log")" \
             "copyqid0=$(grep -ac 'copy qid 0' "$log")" \
             "reset/busy=$(grep -acE "$RESET_RE" "$log")" \
             "midrun-fault=$mid"
        grep -aE '^\[MULMAT MULTIOP\]|^\[MULMAT AXIS' "$log" | sed 's/^/    /'
        grep -aE 'batch op [0-9]+: .* parts ' "$log" | sed 's/^/    /'
        grep -aE '\[h839-poll1\]|\[h839-drain\]' "$log" | sed 's/^/    /'
        grep -aE '\[h840-scoped\] op [0-9]+:' "$log" | tail -2 | sed 's/^/    /'
        grep -aE '\[gaudi-h667-words\]|batch words after pass' "$log" | tail -3 | sed 's/^/    /'
        grep -aE 'seam ENGAGED' "$log" | tail -2 | sed 's/^/    /'
        if grep -aqE 'word STUCK' "$log"; then
            echo "  STUCK ops (count by op):"
            grep -aoE 'word STUCK op [0-9]+' "$log" | sort | uniq -c | sed 's/^/    /'
        fi
        if grep -aqE "$RESET_RE" "$log"; then
            echo "  RESET/BUSY lines ($(grep -acE "$RESET_RE" "$log")):"
            grep -aE "$RESET_RE" "$log" | sort | uniq -c | head -8 | sed 's/^/    /'
        fi
        echo "  last 6 lines:"
        tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
    echo "  log=$log"
}

MODE="${1:-all}"
FAIL=0
case "$MODE" in
    fixture)
        _run fixture   600 FENV -- "$BIN_MME" --gtest_filter='GaudiMulMatShipped.MultiOp_Publish_F16_512x5120x5120'
        ;;
    guard)
        _run guard-f16 600 GENV -- "$BIN_MME" --gtest_filter='GaudiMulMatShipped.AxisN*:GaudiMulMatShipped.AxisK*'
        ;;
    all|'')
        # fixture FIRST (the money measurement), guard LAST (it close-crashes).
        _run fixture   600 FENV -- "$BIN_MME" --gtest_filter='GaudiMulMatShipped.MultiOp_Publish_F16_512x5120x5120'
        if [ "${ARM_RESET[fixture]:-0}" -eq 0 ] && [ "${ARM_FAULT[fixture]:-1}" -eq 0 ]; then
            _run guard-f16 600 GENV -- "$BIN_MME" --gtest_filter='GaudiMulMatShipped.AxisN*:GaudiMulMatShipped.AxisK*'
        else
            echo "=== fixture reset/busy the device (reset=${ARM_RESET[fixture]:-?} fault=${ARM_FAULT[fixture]:-?})" \
                 "-> skipping the guard (report and stop)"
        fi
        ;;
    *) echo "usage: h839_probe.sh [fixture|guard|all]" >&2; exit 2 ;;
esac

echo "=== h839 MODE=$MODE rev=$REV DONE ==="
for t in fixture guard-f16; do
    [ -n "${ARM_RC[$t]:-}" ] || continue
    echo "  $t: rc=${ARM_RC[$t]} ENGAGED=${ARM_ENGAGED[$t]} scoped=${ARM_SCOPED[$t]}" \
         "wordSTUCK=${ARM_STUCK[$t]} reset/busy=${ARM_RESET[$t]} fault=${ARM_FAULT[$t]}"
done
if grep -aq 'FAIL' "$OUT/h839_fixture.${REV}.log" 2>/dev/null; then FAIL=1; fi
[ "$FAIL" -eq 0 ] || exit 1
exit 0
