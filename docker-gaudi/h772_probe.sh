#!/bin/bash
# h772 -- the claim's transport. Arm A (decisive): the SAME launch program on
# scal's own compute0 stream (GGML_GAUDI_MME_STREAM_SUBMIT=1) instead of our ccb
# ring, awaited on compute_completion_queue0 (GGML_GAUDI_MME_CG=1). Arm B
# (fallback only, and only after the E1 scoping edit): the E1 form scoped to the
# claim -- NOT run here because a global GGML_GAUDI_MME_SHAPE=e1 breaks the cast's
# TPC dispatch (build_launch returns 0 when !two_chunk).
#
# One model-free container per arm. The shipped claim is driven by
# test-gaudi-mulmat-shipped at its two pre-registered axes (17408/5120 x 5120).
# The C diff is the ONLY oracle that separates a dispatch credit from a compute.
#
# Usage: h772_probe.sh stream|form
set -u
[ -d /mnt/build_gaudi ] || { echo "h772: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
BIN=./test-gaudi-mulmat-shipped; [ -f "$BIN" ] || BIN=./bin/test-gaudi-mulmat-shipped
[ -f "$BIN" ] || { echo "h772: test-gaudi-mulmat-shipped not found under /mnt/build_gaudi" >&2; exit 1; }
chmod +x "$BIN" 2>/dev/null || true
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|Going to reset|reset device|AXI HBW|RAZWI|ARC_AXI|qm_sw_err|PCIE_ADDR_DEC_ERR|SERR|CQ pointer'

run_arm() {
    local tag=$1 log=$2; shift 2
    {
        echo "=== h772 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $BIN"
        echo "env: $*"
    } >"$log" 2>&1
    out=$(env "$@" "$BIN" 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    echo "---- summary $tag (rev=$REV) ----"
    echo "RESULT $tag rc=$rc rev=$REV"
    echo "  attest: $(printf '%s\n' "$out" | grep -m1 "$ATTR" || echo '(none)')"
    printf '%s\n' "$out" | grep -q 'MOCK' && echo "  !! MOCK -- nothing computed" >&2
    echo "  transport: $(printf '%s\n' "$out" | grep -m1 -E 'via scal compute0|raw dispatch qid' || echo '(no compute0 dispatch line)')"
    echo "  compute0:  $(printf '%s\n' "$out" | grep -m1 -E 'scal-mme-stream: compute0 ready' || echo '(NOT ready)')"
    echo "  submit:    $(printf '%s\n' "$out" | grep -m1 -E 'scal-mme-stream: launch .* submit rc' || echo '(no launch submit line)')"
    echo "  seed:      $(printf '%s\n' "$out" | grep -m1 -E 'completion on scal compute_completion_queue0, seed' || echo '(no seed)')"
    echo "  dispatched:$(printf '%s\n' "$out" | grep -m1 -E 'mme-mulmat seam DISPATCHED|mme-mulmat seam RETIRED' || echo '(none)')"
    echo "  credit:    $(printf '%s\n' "$out" | grep -m1 -E 'compute_completion_queue0 credit|completion .* credit .* ->|CG: wait: .*rc=' || echo '(no credit/wait line)')"
    echo "  ENGAGED count: $(printf '%s\n' "$out" | grep -c 'mme-mulmat seam ENGAGED')"
    echo "  --- per-axis diffs ---"
    printf '%s\n' "$out" | grep -E '^\[MULMAT' | grep -E 'axis |total=|NMSE|residual is NaN|first bad' | sed 's/^/    /'
    printf '%s\n' "$out" | grep -E 'mme-mulmat seam ENGAGED' | sed 's/^/    /'
    if printf '%s\n' "$out" | grep -Eq "$FAULT_RE"; then
        echo "  !! FAULT signature in log -- STOP" >&2
    fi
    return $rc
}

case "${1:-}" in
    stream)
        run_arm stream "$OUT/h772_stream.${REV}.log" \
            GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 \
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_MME_CG=1 GGML_GAUDI_MME_STREAM_SUBMIT=1 \
            GGML_GAUDI_BATCH_WAIT=words
        ;;
    form)
        # E1 form scoped to the claim. Requires the phase-B scoping edit; a global
        # MME_SHAPE=e1 breaks the cast's TPC dispatch, so run only after that edit.
        run_arm form "$OUT/h772_form.${REV}.log" \
            GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 \
            GGML_GAUDI_STAGING_CG=1 GGML_GAUDI_MME_CG=1 GGML_GAUDI_MME_STREAM_SUBMIT=1 \
            GGML_GAUDI_MME_SHAPE=e1 GGML_GAUDI_BATCH_WAIT=words
        ;;
    *)
        echo "usage: $0 stream|form" >&2; exit 1;;
esac
