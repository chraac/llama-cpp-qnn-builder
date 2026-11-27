#!/bin/bash
# h861 -- where the pass-2 partial publish lives: never-executed chunk or a
# dropped store? Three model-free arms, one fixture.
#
#   baseline : the h850 fixture env (BATCH_RING_WORDS=1), the 2-op graph. Must
#              reproduce 8/20 op-0 partitions at want 2, 12 STUCK, PASS(0/0).
#   witness  : baseline + ORDER_FENCE=1 + PUBLISH_WITNESS=1. In the default
#              batch+arena regime the SO slot is per-dcore slot 0 and
#              so.message=0 (the descriptor writes nothing), so the [h861-sob]
#              read is only meaningful with ORDER_FENCE=1 (per-queue SO + the
#              generation written). GATE: the 12/20 STUCK must still occur in
#              this regime, else the witness is confounded (record NO-CHANGE).
#   noadd    : the new single-op fixture (the trailing ADD removed). If all 20
#              publish, the ADD's dependency is what truncates op 0.
#
# VERDICT (witness arm, per stuck word): SOB unchanged across the pass => the
# chunk never ran (NEVER-EXECUTED); SOB advanced => the descriptor ran but the
# store did not land (DROPPED-STORE; weaker, h661: the in-band SOB increment is
# not ordered after the engine/DMA).
#
# Usage: h861_probe.sh baseline|witness|noadd|all   (default all)
set -u
[ -d /mnt/build_gaudi ] || { echo "h861: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

MSH=./test-gaudi-mulmat-shipped; [ -f "$MSH" ] || MSH=./bin/test-gaudi-mulmat-shipped
[ -f "$MSH" ] || { echo "h861: test-gaudi-mulmat-shipped not found" >&2; exit 1; }
chmod +x "$MSH" 2>/dev/null || true

ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
RESET_RE='Going to reset|reset device|no usable device|fd=-1|Device or resource busy'

FENV=( GGML_GAUDI_MME_MUL_MAT=1
       GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
       GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
       GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
       GGML_GAUDI_CLAIM_SCOPED_DRAIN=1
       # h962: pin the ADD's partition count. h905's census is **12 STUCK /
       # PASS(0/0**; h935 (`80bf5aa0c`) made parts a graph-shape rule and the
       # 2-node fixture took 16. Measured: parts=16 -> 16 STUCK, parts=8 ->
       # 8 STUCK, so STUCK tracks the partition count and the record's 12 is
       # the faithful pin. Overridable with H861_PARTS for the ladder.
       GGML_GAUDI_DECODE_PARTS=${H861_PARTS:-12}
       GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_BATCH_WAIT_TRACE=1
       GGML_GAUDI_BATCH_TIMEOUT_US=5000000 GGML_GAUDI_CS_TRACE=1
       GGML_GAUDI_BATCH_RING_WORDS=1 )
WENV=( "${FENV[@]}" GGML_GAUDI_ORDER_FENCE=1 GGML_GAUDI_PUBLISH_WITNESS=1 )

FILT2=GaudiMulMatShipped.MultiOp_Publish_F16_512x5120x5120
FILT1=GaudiMulMatShipped.MultiOp_Publish_F16_512x5120x5120_NoAdd

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL"

declare -A ARM_RC ARM_STUCK ARM_REACHED ARM_SOB ARM_PASS

# _run <tag> <budget_s> <env-array-name> <gtest-filter>
_run() {
    local tag=$1 bud=$2 envname=$3 filt=$4
    local -n _env=$envname
    local log="$OUT/h861_${tag}.${REV}.log"
    {
        echo "=== h861 $tag @ rev=$REV $(date -u +%FT%TZ) budget=${bud}s ==="
        echo "env: ${_env[*]}"
        echo "filter: $filt"
    } >"$log" 2>&1
    $linebuf env "${_env[@]}" "$MSH" --gtest_filter="$filt" </dev/null >>"$log" 2>&1 &
    local pid=$!
    # h962: the watchdog must NOT inherit the script's stdout, or it holds the
    # `| tee` pipe open for the whole budget after the arm has already finished
    # (the arm looked hung for ~600 s). Detach its fds.
    ( sleep "$bud"; kill -9 "$pid" 2>/dev/null ) >/dev/null 2>&1 & local wd=$!
    local t0=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
        echo "[h861-watch] t=$(( $(date +%s) - t0 ))s" >>"$log"
        sleep 3
    done
    wait "$pid"; local rc=$?
    kill "$wd" 2>/dev/null
    local wall=$(( $(date +%s) - t0 ))

    ARM_RC[$tag]=$rc
    ARM_STUCK[$tag]=$(grep -ac 'word STUCK' "$log")
    ARM_REACHED[$tag]=$(grep -ac 'published words reached' "$log")
    ARM_SOB[$tag]=$(grep -ac '\[h861-sob\]' "$log")
    ARM_PASS[$tag]=$(grep -acE '^\[MULMAT (AXIS_N|AXIS_K)\] PASS\(0/0\)' "$log")

    {
        echo "---- h861 $tag summary rev=$REV rc=$rc wall=${wall}s ----"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  PASS0_0=${ARM_PASS[$tag]} wordSTUCK=${ARM_STUCK[$tag]}" \
             "reached=$(grep -ac 'published words reached' "$log")" \
             "sob_lines=${ARM_SOB[$tag]}" \
             "reset/busy=$(grep -acE "$RESET_RE" "$log")"
        grep -aE '^\[MULMAT MULTIOP\]|^\[MULMAT AXIS' "$log" | sed 's/^/    /'
        grep -aE 'batch op [0-9]+: .* parts ' "$log" | sed 's/^/    /'
        if [ "${ARM_STUCK[$tag]}" -gt 0 ]; then
            echo "  --- STUCK by op ---"
            grep -aoE 'word STUCK op [0-9]+' "$log" | sort | uniq -c | sed 's/^/    /'
            grep -aE 'word STUCK' "$log" | head -16 | sed 's/^/    /'
        else
            echo "  --- no word STUCK: every published word reached want ---"
        fi
        if [ "${ARM_SOB[$tag]}" -gt 0 ]; then
            echo "  --- [h861-sob] (the discriminator) ---"
            grep -aE '\[h861-sob\]' "$log" | sed 's/^/    /' | head -24
        fi
        grep -aE 'mme-mulmat seam (ENGAGED|RETIRED|BOUND)' "$log" | sed 's/^/    /' | head -8
        echo "  last 6 lines:"; tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
    echo "  log=$log"
}

MODE="${1:-all}"
case "$MODE" in
    baseline) _run baseline 600 FENV "$FILT2" ;;
    witness)  _run witness  600 WENV "$FILT2" ;;
    noadd)    _run noadd    600 FENV "$FILT1" ;;
    all)
        # baseline first: it is the only arm that proves the defect is present.
        _run baseline 600 FENV "$FILT2"
        _run witness  600 WENV "$FILT2"
        _run noadd    600 FENV "$FILT1" ;;
    *) echo "usage: h861_probe.sh baseline|witness|noadd|all" >&2; exit 2 ;;
esac

echo "=== h861 MODE=$MODE rev=$REV DONE ==="
for t in baseline witness noadd; do
    [ -n "${ARM_RC[$t]:-}" ] || continue
    echo "  $t: rc=${ARM_RC[$t]} PASS0_0=${ARM_PASS[$t]} wordSTUCK=${ARM_STUCK[$t]}" \
         "reached=${ARM_REACHED[$t]} sob_lines=${ARM_SOB[$t]}"
done
exit 0
