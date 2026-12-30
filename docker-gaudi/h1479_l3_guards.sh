#!/bin/bash
# h1479 L3 guard/text driver (runs INSIDE device container from L3 profiling tree).
# Modes: 1b_off | 1b_on | text_off | text_on ; second arg = output tag (default h1479l3).
# One arm per run_device.sh invocation. BASE env mirrors h1474_host_exposed.sh
# (BATCH=1, PASS_CACHE=1, REQUIRE_DEVICE=1, REQUIRE_LUTS=1, etc.), profile unset.
set -u
MODE="${1:-}"; TAG="${2:-h1479l3}"; LABEL="${3:-$MODE}"
case "$MODE" in 1b_off|1b_on|text_off|text_on) ;; *) echo "bad mode $MODE" >&2; exit 2 ;; esac
[ "$TAG" = "h1479l3" ] || { echo "bad tag" >&2; exit 2; }
TREE="${H1474_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k"); unset "$_k"
done
GENV=(
    "LD_LIBRARY_PATH=${TREE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_BATCH=1"
)
case "$MODE" in
    1b_on|text_on) GENV+=("GGML_GAUDI_CONV_UPDATE=1"); WANT="GGML_GAUDI_CONV_UPDATE=1" ;;
    *) WANT="GGML_GAUDI_CONV_UPDATE=(unset)" ;;
esac

case "$MODE" in
    1b_*)
        M="models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$M" ] || M="/mnt/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
        [ -f "$M" ] || { echo "1B model missing" >&2; exit 1; }
        CMD=(./llama-bench -m "$M" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        STDOUT="$OUT/h1479l3_${LABEL}.${REV}.log"
        ERRF=""
        ;;
    text_*)
        M="models/Qwen3.8-27B-q4.gguf"
        [ -f "$M" ] || M="/mnt/models/Qwen3.8-27B-q4.gguf"
        [ -f "$M" ] || { echo "27B model missing" >&2; exit 1; }
        # llama-cli -nkvo is boolean: omit it (KV offload default ON, same both arms); -c 512 mandatory
        CMD=(./llama-cli -m "$M" -c 512 -p "The capital of France is" -n 64 --temp 0 -ngl 99 -lm dio -st -v)
        STDOUT="$OUT/h1479l3_${LABEL}.stdout.txt"
        ERRF="$OUT/h1479l3_${LABEL}.stderr.txt"
        ;;
esac

LOG="$OUT/h1479l3_${LABEL}.${REV}.log"
echo "=== $MODE rev=$REV $(date -u +%FT%TZ) ===" >"$LOG"
for e in "${GENV[@]}"; do echo "  env $e" >>"$LOG"; done
echo "cmd: ${CMD[*]}" >>"$LOG"
if [ -n "$ERRF" ]; then
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >"$STDOUT" 2>"$ERRF"
    rc=$?
    cat "$STDOUT" >>"$LOG"; echo "--- stderr ---" >>"$LOG"; cat "$ERRF" >>"$LOG"
else
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >>"$LOG" 2>&1
    rc=$?
fi

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache'
ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
ERRH=$(grep -acE 'op not supported|GGML_ASSERT|llama-bench: error|prepared pass submission failed|Compute error' "$LOG" || true)
KNOBS=$(grep -a '\[gaudi-knobs\]' "$LOG" | head -1)
# note: knobs line may wrap in INFO output; search raw text for knob token as fallback
if printf '%s' "$KNOBS" | grep -aq 'GGML_GAUDI_CONV_UPDATE='; then
    KS=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_CONV_UPDATE=[^ ]*' | head -1)
else
    KS=$(grep -ao 'GGML_GAUDI_CONV_UPDATE=[^ ]*' "$LOG" | head -1)
fi
UPD=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
L10=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1)
pass=1
[ "$rc" = 0 ] || pass=0
[ "$ATT" -gt 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0
[ "$KS" = "$WANT" ] || pass=0
case "$MODE" in
    1b_*) BENCH=$(grep -aE 'tg256' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r'); echo "$BENCH" | grep -aq 'tg256' || pass=0 ;;
    text_*) [ -s "$STDOUT" ] || pass=0 ;;
esac
if [ "$MODE" = "1b_off" ] || [ "$MODE" = "text_off" ]; then [ "$UPD" -eq 0 ] || pass=0; fi
if [ "$MODE" = "text_on" ]; then [ "$UPD" -gt 0 ] || pass=0; fi
{
    echo "--- END $MODE rc=$rc ---"
    echo "  attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH upd_loads=$UPD knob=$KS want=$WANT"
    echo "  L10: ${L10:-none}"
    if [ -n "${BENCH:-}" ]; then echo "  bench: $BENCH"; fi
    if [ -n "$ERRF" ] && [ -f "$STDOUT" ]; then echo "  stdout_sha256: $(sha256sum "$STDOUT" | cut -d' ' -f1) bytes=$(wc -c <"$STDOUT")"; fi
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
} >>"$LOG"
tail -n 12 "$LOG"
[ "$pass" = 1 ]
