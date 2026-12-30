# h1479 L2 FLAGLESS default-ON gate driver (container side). off=knob "0", on=knob UNSET, bench_empty=knob "".
#!/bin/bash
# h1479 L2 model A/B driver (container side, L2 tree). Knob GGML_GAUDI_TPC_CODE_SRAM (set_not_zero):
# off = unset, on = 1. Modes: bench_off|bench_on (27B Q4 tg256), 1b_off|1b_on (1B guard), text_off|text_on.
# Args: <mode> [tag=h1479l2q8] [label=$MODE]. BASE env mirrors h1474 base incl. GGML_GAUDI_BATCH=1; no PROFILE.
set -u
MODE="${1:-}"; TAG="${2:-h1479l2q8}"; LABEL="${3:-$MODE}"
case "$MODE" in bench_off|bench_on|bench_empty|1b_off|1b_on|text_off|text_on) ;; *) echo "bad mode" >&2; exit 2 ;; esac
[ "$TAG" = "h1479l2q8" ] || exit 2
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
# flagless gate: off = explicit "0", on = UNSET (flagless), bench_empty = explicitly empty (compose forward)
case "$MODE" in
    *_off)      GENV+=("GGML_GAUDI_TPC_CODE_SRAM=0"); WANT="GGML_GAUDI_TPC_CODE_SRAM=0" ;;
    bench_empty) GENV+=("GGML_GAUDI_TPC_CODE_SRAM="); WANT="GGML_GAUDI_TPC_CODE_SRAM=" ;;
    *)           WANT="GGML_GAUDI_TPC_CODE_SRAM=(unset)" ;;
esac

M27="models/Qwen3.8-27B-q8.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q8.gguf"; [ -f "$M27" ] || M27="/mnt/build_gaudi/models/Qwen3.8-27B-q8.gguf"
case "$MODE" in
    bench_*)
        CMD=(./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        LOG="$OUT/h1479l2q8_${LABEL}.${REV}.log"; SOUT=""; SERR="" ;;
    1b_*)
        M="models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"; [ -f "$M" ] || M="/mnt/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"; [ -f "$M" ] || M="/mnt/build_gaudi/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
        CMD=(./llama-bench -m "$M" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        LOG="$OUT/h1479l2q8_${LABEL}.${REV}.log"; SOUT=""; SERR="" ;;
    text_*)
        CMD=(./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 64 --temp 0 -ngl 99 -lm dio -st -v)
        LOG="$OUT/h1479l2q8_${LABEL}.${REV}.log"
        SOUT="$OUT/h1479l2q8_${LABEL}.stdout.txt"; SERR="$OUT/h1479l2q8_${LABEL}.stderr.txt" ;;
esac

echo "=== $MODE ($LABEL) rev=$REV $(date -u +%FT%TZ) ===" > "$LOG"
echo "cmd: ${CMD[*]}" >> "$LOG"
if [ -n "$SOUT" ]; then
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >"$SOUT" 2>"$SERR"; rc=$?
    cat "$SOUT" >>"$LOG"; echo "--- stderr ---" >>"$LOG"; cat "$SERR" >>"$LOG"
else
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >>"$LOG" 2>&1; rc=$?
fi

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
ERRH=$(grep -acE 'op not supported|GGML_ASSERT|llama-bench: error|prepared pass submission failed' "$LOG" || true)
KNOBS=$(grep -a '\[gaudi-knobs\]' "$LOG" | head -1)
pc=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_PASS_CACHE=[^ ]*' | head -1)
bt=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)
KS=$(grep -ao 'GGML_GAUDI_TPC_CODE_SRAM=[^ ]*' "$LOG" | head -1)
SRAMN=$(grep -ac 'pool=sram ' "$LOG" || true)
HBMC=$(grep -ac 'pool=hbm_shared ' "$LOG" || true)
HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
BENCH=$(grep -aE 'tg256' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
pass=1
[ "$rc" = 0 ] || pass=0
[ "$ATT" -gt 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0
[ "$pc" = "GGML_GAUDI_PASS_CACHE=1" ] || pass=0
[ "$bt" = "GGML_GAUDI_BATCH=1" ] || pass=0
[ "$HITS" -gt 0 ] || pass=0
case "$MODE" in
    *_on|bench_empty) [ "$SRAMN" -gt 0 ] || pass=0 ;;
    *_off)            [ "$SRAMN" -eq 0 ] || pass=0 ;;
esac
if [ "${MODE%%_*}" != "text" ]; then echo "$BENCH" | grep -aq 'tg256' || pass=0; else [ -s "$SOUT" ] || pass=0; fi
{
    echo "--- END $LABEL rc=$rc ---"
    echo "  attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH pool_sram_loads=$SRAMN pool_hbm_loads=$HBMC L10_hits=$HITS"
    echo "  knobs: pc=$pc batch=$bt sram_knob=$KS (want pool attestation)"
    [ -n "$BENCH" ] && echo "  bench: $BENCH"
    [ -n "$SOUT" ] && [ -f "$SOUT" ] && echo "  stdout_bytes=$(wc -c <"$SOUT")"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
} >>"$LOG"
tail -n 8 "$LOG"
[ "$pass" = 1 ]
