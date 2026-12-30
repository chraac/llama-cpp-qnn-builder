#!/bin/bash
# h1479 L2 perplexity driver (container side). Knob GGML_GAUDI_TPC_CODE_SRAM:
# off = unset, on = 1. Args: <off|on> [tag] [label]; env PPL_BS (default 1), PPL_CHUNKS (default 4).
set -u
MODE="${1:-}"; TAG="${2:-h1479l2ppl}"; LBL="${3:-$MODE}"
case "$MODE" in off|on) ;; *) echo "bad mode" >&2; exit 2 ;; esac
[ "$TAG" = "h1479l2ppl" ] || exit 2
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
WANT_SRAM=0
if [ "$MODE" = on ]; then GENV+=("GGML_GAUDI_TPC_CODE_SRAM=1"); WANT_SRAM=1; fi
M="models/Qwen3.8-27B-q4.gguf"; [ -f "$M" ] || M="/mnt/models/Qwen3.8-27B-q4.gguf"
CH=${PPL_CHUNKS:-4}; BS=${PPL_BS:-1}
CMD=(./llama-perplexity -m "$M" -f ./h1363_ppl_corpus.txt -c 512 -b "$BS" --chunks "$CH" -ngl 99 -lm dio -v)
LOG="$OUT/h1479l2_${LBL}.${REV}.log"
echo "=== l2 ppl $MODE bs=$BS ch=$CH $(date -u +%FT%TZ) ===" > "$LOG"
echo "cmd: ${CMD[*]}" >> "$LOG"
timeout 2400 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >>"$LOG" 2>&1
rc=$?
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PMMU page fault|tpc_illegal_instruction|Compute error|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM|alloc_buffer.*failed'
ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
SRAMN=$(grep -ac 'pool=sram ' "$LOG" || true)
L10=$(grep -a 'L10 census:' "$LOG" | tail -1 | sed -n 's/.*submitted [0-9]* chunks, [0-9]* ops over [0-9]* flushes.*/&/p' | wc -l)
pass=1
[ "$rc" = 0 ] || pass=0
[ "$ATT" -gt 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
if [ "$WANT_SRAM" = 1 ]; then [ "$SRAMN" -gt 0 ] || pass=0; else [ "$SRAMN" = 0 ] || pass=0; fi
{
  echo "--- END l2 ppl $MODE bs=$BS ch=$CH rc=$rc ---"
  grep -aE "Final estimate|^\[1\]" "$LOG" | tail -2
  echo "  attest=$ATT mock=$MOCK faults=$FAULT pool_sram_loads=$SRAMN"
  echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
} | tee -a "$LOG"
[ "$pass" = 1 ]
