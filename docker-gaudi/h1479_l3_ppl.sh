#!/bin/bash
# h1479 L3 perplexity driver (container side, L3 profiling tree).
# Usage: h1479_l3_ppl.sh <off|on> [tag]
set -u
MODE="${1:-}"; TAG="${2:-h1479l3}"; LBL="${3:-$MODE}"
case "$MODE" in off|on) ;; *) exit 2 ;; esac
TREE="${H1474_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt | tr -d '\r\n')"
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
WANT="GGML_GAUDI_CONV_UPDATE=(unset)"
if [ "$MODE" = on ]; then GENV+=("GGML_GAUDI_CONV_UPDATE=1"); WANT="GGML_GAUDI_CONV_UPDATE=1"; fi
M="models/Qwen3.8-27B-q4.gguf"; [ -f "$M" ] || M="/mnt/models/Qwen3.8-27B-q4.gguf"
CH=${PPL_CHUNKS:-20}; BS=${PPL_BS:-512}; CMD=(./llama-perplexity -m "$M" -f ./h1363_ppl_corpus.txt -c 512 -b "$BS" --chunks "$CH" -ngl 99 -lm dio -v)
LOG="$OUT/h1479l3_${LBL}.${REV}.log"
echo "=== ppl $MODE $(date -u +%FT%TZ) ===" > "$LOG"
echo "cmd: ${CMD[*]}" >> "$LOG"
timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >>"$LOG" 2>&1
rc=$?
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PMMU page fault|tpc_illegal_instruction|Compute error|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache'
ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
KS=$(grep -ao 'GGML_GAUDI_CONV_UPDATE=[^ ]*' "$LOG" | head -1)
UPD=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
pass=1
[ "$rc" = 0 ] || pass=0
[ "$ATT" -gt 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$KS" = "$WANT" ] || pass=0
{
  echo "--- END ppl $MODE rc=$rc ---"
  grep -aE "Final estimate|^\[1\]" "$LOG" | tail -2
  echo "  attest=$ATT mock=$MOCK faults=$FAULT knob=$KS upd_loads=$UPD"
  echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
} | tee -a "$LOG"
[ "$pass" = 1 ]
