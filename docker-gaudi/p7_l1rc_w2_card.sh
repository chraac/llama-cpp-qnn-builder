#!/bin/bash
# L1 PPL root-cause window 2 (container side): up repeat determinism + generic device conv isolation.
# Arg: <TAG>
set -u
TAG="${1:-p7l1rcw2}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1

echo "rev=$REV start=$(date -u +%FT%TZ)" > "$OUT/summary.txt"
echo "libggml-gaudi.so md5=$(md5sum libggml-gaudi.so | cut -d' ' -f1)" >> "$OUT/summary.txt"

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
M27="models/Qwen3.8-27B-q4.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q4.gguf"
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='op not supported|GGML_ASSERT|llama-perplexity: error|prepared pass submission failed'

run_arm() {
    local arm="$1" u="$2" s="$3" cd="$4"
    local LOG="$OUT/full_${arm}.log"
    echo "=== arm=$arm u=$u s=$s concat_decode=$cd $(date -u +%FT%TZ) ===" > "$LOG"
    timeout 1800 env "${UNSET_ARGS[@]}" "${GENV[@]}" \
        "GGML_GAUDI_CONV_UPDATE=$u" "GGML_GAUDI_CONV_SILU=$s" "GGML_GAUDI_CONCAT_DECODE=$cd" \
        ./llama-perplexity -m "$M27" -f ./h1363_ppl_corpus.txt -c 512 -b 1 --chunks 16 -ngl 99 -lm dio -v </dev/null >> "$LOG" 2>&1
    local rc=$?
    echo "--- END arm=$arm rc=$rc $(date -u +%FT%TZ) ---" >> "$LOG"

    local ATT MOCK FAULT ERRH HITS UPD_S EX_N GEN_N pass
    ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
    HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
    UPD_S=$(grep -ac 'kernel ggml_ssm_conv_update_f32: pool=sram' "$LOG" || true)
    EX_N=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
    GEN_N=$(grep -ac 'kernel ggml_ssm_conv_f32:' "$LOG" || true)

    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ "$EX_N" -eq 0 ] || pass=0
    if [ "$arm" = "up_rep" ]; then
        [ "$UPD_S" -gt 0 ] || pass=0
    else
        [ "$UPD_S" -eq 0 ] || pass=0
        [ "$GEN_N" -gt 0 ] || pass=0
    fi
    grep -aq 'Final estimate: PPL' "$LOG" || pass=0
    echo "ARM arm=$arm u=$u s=$s cd=$cd ok=$pass rc=$rc attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH L10_hits=$HITS upd_sram=$UPD_S silu_exact=$EX_N ssm_conv_generic=$GEN_N" >> "$OUT/summary.txt"
}

run_arm up_rep 1 0 0
run_arm gconv  0 0 1

nok=$(grep -ac 'ARM .* ok=1' "$OUT/summary.txt" || true)
echo "end=$(date -u +%FT%TZ) ok_arms=$nok/2" >> "$OUT/summary.txt"
if [ "$nok" = 2 ]; then
    echo "gate: HARNESS_OK" >> "$OUT/summary.txt"
    exit 0
fi
echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
exit 1
