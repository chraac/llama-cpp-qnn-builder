#!/bin/bash
# L1 silicon-rounding gate card driver (container side): off and both KL vs pure-CPU base log-probs (8 chunks).
set -u
TAG="${1:-p7l1cpu}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
SCRATCH="${RUN_LOG_PATH:-/mnt/run_logs}/l1cpu_scratch"
mkdir -p "$OUT" || exit 1
BASE="$SCRATCH/cpu8.bin"
trap 'rm -rf "$SCRATCH"' EXIT

echo "rev=$REV start=$(date -u +%FT%TZ)" > "$OUT/summary.txt"
echo "libggml-gaudi.so md5=$(md5sum libggml-gaudi.so | cut -d' ' -f1)" >> "$OUT/summary.txt"
[ -f "$BASE" ] || { echo "missing base $BASE" >> "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
ls -la "$BASE" >> "$OUT/summary.txt"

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
ERR_RE='op not supported|GGML_ASSERT|llama-perplexity: error|prepared pass submission failed|failed reading log-probs|does not look like'

run_arm() {
    local arm="$1" u="$2" s="$3"
    local LOG="$OUT/full_${arm}.log"
    echo "=== arm=$arm u=$u s=$s vs CPU base $(date -u +%FT%TZ) ===" > "$LOG"
    timeout 1800 env "${UNSET_ARGS[@]}" "${GENV[@]}" \
        "GGML_GAUDI_CONV_UPDATE=$u" "GGML_GAUDI_CONV_SILU=$s" \
        ./llama-perplexity -m "$M27" -f ./h1363_ppl_corpus.txt -c 512 -b 1 --chunks 8 -ngl 99 -lm dio -v \
        --kl-divergence --kl-divergence-base "$BASE" </dev/null >> "$LOG" 2>&1
    local rc=$?
    echo "--- END arm=$arm rc=$rc $(date -u +%FT%TZ) ---" >> "$LOG"
    local ATT MOCK FAULT ERRH HITS UPD_S EX_S pass
    ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
    HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
    UPD_S=$(grep -ac 'kernel ggml_ssm_conv_update_f32: pool=sram' "$LOG" || true)
    EX_S=$(grep -ac 'kernel ggml_silu_exact_f32: pool=sram' "$LOG" || true)
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    if [ "$arm" = "off_cpu" ]; then
        [ "$UPD_S" -eq 0 ] && [ "$EX_S" -eq 0 ] || pass=0
    else
        [ "$UPD_S" -gt 0 ] && [ "$EX_S" -gt 0 ] || pass=0
    fi
    grep -aqE 'Mean +KLD:' "$LOG" || pass=0
    grep -aq 'Mean ln(PPL(Q)/PPL(base))' "$LOG" || pass=0
    echo "ARM arm=$arm u=$u s=$s ok=$pass rc=$rc attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH L10_hits=$HITS upd_sram=$UPD_S silu_exact_sram=$EX_S" >> "$OUT/summary.txt"
}

run_arm off_cpu  0 0
run_arm both_cpu 1 1

nok=$(grep -ac 'ARM .* ok=1' "$OUT/summary.txt" || true)
echo "end=$(date -u +%FT%TZ) ok_arms=$nok/2" >> "$OUT/summary.txt"
if [ "$nok" = 2 ]; then
    echo "gate: HARNESS_OK" >> "$OUT/summary.txt"
    exit 0
fi
echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
exit 1
