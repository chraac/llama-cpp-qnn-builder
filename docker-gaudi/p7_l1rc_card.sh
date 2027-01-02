#!/bin/bash
# L1 PPL root-cause card driver (container side). One binary, four knob states, paired KL vs off base.
# Arg: <TAG>  (optional NCHUNKS env default 16)
set -u
TAG="${1:-p7l1rc}"
NCH="${NCHUNKS:-16}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
SCRATCH="${RUN_LOG_PATH:-/mnt/run_logs}/l1rc_scratch"
mkdir -p "$OUT" "$SCRATCH" || exit 1
BASE="$SCRATCH/off${NCH}.bin"
trap 'rm -rf "$SCRATCH"' EXIT

echo "rev=$REV nchunks=$NCH start=$(date -u +%FT%TZ)" > "$OUT/summary.txt"
echo "libggml-gaudi.so md5=$(md5sum libggml-gaudi.so | cut -d' ' -f1) ppl_bin_md5=$(md5sum llama-perplexity | cut -d' ' -f1)" >> "$OUT/summary.txt"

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
[ -f "$M27" ] || { echo "missing model $M27" >> "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
CORPUS="./h1363_ppl_corpus.txt"
[ -f "$CORPUS" ] || { echo "missing corpus" >> "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='op not supported|GGML_ASSERT|llama-perplexity: error|prepared pass submission failed|failed reading log-probs|does not look like'

run_arm() {
    local arm="$1" u="$2" s="$3" kind="$4"
    local LOG="$OUT/full_${arm}.log"
    local EXTRA=()
    if [ "$kind" = "base" ]; then
        EXTRA=(--save-all-logits "$BASE")
    elif [ "$kind" = "kl" ]; then
        EXTRA=(--kl-divergence --kl-divergence-base "$BASE")
    fi
    echo "=== arm=$arm update=$u silu=$s kind=$kind $(date -u +%FT%TZ) ===" > "$LOG"
    timeout 1800 env "${UNSET_ARGS[@]}" "${GENV[@]}" \
        "GGML_GAUDI_CONV_UPDATE=$u" "GGML_GAUDI_CONV_SILU=$s" \
        ./llama-perplexity -m "$M27" -f "$CORPUS" -c 512 -b 1 --chunks "$NCH" -ngl 99 -lm dio -v "${EXTRA[@]}" </dev/null >> "$LOG" 2>&1
    local rc=$?
    echo "--- END arm=$arm rc=$rc $(date -u +%FT%TZ) ---" >> "$LOG"

    local ATT MOCK FAULT ERRH HITS UPD_N UPD_S EX_N EX_S UN_N pass
    ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
    HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
    UPD_N=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
    UPD_S=$(grep -ac 'kernel ggml_ssm_conv_update_f32: pool=sram' "$LOG" || true)
    EX_N=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
    EX_S=$(grep -ac 'kernel ggml_silu_exact_f32: pool=sram' "$LOG" || true)
    UN_N=$(grep -ac 'kernel ggml_unary_silu:' "$LOG" || true)

    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    case "$u$s" in
        00) [ "$UPD_N" -eq 0 ] && [ "$EX_N" -eq 0 ] || pass=0 ;;
        10) [ "$UPD_S" -gt 0 ] && [ "$EX_N" -eq 0 ] || pass=0 ;;
        01) [ "$EX_S" -gt 0 ] && [ "$UPD_N" -eq 0 ] || pass=0 ;;
        11) [ "$UPD_S" -gt 0 ] && [ "$EX_S" -gt 0 ] || pass=0 ;;
    esac
    # require knob print tokens match explicit setting
    grep -aq "GGML_GAUDI_CONV_UPDATE=$u" "$LOG" || pass=0
    grep -aq "GGML_GAUDI_CONV_SILU=$s" "$LOG" || pass=0
    if [ "$kind" = "base" ]; then
        [ -s "$BASE" ] || pass=0
        grep -aq 'Final estimate: PPL' "$LOG" || pass=0
    elif [ "$kind" = "kl" ]; then
        grep -aEq 'Mean +KLD:' "$LOG" || pass=0
        grep -aq 'Mean PPL(Q)/PPL(base)' "$LOG" || pass=0
    else
        grep -aq 'Final estimate: PPL' "$LOG" || pass=0
    fi

    echo "ARM arm=$arm u=$u s=$s kind=$kind ok=$pass rc=$rc attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH L10_hits=$HITS upd=$UPD_N upd_sram=$UPD_S silu_exact=$EX_N silu_exact_sram=$EX_S silu_unary=$UN_N" >> "$OUT/summary.txt"
    echo "done $arm ok=$pass"
}

# Fixed order pre-registered: off(base) -> up -> silu -> both -> off_end(repeat base PPL)
run_arm off16     0 0 base
run_arm up        1 0 kl
run_arm silu      0 1 kl
run_arm both      1 1 kl
run_arm off_end   0 0 ppl

nok=$(grep -ac 'ARM .* ok=1' "$OUT/summary.txt" || true)
echo "end=$(date -u +%FT%TZ) ok_arms=$nok/5" >> "$OUT/summary.txt"
if [ "$nok" = 5 ]; then
    echo "gate: HARNESS_OK" >> "$OUT/summary.txt"
    exit 0
else
    echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
    exit 1
fi
