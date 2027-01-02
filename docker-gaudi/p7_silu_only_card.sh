#!/bin/bash
# CONV_SILU-only (CONV_UPDATE=0, CONV_SILU=1) vs off (0,0): 4 interleaved tg256 pairs (container side).
set -u
TAG="${1:-p7silu1}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1
M27="models/Qwen3.8-27B-q4.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q4.gguf"
[ -f "$M27" ] || { echo "missing model" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }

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
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='op not supported|GGML_ASSERT|llama-bench: error|failed to run|prepared pass submission failed'

run_arm() {
    local pair="$1" which="$2" s="$3"
    local LABEL="p${pair}_${which}"
    local LOG="$OUT/full_${LABEL}.log"
    timeout 900 env "${UNSET_ARGS[@]}" "${GENV[@]}" \
        "GGML_GAUDI_CONV_UPDATE=0" "GGML_GAUDI_CONV_SILU=$s" \
        ./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v </dev/null > "$LOG" 2>&1
    local rc=$?
    local ATT MOCK FAULT ERRH HITS UPD SIL_EX TG pass
    ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
    HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
    UPD=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
    SIL_EX=$(grep -ac 'kernel ggml_silu_exact_f32: pool=sram' "$LOG" || true)
    TG=$(grep -a '^|' "$LOG" | grep -a 'tg256' | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | awk -F'|' '{for(i=NF;i>=1;i--){gsub(/^ +| +$/,"",$i); if($i!=""){split($i,a," "); print a[1]; break}}}' | tr -d '\r')
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ "$UPD" -eq 0 ] || pass=0
    if [ "$which" = "off" ]; then [ "$SIL_EX" -eq 0 ] || pass=0; else [ "$SIL_EX" -gt 0 ] || pass=0; fi
    grep -aq "GGML_GAUDI_CONV_SILU=$s" "$LOG" || pass=0
    if ! printf '%s' "$TG" | grep -aqE '^[0-9]+\.[0-9]+$'; then pass=0; fi
    echo "ARM pair=$pair which=$which ok=$pass tg=$TG rc=$rc L10_hits=$HITS upd_loads=$UPD sil_sram=$SIL_EX faults=$FAULT" >> "$OUT/summary.txt"
}

for p in 1 2 3 4; do
    run_arm "$p" off 0
    run_arm "$p" silu 1
done

nok=$(grep -ac '^ARM .* ok=1 ' "$OUT/summary.txt" || true)
echo "end=$(date -u +%FT%TZ) ok_arms=$nok/8" >> "$OUT/summary.txt"
if [ "$nok" = 8 ]; then echo "gate: HARNESS_OK" >> "$OUT/summary.txt"; exit 0; fi
echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
exit 1
