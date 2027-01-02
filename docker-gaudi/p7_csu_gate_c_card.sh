#!/bin/bash
# Gate C model-free card cell for GGML_GAUDI_CONV_FUSED (container side).
set -u
TAG="${1:-p7csuc}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1
[ -x ./test-gaudi-conv-fused ] || chmod +x ./test-gaudi-conv-fused
[ -f kernels/ssm_conv_silu_state_f32_gaudi2.o ] || { echo "missing kernel .o" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }

echo "rev=$REV start=$(date -u +%FT%TZ)" > "$OUT/summary.txt"
echo "libggml-gaudi.so md5=$(md5sum libggml-gaudi.so | cut -d' ' -f1) fused_o_md5=$(md5sum kernels/ssm_conv_silu_state_f32_gaudi2.o | cut -d' ' -f1)" >> "$OUT/summary.txt"

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k"); unset "$_k"
done
BASE_ENV=(
    "LD_LIBRARY_PATH=${TREE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_BATCH=1"
    "GGML_GAUDI_PASS_CACHE=1"
)
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'

run_cell() {
    local arm="$1" cf="$2"
    local LOG="$OUT/cell_${arm}.log"
    timeout 600 env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" \
        "GGML_GAUDI_CONV_FUSED=$cf" "GGML_GAUDI_CONV_UPDATE=0" "GGML_GAUDI_CONV_SILU=0" \
        ./test-gaudi-conv-fused > "$LOG" 2>&1
    local rc=$?
    local NPAS NFAIL NSKIP ATT MOCK FAULT CSU_L CPY_L SIL_L UPD_L CAT_L L10H CSU_SUM pass
    NPAS=$(grep -ac '\[       OK \]' "$LOG" || true)
    NFAIL=$(grep -ac '\[  FAILED  \]' "$LOG" || true)
    NSKIP=$(grep -ac '\[  SKIPPED \]' "$LOG" || true)
    ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    CSU_L=$(grep -ac 'kernel ggml_ssm_conv_silu_state_f32:' "$LOG" || true)
    CPY_L=$(grep -ac 'kernel ggml_copy_packed_f32_sqz0probe:' "$LOG" || true)
    SIL_L=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
    UPD_L=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
    CAT_L=$(grep -ac 'kernel ggml_concat_f32:' "$LOG" || true)
    L10H=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); L10H=${L10H:-0}
    CSU_SUM=$(grep -a '\[CSU CELL\]' "$LOG" | tail -1)
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$NPAS" = 2 ] || pass=0
    [ "$NFAIL" = 0 ] || pass=0
    [ "$NSKIP" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    if [ "$arm" = "fused" ]; then
        [ "$CSU_L" -gt 0 ] || pass=0
        [ "$CPY_L" -eq 0 ] || pass=0
        [ "$SIL_L" -eq 0 ] || pass=0
        [ "$UPD_L" -eq 0 ] || pass=0
        [ "$CAT_L" -gt 0 ] || pass=0
    else
        [ "$CSU_L" -eq 0 ] || pass=0
    fi
    echo "ARM arm=$arm cf=$cf ok=$pass rc=$rc npas=$NPAS nfail=$NFAIL nskip=$NSKIP attest=$ATT faults=$FAULT csu_loads=$CSU_L copy_packed_loads=$CPY_L sil_exact_loads=$SIL_L ssm_update_loads=$UPD_L concat_loads=$CAT_L L10_hits=$L10H" >> "$OUT/summary.txt"
    [ -n "$CSU_SUM" ] && echo "  $CSU_SUM" >> "$OUT/summary.txt"
}

run_cell fused 1
run_cell off   0

nok=$(grep -ac '^ARM .* ok=1 ' "$OUT/summary.txt" || true)
if [ "$nok" = 2 ]; then echo "gate: HARNESS_OK" >> "$OUT/summary.txt"; exit 0; fi
echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
exit 1
