#!/bin/bash
# Fused CONV_FUSED Phase-5-style Tables 1-4 profiling card driver (container side).
# Two configs (off: CONV_FUSED=0, fused: CONV_FUSED=1; CONV_UPDATE=CONV_SILU=0) x four carriers each.
set -u
TAG="${1:-p7fusedprof}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1
MODEL="models/Qwen3.8-27B-q4.gguf"; [ -f "$MODEL" ] || MODEL="/mnt/models/Qwen3.8-27B-q4.gguf"
[ -f "$MODEL" ] || { echo "missing model" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
grep -aq 't0_us' "$TREE/libggml-gaudi.so" && grep -aq 'Gaudi Timings:' "$TREE/libggml-gaudi.so" || { echo "lib lacks profiling spans (t0_us/Gaudi Timings)" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
grep -aq 'ssm_conv_silu_state_f32' "$TREE/libggml-gaudi.so" || { echo "lib lacks fused kernel name" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
for so in libggml-gaudi.so libggml-gaudi.so.1 libggml-gaudi.so.1.3.0; do
    [ -f "$so" ] && [ ! -L "$so" ] || { echo "non-regular $so" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
done

echo "rev=$REV start=$(date -u +%FT%TZ)" > "$OUT/summary.txt"
echo "libggml-gaudi.so md5=$(md5sum libggml-gaudi.so | cut -d' ' -f1) llama-bench md5=$(md5sum llama-bench | cut -d' ' -f1)" >> "$OUT/summary.txt"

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
    "GGML_GAUDI_PERF_LOGGER=1"
    "GGML_GAUDI_PERF_LOGGER_FREQUENCY=1"
    "GGML_GAUDI_OP_TRACE=1"
)
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='op not supported|GGML_ASSERT|llama-bench: error|failed to run|prepared pass submission failed'

run_one() {
    local name="$1" f="$2" pc="$3" bc="$4" q8="$5"
    local LOG="$OUT/${name}.log" CSV="$OUT/prof_${name}.csv"
    local E=("${BASE_ENV[@]}" "GGML_GAUDI_CONV_FUSED=$f" "GGML_GAUDI_CONV_UPDATE=0" "GGML_GAUDI_CONV_SILU=0"
             "GGML_GAUDI_PASS_CACHE=$pc" "GGML_GAUDI_PROFILE=$CSV")
    [ "$bc" != "-" ] && E+=("GGML_GAUDI_BATCH_CHUNKS=$bc")
    [ "$q8" = 1 ] && E+=("GGML_GAUDI_Q8_TRACE=1")
    echo "=== arm=$name f=$f pc=$pc bc=$bc q8=$q8 $(date -u +%FT%TZ) ===" > "$LOG"
    timeout 1800 env "${UNSET_ARGS[@]}" "${E[@]}" \
        ./llama-bench -m "$MODEL" -p 0 -n 32 -r 1 -ngl 99 -nkvo 0 -lm dio -v >> "$LOG" 2>&1
    local rc=$?
    echo "--- END $name rc=$rc ---" >> "$LOG"
    local ATT MOCK FAULT ERRH PC_OBJ BC_OBJ PASS_N G_TIMES
    ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
    PASS_N=$(grep -ac '^\[gaudi-pass\] ' "$LOG" || true)
    G_TIMES=$(grep -ac '^Gaudi Timings:' "$LOG" || true)
    local UPD_L SIL_L FUS_L CON_L
    UPD_L=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
    SIL_L=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
    FUS_L=$(grep -ac 'kernel ggml_ssm_conv_silu_state_f32:' "$LOG" || true)
    CON_L=$(grep -ac 'kernel ggml_concat_f32:' "$LOG" || true)
    PC_OBJ=1
    if [ "$f" = 0 ]; then
        [ "$FUS_L" -eq 0 ] && [ "$UPD_L" -eq 0 ] && [ "$SIL_L" -eq 0 ] || PC_OBJ=0
    else
        [ "$FUS_L" -gt 0 ] && [ "$UPD_L" -eq 0 ] && [ "$SIL_L" -eq 0 ] || PC_OBJ=0
    fi
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$PC_OBJ" = 1 ] || pass=0
    [ -s "$CSV" ] || pass=0
    grep -aq '^op,' "$CSV" || pass=0
    grep -aq '^pass,' "$CSV" || pass=0
    grep -aq '^graph,' "$CSV" || pass=0
    [ "$PASS_N" -gt 0 ] || pass=0
    [ "$G_TIMES" -gt 0 ] || pass=0
    grep -aq 'tg32' "$LOG" || pass=0
    echo "ARM arm=$name ok=$pass rc=$rc attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH pass_lines=$PASS_N gtimes=$G_TIMES fus_loads=$FUS_L upd_loads=$UPD_L sil_loads=$SIL_L con_loads=$CON_L csv_bytes=$(wc -c < "$CSV" 2>/dev/null || echo 0)" >> "$OUT/summary.txt"
}

for cfg in off fused; do
    if [ "$cfg" = off ]; then f=0; else f=1; fi
    run_one "${cfg}_p"  "$f" 1  -  0
    run_one "${cfg}_p0" "$f" 0  -  1
    run_one "${cfg}_o"  "$f" 1  1  1
    run_one "${cfg}_o0" "$f" 0  1  1
done

nok=$(grep -ac 'ARM .* ok=1' "$OUT/summary.txt" || true)
echo "end=$(date -u +%FT%TZ) ok_arms=$nok/8" >> "$OUT/summary.txt"
if [ "$nok" = 8 ]; then
    echo "gate: HARNESS_OK" >> "$OUT/summary.txt"
    exit 0
fi
echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
exit 1
