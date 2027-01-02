#!/bin/bash
# Post-land flagless verification of GGML_GAUDI_CONV_FUSED default ON (container side).
# CONV_UPDATE and CONV_SILU are left UNSET on every arm. Only CONV_FUSED varies:
#   fl / fl16 / kl_fl : unset (flagless)
#   fl_empty          : "" (empty value)
#   off0 / off16 / kl_off0 : "0" (explicit opt-out)
set -u
TAG="${1:-p7convland}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1
MODEL="models/Qwen3.8-27B-q4.gguf"; [ -f "$MODEL" ] || MODEL="/mnt/models/Qwen3.8-27B-q4.gguf"
CORPUS="./h1363_ppl_corpus.txt"
CPU_BASE="/mnt/run_logs/l1cpu_scratch/cpu8.bin"
[ -f "$MODEL" ] || { echo "missing model" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
[ -f "$CORPUS" ] || CORPUS="/mnt/run_logs/gaudi/h1363_ppl_corpus.txt"
grep -aq 't0_us' "$TREE/libggml-gaudi.so" && { echo "lib unexpectedly has profiling t0_us" > "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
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
    "GGML_GAUDI_PASS_CACHE=1"
)
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='op not supported|GGML_ASSERT|llama-bench: error|failed to run|prepared pass submission failed|Compute error'

# mode: fl (unset), empty (""), off0 ("0")
run_common() {
    local mode="$1" LOG="$2"; shift 2
    local E=("${BASE_ENV[@]}")
    if [ "$mode" = empty ]; then E+=("GGML_GAUDI_CONV_FUSED=");
    elif [ "$mode" = off0 ]; then E+=("GGML_GAUDI_CONV_FUSED=0"); fi
    local exe="$1"; shift
    timeout 1800 env "${UNSET_ARGS[@]}" "${E[@]}" "$exe" "$@" >> "$LOG" 2>&1
}

check_arm() {
    local kind="$1" mode="$2" LOG="$3" extra_ok="$4"
    local rc_expected="${5:-0}"
    # caller passes rc via RC variable
    local RC="${LAST_RC:-0}"
    local ATT MOCK FAULT ERRH L10H FUS_L UPD_L SIL_L
    ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
    L10H=$(sed -n 's/.*L10 pass cache FINAL: \([0-9][0-9]*\) hits.*/\1/p' "$LOG" | tail -1)
    L10H=${L10H:-0}
    FUS_L=$(grep -ac 'kernel ggml_ssm_conv_silu_state_f32:' "$LOG" || true)
    UPD_L=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
    SIL_L=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
    local scope_ok=0
    if [ "$mode" = off0 ]; then
        [ "$FUS_L" = 0 ] && [ "$UPD_L" = 0 ] && scope_ok=1
    else
        [ "$FUS_L" -gt 0 ] && [ "$UPD_L" = 0 ] && [ "$SIL_L" = 0 ] && scope_ok=1
    fi
    local ok=0
    if [ "$RC" = "$rc_expected" ] && [ "$ATT" -gt 0 ] && [ "$MOCK" = 0 ] && [ "$FAULT" = 0 ] && [ "$ERRH" = 0 ] && [ "$L10H" -gt 0 ] && [ "$scope_ok" = 1 ] && [ "$extra_ok" = 1 ]; then ok=1; fi
    echo "$kind mode=$mode ok=$ok rc=$RC attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH L10_hits=$L10H fus_loads=$FUS_L upd_loads=$UPD_L sil_loads=$SIL_L extra_ok=$extra_ok" >> "$OUT/summary.txt"
}

for pair in 1 2 3 4; do
    for arm in fl off0; do
        LOG="$OUT/bench_${arm}${pair}.log"
        run_common "$arm" "$LOG" ./llama-bench -m "$MODEL" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v </dev/null
        LAST_RC=$?
        tg=$(grep -a '^|' "$LOG" | grep -a 'tg256' | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | awk -F'|' '{for(i=NF;i>=1;i--){gsub(/^ +| +$/,"",$i); if($i!=""){split($i,a," "); print a[1]; break}}}' | tr -d '\r')
        extra=0; if [ -n "$tg" ]; then extra=1; fi
        echo "TG_${arm}${pair}=$tg" >> "$OUT/summary.txt"
        check_arm BENCH "$arm" "$LOG" "$extra"
    done
done

LOG="$OUT/bench_fl_empty.log"
run_common empty "$LOG" ./llama-bench -m "$MODEL" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v </dev/null
LAST_RC=$?
tg=$(grep -a '^|' "$LOG" | grep -a 'tg256' | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | awk -F'|' '{for(i=NF;i>=1;i--){gsub(/^ +| +$/,"",$i); if($i!=""){split($i,a," "); print a[1]; break}}}' | tr -d '\r')
extra=0; if [ -n "$tg" ]; then extra=1; fi
echo "TG_fl_empty=$tg" >> "$OUT/summary.txt"
check_arm BENCH_EMPTY empty "$LOG" "$extra"

if [ -f "$CPU_BASE" ]; then
    for mode in fl off0; do
        LOG="$OUT/kl_${mode}.log"
        run_common "$mode" "$LOG" ./llama-perplexity -m "$MODEL" -f "$CORPUS" --chunks 8 -b 1 -c 512 -ngl 99 -lm dio -v --kl-divergence --kl-divergence-base "$CPU_BASE" </dev/null
        LAST_RC=$?
        extra=0; if grep -aq 'Mean    KLD:' "$LOG"; then extra=1; fi
        check_arm KL "$mode" "$LOG" "$extra"
    done
else
    echo "MISSING cpu8.bin base - cannot run KL" >> "$OUT/summary.txt"
fi

# Plain PPL16 on PPL graph topology (no -nkvo flag, matches gaudi-graph-splits.md §4c census)
for mode in fl off0; do
    tagname="off16"; [ "$mode" = fl ] && tagname="fl16"
    LOG="$OUT/ppl_${tagname}.log"
    run_common "$mode" "$LOG" ./llama-perplexity -m "$MODEL" -f "$CORPUS" --chunks 16 -b 1 -c 512 -ngl 99 -lm dio -v </dev/null
    LAST_RC=$?
    extra=0
    if grep -aq 'Final estimate: PPL' "$LOG"; then extra=1; fi
    fin=$(grep -a 'Final estimate: PPL' "$LOG" | tail -1)
    sp=$(sed -n 's/.*graph: nodes = \([0-9]*\), splits = \([0-9]*\).*/\1\/\2/p' "$LOG" | tail -1)
    echo "PPL_${tagname}=${fin} splits=${sp:-unknown}" >> "$OUT/summary.txt"
    check_arm PPL16 "$mode" "$LOG" "$extra"
done

for mode in fl off0; do
    tagname="cell_off0"; [ "$mode" = fl ] && tagname="cell_fl"
    LOG="$OUT/${tagname}.log"
    run_common "$mode" "$LOG" ./test-gaudi-conv-fused </dev/null
    LAST_RC=$?
    extra=0
    if grep -aq '\[  PASSED  \] 2 tests\.' "$LOG" && ! grep -aq 'SKIPPED\|FAILED  \]' "$LOG"; then extra=1; fi
    check_arm CELL "$mode" "$LOG" "$extra"
done

echo "end=$(date -u +%FT%TZ)" >> "$OUT/summary.txt"
nbad=$(grep -cE '^(BENCH|BENCH_EMPTY|KL|PPL16|CELL) .* ok=0' "$OUT/summary.txt" || true)
nlines=$(grep -cE '^(BENCH|BENCH_EMPTY|KL|PPL16|CELL) ' "$OUT/summary.txt" || true)
echo "ok_lines=$((nlines - nbad))/$nlines" >> "$OUT/summary.txt"
if [ "$nlines" = 15 ] && [ "$nbad" = 0 ]; then
    echo "gate: HARNESS_OK" >> "$OUT/summary.txt"
    exit 0
fi
echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
exit 1
