#!/bin/bash
# Gate M for GGML_GAUDI_CONV_FUSED: 4 interleaved tg256 pairs + 16-ch PPL pair + 8-ch KL vs CPU ref.
# Expects pure-CPU base log-prob file at /mnt/run_logs/l1cpu_scratch/cpu8.bin (streamed by host runner).
set -u
TAG="${1:-p7csum}"
TREE="/mnt/build_gaudi"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
SCRATCH="${RUN_LOG_PATH:-/mnt/run_logs}/l1cpu_scratch"
BASE="$SCRATCH/cpu8.bin"
mkdir -p "$OUT" || exit 1
trap 'rm -rf "$SCRATCH"' EXIT

echo "rev=$REV start=$(date -u +%FT%TZ)" > "$OUT/summary.txt"
echo "libggml-gaudi.so md5=$(md5sum libggml-gaudi.so | cut -d' ' -f1)" >> "$OUT/summary.txt"
[ -f "$BASE" ] || { echo "missing $BASE" >> "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }
M27="models/Qwen3.8-27B-q4.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q4.gguf"
[ -f "$M27" ] || { echo "missing model" >> "$OUT/summary.txt"; echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"; exit 2; }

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
ERR_RE='op not supported|GGML_ASSERT|llama-bench: error|llama-perplexity: error|prepared pass submission failed|failed reading log-probs'

common_checks() {
    local LOG="$1" WANT_F="$2" KIND="$3"
    local MOCK FAULT ERRH HITS UPD_L SIL_L FUSE_S pass=1
    MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
    FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
    ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
    HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
    UPD_L=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
    SIL_L=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
    FUSE_S=$(grep -ac 'kernel ggml_ssm_conv_silu_state_f32: pool=sram' "$LOG" || true)
    # pool=hmb or sram: accept kernel load line too
    local FUSE_L; FUSE_L=$(grep -ac 'kernel ggml_ssm_conv_silu_state_f32:' "$LOG" || true)
    [ "$MOCK" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ "$UPD_L" -eq 0 ] || pass=0
    [ "$SIL_L" -eq 0 ] || pass=0
    if [ "$WANT_F" = 1 ]; then
        [ "$FUSE_L" -gt 0 ] || pass=0
    else
        [ "$FUSE_L" -eq 0 ] || pass=0
    fi
    grep -aq 'hlthunk launcher: card' "$LOG" || pass=0
    printf '%s %s %s' "$pass" "$FUSE_S" "$FUSE_L"
}

run_bench() {
    local pair="$1" which="$2" cf="$3"
    local LOG="$OUT/bench_${which}${pair}.log"
    timeout 900 env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" \
        "GGML_GAUDI_CONV_FUSED=$cf" "GGML_GAUDI_CONV_UPDATE=0" "GGML_GAUDI_CONV_SILU=0" \
        ./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v </dev/null > "$LOG" 2>&1
    local rc=$?
    local TG CC PASS CHK
    TG=$(grep -a '^|' "$LOG" | grep -a 'tg256' | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | awk -F'|' '{for(i=NF;i>=1;i--){gsub(/^ +| +$/,"",$i); if($i!=""){split($i,a," "); print a[1]; break}}}' | tr -d '\r')
    CHK=$(common_checks "$LOG" "$cf" bench)
    pass=$(echo "$CHK" | awk '{print $1}'); FUSE_S=$(echo "$CHK" | awk '{print $2}'); FUSE_L=$(echo "$CHK" | awk '{print $3}')
    [ "$rc" = 0 ] || pass=0
    printf '%s' "$TG" | grep -aqE '^[0-9]+\.[0-9]+$' || pass=0
    echo "BENCH pair=$pair which=$which ok=$pass tg=$TG fuse_loads=$FUSE_L" >> "$OUT/summary.txt"
}

# define clean ppl16 and kl runners (single combined stdout+stderr log)
ppl16_run() {
    local name="$1" cf="$2"
    local LOG="$OUT/ppl_${name}.log"
    timeout 1800 env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" \
        "GGML_GAUDI_CONV_FUSED=$cf" "GGML_GAUDI_CONV_UPDATE=0" "GGML_GAUDI_CONV_SILU=0" \
        ./llama-perplexity -m "$M27" -f ./h1363_ppl_corpus.txt -c 512 -b 1 --chunks 16 -ngl 99 -lm dio -v </dev/null > "$LOG" 2>&1
    local rc=$?
    local CHK pass
    CHK=$(common_checks "$LOG" "$cf" ppl); pass=$(echo "$CHK" | awk '{print $1}')
    [ "$rc" = 0 ] || pass=0
    grep -aq 'Final estimate: PPL' "$LOG" || pass=0
    echo "PPL16 name=$name ok=$pass rc=$rc fin=$(grep -a 'Final estimate: PPL' "$LOG" | tail -1 | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')" >> "$OUT/summary.txt"
}
kl_run() {
    local name="$1" cf="$2"
    local LOG="$OUT/kl_${name}.log"
    timeout 1800 env "${UNSET_ARGS[@]}" "${BASE_ENV[@]}" \
        "GGML_GAUDI_CONV_FUSED=$cf" "GGML_GAUDI_CONV_UPDATE=0" "GGML_GAUDI_CONV_SILU=0" \
        ./llama-perplexity -m "$M27" -f ./h1363_ppl_corpus.txt -c 512 -b 1 --chunks 8 -ngl 99 -lm dio -v \
        --kl-divergence --kl-divergence-base "$BASE" </dev/null > "$LOG" 2>&1
    local rc=$?
    local CHK pass
    CHK=$(common_checks "$LOG" "$cf" kl); pass=$(echo "$CHK" | awk '{print $1}')
    [ "$rc" = 0 ] || pass=0
    grep -aqE 'Mean +KLD:' "$LOG" || pass=0
    echo "KL name=$name ok=$pass rc=$rc" >> "$OUT/summary.txt"
}

for p in 1 2 3 4; do
    run_bench "$p" off 0
    run_bench "$p" fused 1
done
ppl16_run off16 0
ppl16_run fused16 1
kl_run off_cpu 0
kl_run fused_cpu 1

# Harness OK means all process/gate lines ok=1 (bars decided by analyzer, reported not gated here)
nok=$(grep -acE '^(BENCH|PPL16|KL) .* ok=1' "$OUT/summary.txt" || true)
echo "end=$(date -u +%FT%TZ) ok_lines=$nok/12" >> "$OUT/summary.txt"
if [ "$nok" = 12 ]; then echo "gate: HARNESS_OK" >> "$OUT/summary.txt"; exit 0; fi
echo "gate: HARNESS_FAIL" >> "$OUT/summary.txt"
exit 1
