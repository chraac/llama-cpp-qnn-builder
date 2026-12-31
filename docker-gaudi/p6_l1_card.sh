#!/bin/bash
# Phase 6 L1 (h1487) flagless card driver (container side).
# Modes: cell_silu | cell_conv
#        bench_off | bench_on | bench_empty | bench_diag_cu0
#        1b_off | 1b_on | text_off | text_on | text_empty
#        ppl_dec_off | ppl_dec_on | ppl_pre_off | ppl_pre_on
# off = CONV_UPDATE=0 & CONV_SILU=0; on = BOTH UNSET (flagless); empty = both explicitly "".
# Args: <mode> [tag=p6l1] [label=mode]
set -u
MODE="${1:-}"; TAG="${2:-p6l1}"; LABEL="${3:-$MODE}"
case "$MODE" in
    cell_silu|cell_conv|bench_off|bench_on|bench_empty|bench_diag_cu0|1b_off|1b_on|text_off|text_on|text_empty|ppl_dec_off|ppl_dec_on|ppl_pre_off|ppl_pre_on) ;;
    *) echo "bad mode $MODE" >&2; exit 2 ;;
esac
TREE="${P6_TREE:-/mnt/build_gaudi}"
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
WANT_UPD=0; WANT_SIL=0
case "$MODE" in
    bench_off|1b_off|text_off|ppl_dec_off|ppl_pre_off)
        GENV+=("GGML_GAUDI_CONV_UPDATE=0" "GGML_GAUDI_CONV_SILU=0"); WANT_UPD=0; WANT_SIL=0 ;;
    bench_on|1b_on|text_on|ppl_dec_on|ppl_pre_on)
        WANT_UPD=1; WANT_SIL=1 ;;  # both left UNSET -> flagless default ON
    bench_empty|text_empty)
        GENV+=("GGML_GAUDI_CONV_UPDATE=" "GGML_GAUDI_CONV_SILU="); WANT_UPD=1; WANT_SIL=1 ;;
    bench_diag_cu0)
        GENV+=("GGML_GAUDI_CONV_UPDATE=0"); WANT_UPD=0; WANT_SIL=1 ;;
esac

M27="models/Qwen3.8-27B-q4.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q4.gguf"
M1B="models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"; [ -f "$M1B" ] || M1B="/mnt/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
SOUT=""; SERR=""; BENCH=""; PPL_LINE=""; CELLSUM=""
case "$MODE" in
    cell_silu) CMD=(./test-gaudi-silu-exact) ;;
    cell_conv) CMD=(./test-gaudi-conv-update) ;;
    bench_*)   CMD=(./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v) ;;
    1b_*)      CMD=(./llama-bench -m "$M1B" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v) ;;
    text_*)
        CMD=(./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 64 --temp 0 -ngl 99 -lm dio -st -v)
        SOUT="$OUT/p6l1_${LABEL}.stdout.txt"; SERR="$OUT/p6l1_${LABEL}.stderr.txt" ;;
    ppl_dec_*) CMD=(./llama-perplexity -m "$M27" -f ./h1363_ppl_corpus.txt -c 512 -b 1 --chunks 4 -ngl 99 -lm dio -v) ;;
    ppl_pre_*) CMD=(./llama-perplexity -m "$M27" -f ./h1363_ppl_corpus.txt -c 512 -b 512 --chunks 20 -ngl 99 -lm dio -v) ;;
esac

LOG="$OUT/p6l1_${LABEL}.${REV}.log"
echo "=== p6l1 $MODE ($LABEL) rev=$REV $(date -u +%FT%TZ) ===" > "$LOG"
echo "cmd: ${CMD[*]}" >> "$LOG"
echo "binary_md5: $(md5sum ./libggml-gaudi.so ./llama-bench 2>/dev/null | tr '\n' ' ')" >> "$LOG"
if [ -n "$SOUT" ]; then
    timeout 1800 env "${UNSET_ARGS[@]}" "${GENV[@]}" "${CMD[@]}" </dev/null >"$SOUT" 2>"$SERR"; rc=$?
    cat "$SOUT" >>"$LOG"; echo "--- stderr ---" >>"$LOG"; cat "$SERR" >>"$LOG"
else
    timeout 1800 env "${UNSET_ARGS[@]}" "${GENV[@]}" "${CMD[@]}" </dev/null >>"$LOG" 2>&1; rc=$?
fi

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ERR_RE='op not supported|GGML_ASSERT|llama-bench: error|llama-cli: error|llama-perplexity: error|prepared pass submission failed'
ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
KNOBS=$(awk '/\[gaudi-knobs\]/ { rec = $0; on = 1; next }
    on { if ($0 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ / || $0 !~ /GGML_GAUDI_/) { on = 0; next } rec = rec $0 }
    END { print rec }' "$LOG" 2>/dev/null)
knob_tok() {
    local n=$1 t
    t=$(printf '%s' "$KNOBS" | grep -ao "${n}=[^ ]*" | head -1)
    [ -n "$t" ] || t=$(grep -ao "${n}=[^ ]*" "$LOG" | head -1)
    [ -n "$t" ] || t="${n}=(unset)"
    printf '%s' "$t"
}
KUPD=$(knob_tok GGML_GAUDI_CONV_UPDATE)
KSIL=$(knob_tok GGML_GAUDI_CONV_SILU)
PC=$(knob_tok GGML_GAUDI_PASS_CACHE)
BT=$(knob_tok GGML_GAUDI_BATCH)
HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
EXACT_N=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
EXACT_SRAM=$(grep -ac 'kernel ggml_silu_exact_f32: pool=sram' "$LOG" || true)
UNARY_N=$(grep -ac 'kernel ggml_unary_silu:' "$LOG" || true)
UPD_N=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
UPD_SRAM=$(grep -ac 'kernel ggml_ssm_conv_update_f32: pool=sram' "$LOG" || true)
BENCH=$(grep -aE 'tg256' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
PPL_LINE=$(grep -a 'Final estimate' "$LOG" | tail -1 | cut -c1-160)
CELLSUM=$(grep -a '\[H1485 SILU CELL\] summary' "$LOG" | tail -1)

pass=1
[ "$rc" = 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0

if [ "$MODE" = "cell_silu" ]; then
    printf '%s' "$CELLSUM" | grep -aq 'bar1=PASS' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'result=PASS' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'cpu_mismatches=0' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'exact_kernel_loaded=1' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'knob_off_shipped_ok=1' || pass=0
    [ "$EXACT_N" -gt 0 ] || pass=0
    [ "$UNARY_N" -gt 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
elif [ "$MODE" = "cell_conv" ]; then
    [ "$ATT" -gt 0 ] || pass=0
    grep -aq '\[  PASSED  \]' "$LOG" || pass=0
    if grep -aq '\[  FAILED  \]' "$LOG"; then pass=0; fi
else
    [ "$ATT" -gt 0 ] || pass=0
    [ "$PC" = "GGML_GAUDI_PASS_CACHE=1" ] || pass=0
    [ "$BT" = "GGML_GAUDI_BATCH=1" ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    if [ "${MODE%%_*}" = "1b" ]; then
        [ "$EXACT_N" -eq 0 ] && [ "$UPD_N" -eq 0 ] || pass=0
        [ "$WANT_UPD" = 1 ] || [ "$UPD_N" -eq 0 ] || pass=0
        echo "$BENCH" | grep -aq 'tg256' || pass=0
    elif [ "${MODE%%_*}" = "bench" ]; then
        if [ "$WANT_UPD" = 1 ]; then [ "$UPD_N" -gt 0 ] && [ "$UPD_SRAM" -gt 0 ] || pass=0; else [ "$UPD_N" -eq 0 ] || pass=0; fi
        if [ "$WANT_SIL" = 1 ]; then [ "$EXACT_N" -gt 0 ] && [ "$EXACT_SRAM" -gt 0 ] || pass=0; else [ "$EXACT_N" -eq 0 ] || pass=0; fi
        echo "$BENCH" | grep -aq 'tg256' || pass=0
    elif [ "${MODE%%_*}" = "text" ]; then
        [ -s "$SOUT" ] || pass=0
        if [ "$WANT_UPD" = 1 ]; then [ "$UPD_N" -gt 0 ] && [ "$EXACT_N" -gt 0 ] || pass=0; else [ "$UPD_N" -eq 0 ] && [ "$EXACT_N" -eq 0 ] || pass=0; fi
    else
        # ppl arms: off arms require zero L3/SILU loads, on arm requires both SRAM loads
        if [ "$MODE" = "ppl_dec_on" ] || [ "$MODE" = "ppl_pre_on" ]; then
            [ "$UPD_SRAM" -gt 0 ] && [ "$EXACT_SRAM" -gt 0 ] || pass=0
        else
            [ "$UPD_N" -eq 0 ] && [ "$EXACT_N" -eq 0 ] || pass=0
        fi
        [ -n "$PPL_LINE" ] || pass=0
    fi
fi

{
    echo "--- END $MODE ($LABEL) rc=$rc ---"
    echo "  attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH L10_hits=$HITS"
    echo "  knobs: update=$KUPD silu=$KSIL pass_cache=$PC batch=$BT"
    echo "  kernels: silu_exact=$EXACT_N silu_exact_sram=$EXACT_SRAM silu_unary=$UNARY_N conv_update=$UPD_N conv_update_sram=$UPD_SRAM"
    [ -n "$CELLSUM" ] && echo "  cell: $CELLSUM"
    [ -n "$BENCH" ] && echo "  bench: $BENCH"
    [ -n "$PPL_LINE" ] && echo "  ppl: $PPL_LINE"
    [ -n "$SOUT" ] && [ -f "$SOUT" ] && echo "  stdout_bytes=$(wc -c <"$SOUT")"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
} >> "$LOG"
tail -n 12 "$LOG"
[ "$pass" = 1 ]
