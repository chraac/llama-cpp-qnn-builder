#!/bin/bash
# h1485 silu lane: container-side driver for the model-free card cell, the
# 27B Q4 model A/B, the 1B guard, greedy text, profiling CSV and PPL arms.
#
# Modes:
#   cell                 standalone model-free cell ./test-gaudi-silu-exact
#                        (value bar: exact dev SILU vs ggml-cpu's own SILU;
#                         claim path; the cell manages its own knobs)
#   27B Q4 (llama-bench -m Qwen3.8-27B-q4.gguf -p 0 -n 256 -r 1 -ngl 99
#          -nkvo 0 -lm dio -v):
#     bench_l3_off        CONV_UPDATE unset, CONV_SILU unset
#     bench_l3_only       CONV_UPDATE=1,     CONV_SILU unset   (A/B control)
#     bench_l3_silu_on    CONV_UPDATE=1,     CONV_SILU=1       (A/B arm)
#     bench_silu_only     CONV_UPDATE unset, CONV_SILU=1       (isolation arm)
#     bench_l3_silu_empty CONV_UPDATE=1,     CONV_SILU=        (empty == OFF)
#   1B Q4 guard (Meta-Llama-3.2-1B-Instruct-Q4_0, same llama-bench flags):
#    1b_l3_off | 1b_l3_only | 1b_l3_silu_on | 1b_silu_only
#   greedy text (llama-cli -m Qwen3.8-27B-q4.gguf -c 512 -p "The capital of
#          France is" -n 64 --temp 0 -ngl 99 -lm dio -st -v, NO -nkvo):
#     text_l3_off | text_l3_only | text_l3_silu_on
#   profiling CSV (GGML_GAUDI_PROFILE=<csv>; needs the profiling tree):
#     csv_l3_off | csv_l3_only | csv_l3_silu_on
#   decode perplexity (llama-perplexity -b 1 --chunks 4 default; corpus
#          ./h1363_ppl_corpus.txt; PPL_BS / PPL_CHUNKS override):
#     ppl_l3_off | ppl_l3_only | ppl_l3_silu_on
#   args: MODE [TAG] [LABEL]; TAG must be h1485silu.
#
# Arms (cleared from the inherited environment first; set only here):
#   *_l3_off     : neither knob
#   *_l3_only    : GGML_GAUDI_CONV_UPDATE=1
#   *_l3_silu_on : GGML_GAUDI_CONV_UPDATE=1 GGML_GAUDI_CONV_SILU=1
#   *_silu_only  : GGML_GAUDI_CONV_SILU=1
#   *_silu_empty : GGML_GAUDI_CONV_UPDATE=1 GGML_GAUDI_CONV_SILU= (empty)
# Base regime mirrors h1484_bias_card.sh / h1479_l3_guards.sh: LAUNCH=hlthunk,
# KERNEL_PATH=$TREE/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1, PASS_CACHE=1,
# SET_ROWS_STRIDED=1, GGML_GAUDI_BATCH=1 on every bench/1b/text/csv/ppl arm.
# Logs: ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1485silu/h1485silu_<label>.<rev>.log
# CSVs: ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1485silu/h1485silu_prof_<label>.<rev>.csv
#
# Engagement gate (run log grep):
#   cell: '[H1485 SILU CELL] summary ... exact_kernel_loaded=1
#          knob_off_shipped_ok=1 cpu_mismatches=0 det_diff=0 bar1=PASS
#          result=PASS' + kernel-load lines ggml_silu_exact_f32,
#          ggml_ssm_conv_update_f32, ggml_unary_silu
#   conv_silu on  (l3_silu_on, silu_only): [gaudi-knobs] CONV_SILU=1 and
#          'kernel ggml_silu_exact_f32'; conv_silu off arms: no
#          ggml_silu_exact_f32 load
#   conv_update on (l3_only, l3_silu_on, l3_silu_empty): CONV_UPDATE=1 and
#          'kernel ggml_ssm_conv_update_f32'; l3_off / silu_only: no update load
#   1B arms: no ggml_silu_exact_f32 load and no ggml_ssm_conv_update_f32 load
#   every bench/1b arm: a tg256 row; text: non-empty stdout; csv: pass/graph/
#   op/token/gap/copy rows; ppl: Final estimate line.
# Gate PASS also needs rc 0, hlthunk attestation (non-cell), no mock/fault/
# error lines, L10 pass cache hits > 0, PASS_CACHE=1 and BATCH=1 knobs.
set -u
MODE="${1:-}"; TAG="${2:-h1485silu}"; LABEL="${3:-$MODE}"
case "$MODE" in
    cell|bench_l3_off|bench_l3_only|bench_l3_silu_on|bench_silu_only|bench_l3_silu_empty|\
    1b_l3_off|1b_l3_only|1b_l3_silu_on|1b_silu_only|\
    text_l3_off|text_l3_only|text_l3_silu_on|\
    csv_l3_off|csv_l3_only|csv_l3_silu_on|\
    ppl_l3_off|ppl_l3_only|ppl_l3_silu_on) ;;
    *) echo "bad mode '$MODE'" >&2; exit 2 ;;
esac
[ "$TAG" = "h1485silu" ] || { echo "bad tag '$TAG'" >&2; exit 2; }

TREE="${H1485_SILU_TREE:-${H1474_TREE:-/mnt/build_gaudi}}"
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"; [ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1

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
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_BATCH=1"
)
GENV=("${BASE_ENV[@]}")

# arm knobs
WANT_UPD="GGML_GAUDI_CONV_UPDATE=(unset)"
WANT_SIL="GGML_GAUDI_CONV_SILU=(unset)"
case "$MODE" in
    *_l3_only)       GENV+=("GGML_GAUDI_CONV_UPDATE=1"); WANT_UPD="GGML_GAUDI_CONV_UPDATE=1" ;;
    *_l3_silu_on)    GENV+=("GGML_GAUDI_CONV_UPDATE=1" "GGML_GAUDI_CONV_SILU=1")
                     WANT_UPD="GGML_GAUDI_CONV_UPDATE=1"; WANT_SIL="GGML_GAUDI_CONV_SILU=1" ;;
    *_silu_only)     GENV+=("GGML_GAUDI_CONV_SILU=1"); WANT_SIL="GGML_GAUDI_CONV_SILU=1" ;;
    *_l3_silu_empty) GENV+=("GGML_GAUDI_CONV_UPDATE=1" "GGML_GAUDI_CONV_SILU=")
                     WANT_UPD="GGML_GAUDI_CONV_UPDATE=1"; WANT_SIL="GGML_GAUDI_CONV_SILU=(empty)" ;;
esac

M27="models/Qwen3.8-27B-q4.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q4.gguf"
M1B="models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"; [ -f "$M1B" ] || M1B="/mnt/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
CSV=""
SOUT=""; SERR=""
EXTRA_ENV=()

case "$MODE" in
    cell)
        CMD=(./test-gaudi-silu-exact)
        LOG="$OUT/h1485silu_${LABEL}.${REV}.log" ;;
    bench_*|csv_*)
        [ -f "$M27" ] || { echo "27B model missing ($M27)" >&2; exit 1; }
        CMD=(./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        LOG="$OUT/h1485silu_${LABEL}.${REV}.log" ;;
    1b_*)
        [ -f "$M1B" ] || { echo "1B model missing ($M1B)" >&2; exit 1; }
        CMD=(./llama-bench -m "$M1B" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        LOG="$OUT/h1485silu_${LABEL}.${REV}.log" ;;
    text_*)
        [ -f "$M27" ] || { echo "27B model missing ($M27)" >&2; exit 1; }
        # llama-cli -nkvo is boolean: omit it (same both arms); -c 512 mandatory
        CMD=(./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 64 --temp 0 -ngl 99 -lm dio -st -v)
        LOG="$OUT/h1485silu_${LABEL}.${REV}.log"
        SOUT="$OUT/h1485silu_${LABEL}.stdout.txt"; SERR="$OUT/h1485silu_${LABEL}.stderr.txt" ;;
    ppl_*)
        [ -f "$M27" ] || { echo "27B model missing ($M27)" >&2; exit 1; }
        [ -f ./h1363_ppl_corpus.txt ] || { echo "PPL corpus missing (./h1363_ppl_corpus.txt)" >&2; exit 1; }
        PPL_BS="${PPL_BS:-}"; PPL_CHUNKS="${PPL_CHUNKS:-}"
        case "$LABEL" in
            ppl_pre*) PPL_BS="${PPL_BS:-512}"; PPL_CHUNKS="${PPL_CHUNKS:-20}" ;;
            *)        PPL_BS="${PPL_BS:-1}";   PPL_CHUNKS="${PPL_CHUNKS:-4}" ;;
        esac
        CMD=(./llama-perplexity -m "$M27" -f ./h1363_ppl_corpus.txt -c 512 -b "$PPL_BS"
             --chunks "$PPL_CHUNKS" -ngl 99 -lm dio -v)
        LOG="$OUT/h1485silu_${LABEL}.${REV}.log" ;;
esac

if [ "${MODE%%_*}" = "csv" ]; then
    perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
    if [ "$perf_n" -le 0 ]; then
        echo "h1485: $MODE needs the profiling tree (libggml-gaudi.so lacks PERF_LOGGER)" >&2
        exit 1
    fi
    CSV="$OUT/h1485silu_prof_${LABEL}.${REV}.csv"
    rm -f "$CSV"
    EXTRA_ENV+=("GGML_GAUDI_PROFILE=$CSV")
fi

echo "=== $MODE ($LABEL) rev=$REV $(date -u +%FT%TZ) tree=$TREE ===" > "$LOG"
echo "cmd: ${CMD[*]}" >> "$LOG"
echo "knob_want: update=$WANT_UPD silu=$WANT_SIL" >> "$LOG"
echo "binary_md5: $(md5sum ./libggml-gaudi.so ./test-gaudi-silu-exact ./llama-bench 2>/dev/null | tr '\n' ' ')" >> "$LOG"
for e in "${GENV[@]}" "${EXTRA_ENV[@]}"; do echo "  env $e" >> "$LOG"; done
echo "--- BEGIN $MODE ---" >> "$LOG"

if [ -n "$SOUT" ]; then
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} "${CMD[@]}" </dev/null >"$SOUT" 2>"$SERR"
    rc=$?
    cat "$SOUT" >>"$LOG"; echo "--- stderr ---" >>"$LOG"; cat "$SERR" >>"$LOG"
else
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} "${CMD[@]}" </dev/null >>"$LOG" 2>&1
    rc=$?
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
# fallbacks: the tokens directly in the log (the knobs line may wrap)
knob_tok() { # <NAME>; prints NAME=value or NAME=(unset)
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
L10=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | cut -c1-200)

EXACT_N=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
UNARY_N=$(grep -ac 'kernel ggml_unary_silu:' "$LOG" || true)
UPD_N=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
CONV_N=$(grep -ac 'kernel ggml_ssm_conv_f32:' "$LOG" || true)

BENCH=$(grep -aE 'tg256' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
CELLSUM=$(grep -a '\[H1485 SILU CELL\] summary' "$LOG" | tail -1)
CELLROWS=$(grep -ac '\[H1485 SILU CELL\] row=' "$LOG" || true)
PPL_LINE=$(grep -aE 'Final estimate' "$LOG" | tail -1 | cut -c1-160)
TEXT_SHA=""
[ -n "$SOUT" ] && [ -f "$SOUT" ] && TEXT_SHA="$(sha256sum "$SOUT" | cut -d' ' -f1)"

p_rows=0 g_rows=0 o_rows=0 t_rows=0 gap_rows=0 copy_rows=0
if [ -n "$CSV" ] && [ -f "$CSV" ]; then
    p_rows=$(grep -ac '^pass,' "$CSV" || true)
    g_rows=$(grep -ac '^graph,' "$CSV" || true)
    o_rows=$(grep -ac '^op,' "$CSV" || true)
    t_rows=$(grep -ac '^token,' "$CSV" || true)
    gap_rows=$(grep -ac '^gap,' "$CSV" || true)
    copy_rows=$(grep -ac '^copy,' "$CSV" || true)
fi

pass=1
[ "$rc" = 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0

if [ "$MODE" = "cell" ]; then
    [ "$CELLROWS" -ge 4 ] || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'cpu_mismatches=0' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'mismatches=0' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'det_diff=0' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'exact_kernel_loaded=1' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'knob_off_shipped_ok=1' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'bar1=PASS' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'result=PASS' || pass=0
    [ "$EXACT_N" -gt 0 ] || pass=0
    [ "$UNARY_N" -gt 0 ] || pass=0
    [ "$UPD_N" -gt 0 ] || pass=0
else
    [ "$ATT" -gt 0 ] || pass=0
    [ "$PC" = "GGML_GAUDI_PASS_CACHE=1" ] || pass=0
    [ "$BT" = "GGML_GAUDI_BATCH=1" ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ "$KUPD" = "$WANT_UPD" ] || pass=0
    [ "$KSIL" = "$WANT_SIL" ] || pass=0
    # kernel attribution
    if [ "${MODE%%_*}" = "1b" ]; then
        # 1B guard: the claim never fires (no SSM_CONV / delta tower); the
        # 1B graph is unchanged — neither device body may load on any arm
        [ "$EXACT_N" -eq 0 ] || pass=0
        [ "$UPD_N" -eq 0 ] || pass=0
    else
        case "$WANT_SIL" in
            "GGML_GAUDI_CONV_SILU=1") [ "$EXACT_N" -gt 0 ] || pass=0 ;;
            *) [ "$EXACT_N" -eq 0 ] || pass=0 ;;
        esac
        case "$WANT_UPD" in
            "GGML_GAUDI_CONV_UPDATE=1") [ "$UPD_N" -gt 0 ] || pass=0 ;;
            *) [ "$UPD_N" -eq 0 ] || pass=0 ;;
        esac
    fi
    case "$MODE" in
        bench_*|1b_*)
            echo "$BENCH" | grep -aq 'tg256' || pass=0 ;;
        text_*)
            [ -s "$SOUT" ] || pass=0 ;;
        csv_*)
            [ "$p_rows" -gt 0 ] || pass=0
            [ "$g_rows" -gt 0 ] || pass=0
            [ "$o_rows" -gt 0 ] || pass=0
            [ "$t_rows" -ge 2 ] || pass=0
            [ "$gap_rows" -gt 0 ] || pass=0
            [ "$copy_rows" -gt 0 ] || pass=0 ;;
        ppl_*)
            [ -n "$PPL_LINE" ] || pass=0 ;;
    esac
fi

{
    echo "--- END $MODE ($LABEL) rc=$rc ---"
    echo "  attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH L10_hits=$HITS"
    echo "  knobs: update=$KUPD silu=$KSIL pass_cache=$PC batch=$BT want_update=$WANT_UPD want_silu=$WANT_SIL"
    echo "  kernels: silu_exact=$EXACT_N silu_unary=$UNARY_N conv_update=$UPD_N conv_f32=$CONV_N"
    [ -n "$CELLSUM" ] && echo "  cell: $CELLSUM"
    [ -n "$BENCH" ] && echo "  bench: $BENCH"
    [ -n "$CSV" ] && echo "  csv: $CSV pass=$p_rows graph=$g_rows op=$o_rows token=$t_rows gap=$gap_rows copy=$copy_rows"
    [ -n "$PPL_LINE" ] && echo "  ppl: $PPL_LINE"
    [ -n "$SOUT" ] && echo "  stdout_sha256: ${TEXT_SHA:-none} bytes=$(wc -c <"$SOUT" 2>/dev/null || echo 0)"
    echo "  L10: ${L10:-(missing)}"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
} | tee -a "$LOG"
[ "$pass" = 1 ]
