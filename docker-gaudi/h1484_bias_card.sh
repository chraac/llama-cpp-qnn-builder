# h1484 bias-xp lane: container-side driver for the model-free card cell and
# the 27B Q4 alpha-gate model A/B (GGML_GAUDI_BIAS_SPLP_XP, strict opt-in).
#
# Modes:
#   cell                        standalone model-free cell: ./test-gaudi-bias-splp-xp-card
#                               (bar 2: bit-exact + kernel-only/chain timing + verdict)
#   bench_off | bench_on        27B Q4 tg256: llama-bench -m Qwen3.8-27B-q4.gguf
#                               -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v
#   bench_empty                 bench with the knob explicitly empty (the compose
#                               forward of an unset var; must stay the OFF arm)
#   1b_off | 1b_on              1B Q4 guard: Meta-Llama-3.2-1B-Instruct-Q4_0, same flags
#   text_off | text_on          greedy llama-cli text (NO -nkvo on llama-cli)
#                               -m Qwen3.8-27B-q4.gguf -c 512 -p "The capital of France is"
#                               -n 64 --temp 0 -ngl 99 -lm dio -st -v
#   trace_on                    bench_on with GGML_GAUDI_Q8_TRACE=1 (q4 LAUNCH census)
#
# Arms (cleared from the inherited environment first; set only here):
#   on  : GGML_GAUDI_BIAS_SPLP_XP=1
#   off : GGML_GAUDI_BIAS_SPLP_XP unset (shipped default); bench_empty = ""
#   Empty/unset/"0" are all OFF (set_nonzero); the first A/B is opt-in =1 vs unset.
#
# Base regime mirrors h1479_l2_flag_card.sh: LAUNCH=hlthunk, KERNEL_PATH=$TREE/kernels,
# REQUIRE_DEVICE=1, REQUIRE_LUTS=1, PASS_CACHE=1, SET_ROWS_STRIDED=1,
# GGML_GAUDI_BATCH=1 on every bench/1b/text arm. Never PROFILE / CLAIM_TRACE /
# OP_TRACE. Logs: ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1484bias/h1484bias_<label>.<rev>.log
#
# Engagement gate (run log grep):
#   on  : 'bias_splp xp ENGAGED' and 'kernel ggml_gemv_q4_0_bias_splp_xp'
#         and [gaudi-knobs] GGML_GAUDI_BIAS_SPLP_XP=1
#   off : neither the ENGAGED line nor the _xp kernel-load line; the shipped
#         'kernel ggml_gemv_q4_0_bias_splp:' line present
#   cell: '[H1484 BIAS SPLP XP CELL] summary ... bar2=PASS result=PASS' with both
#         shipped and xp ELF load lines
# Gate PASS also needs rc 0, hlthunk attestation, no mock/fault/error lines,
# L10 pass cache hits > 0, and a tg256 row (bench/1b) or non-empty text.
set -u
MODE="${1:-}"; TAG="${2:-h1484bias}"; LABEL="${3:-$MODE}"
case "$MODE" in
    cell|bench_off|bench_on|bench_empty|1b_off|1b_on|text_off|text_on|trace_on) ;;
    *) echo "bad mode '$MODE'" >&2; exit 2 ;;
esac
[ "$TAG" = "h1484bias" ] || exit 2
TREE="${H1474_TREE:-${H1484_BIAS_TREE:-/mnt/build_gaudi}}"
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
# First A/B is opt-in =1 vs unset; bench_empty exercises the compose empty forward.
case "$MODE" in
    *_on|trace_on) GENV+=("GGML_GAUDI_BIAS_SPLP_XP=1"); WANT_KNOB="GGML_GAUDI_BIAS_SPLP_XP=1"; ARM=on ;;
    bench_empty)   GENV+=("GGML_GAUDI_BIAS_SPLP_XP="); WANT_KNOB="GGML_GAUDI_BIAS_SPLP_XP=(empty)"; ARM=off ;;
    cell)          WANT_KNOB="(cell)"; ARM=cell ;;
    *)             WANT_KNOB="GGML_GAUDI_BIAS_SPLP_XP=(unset)"; ARM=off ;;
esac
[ "$MODE" = "trace_on" ] && GENV+=("GGML_GAUDI_Q8_TRACE=1")

M27="models/Qwen3.8-27B-q4.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q4.gguf"
M1B="models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"; [ -f "$M1B" ] || M1B="/mnt/models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf"
case "$MODE" in
    cell)
        CMD=(./test-gaudi-bias-splp-xp-card)
        LOG="$OUT/h1484bias_${LABEL}.${REV}.log"; SOUT=""; SERR="" ;;
    bench_*|trace_on)
        CMD=(./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        LOG="$OUT/h1484bias_${LABEL}.${REV}.log"; SOUT=""; SERR="" ;;
    1b_*)
        CMD=(./llama-bench -m "$M1B" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        LOG="$OUT/h1484bias_${LABEL}.${REV}.log"; SOUT=""; SERR="" ;;
    text_*)
        CMD=(./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 64 --temp 0 -ngl 99 -lm dio -st -v)
        LOG="$OUT/h1484bias_${LABEL}.${REV}.log"
        SOUT="$OUT/h1484bias_${LABEL}.stdout.txt"; SERR="$OUT/h1484bias_${LABEL}.stderr.txt" ;;
esac

echo "=== $MODE ($LABEL) arm=$ARM rev=$REV $(date -u +%FT%TZ) ===" > "$LOG"
echo "cmd: ${CMD[*]}" >> "$LOG"
echo "knob_want: $WANT_KNOB" >> "$LOG"
if [ -n "$SOUT" ]; then
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >"$SOUT" 2>"$SERR"; rc=$?
    cat "$SOUT" >>"$LOG"; echo "--- stderr ---" >>"$LOG"; cat "$SERR" >>"$LOG"
else
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >>"$LOG" 2>&1; rc=$?
fi

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM'
ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
ERRH=$(grep -acE 'op not supported|GGML_ASSERT|llama-bench: error|llama-cli: error|prepared pass submission failed' "$LOG" || true)
KNOBS=$(grep -a '\[gaudi-knobs\]' "$LOG" | head -1)
pc=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_PASS_CACHE=[^ ]*' | head -1)
bt=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)
kb=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_BIAS_SPLP_XP=[^ ]*' | head -1)
HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
BENCH=$(grep -aE 'tg256' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
ENG=$(grep -ac 'bias_splp xp ENGAGED' "$LOG" || true)
XLOAD=$(grep -ac 'kernel ggml_gemv_q4_0_bias_splp_xp' "$LOG" || true)
SLOAD=$(grep -ac 'kernel ggml_gemv_q4_0_bias_splp:' "$LOG" || true)
CELLSUM=$(grep -a '\[H1484 BIAS SPLP XP CELL\] summary' "$LOG" | tail -1)
CELLK=$(grep -a '\[H1484 BIAS SPLP XP CELL\] kernels ' "$LOG" | tail -1)
CELLROWS=$(grep -ac '\[H1484 BIAS SPLP XP CELL\] shape=' "$LOG" || true)

pass=1
[ "$rc" = 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0

if [ "$MODE" = "cell" ]; then
    [ "$CELLROWS" -gt 0 ] || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'bar2=PASS' || pass=0
    printf '%s' "$CELLSUM" | grep -aq 'result=PASS' || pass=0
    # the cell's own attribution line (printed regardless of log level)
    printf '%s' "$CELLK" | grep -aq 'ship_gemv=ggml_gemv_q4_0_bias_splp loaded=1' || pass=0
    printf '%s' "$CELLK" | grep -aq 'xp_gemv=ggml_gemv_q4_0_bias_splp_xp loaded=1' || pass=0
    [ "$XLOAD" -gt 0 ] || pass=0
    [ "$SLOAD" -gt 0 ] || pass=0
else
    [ "$ATT" -gt 0 ] || pass=0
    [ "$pc" = "GGML_GAUDI_PASS_CACHE=1" ] || pass=0
    [ "$bt" = "GGML_GAUDI_BATCH=1" ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ "$kb" = "$WANT_KNOB" ] || pass=0
    if [ "$ARM" = "on" ]; then
        [ "$ENG" -gt 0 ] || pass=0
        [ "$XLOAD" -gt 0 ] || pass=0
    else
        [ "$ENG" -eq 0 ] || pass=0
        [ "$XLOAD" -eq 0 ] || pass=0
        [ "$SLOAD" -gt 0 ] || pass=0
    fi
    if [ "${MODE%%_*}" = "text" ]; then
        [ -s "$SOUT" ] || pass=0
    else
        echo "$BENCH" | grep -aq 'tg256' || pass=0
    fi
fi
{
    echo "--- END $LABEL rc=$rc ---"
    echo "  attest=$ATT mock=$MOCK faults=$FAULT err=$ERRH L10_hits=$HITS knob_state=${kb:-<absent>} want=$WANT_KNOB"
    echo "  biasxp: engaged_lines=$ENG xp_kernel_loads=$XLOAD shipped_splp_loads=$SLOAD"
    [ -n "$BENCH" ] && echo "  bench: $BENCH"
    [ -n "$CELLSUM" ] && echo "  cell: $CELLSUM"
    [ -n "$SOUT" ] && [ -f "$SOUT" ] && echo "  stdout_bytes=$(wc -c <"$SOUT")"
    echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
} >>"$LOG"
tail -n 9 "$LOG"
[ "$pass" = 1 ]
