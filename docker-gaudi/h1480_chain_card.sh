#!/bin/bash
# h1480 Probe 1 chain feasibility container driver (opt-in GGML_GAUDI_CHAIN_SUBMIT).
# All arms set GGML_GAUDI_CONV_UPDATE=1 and GGML_GAUDI_CONV_SILU=1 (the L3+exact-SILU
# recipe whose measured host-read chain floor is 145 waits/token from 274 passes).
# Knobs are injected with `env` below so no docker-compose-run.yml edit is needed.
#
# Modes (27B Q4 llama-bench -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v):
#   chain_ctrl    CHAIN_SUBMIT unset (depth-1 shipped path; same binary control)
#   chain_1       CHAIN_SUBMIT=1  (stage 1: within-graph chains, close at end_graph)
#   chain_2       CHAIN_SUBMIT=2  (stage 2: cross-graph chains, close at sync/read)
#   chain_2_cut   CHAIN_SUBMIT=2 GGML_GAUDI_CHAIN_CUT=1 (diagnostic cut relax only)
# Greedy text (llama-cli -c 512 ... -n 64, NO -nkvo):
#   text_ctrl | text_chain1 | text_chain2
set -u
MODE="${1:-}"; TAG="${2:-h1480chain}"; LABEL="${3:-$MODE}"
case "$MODE" in
    chain_ctrl|chain_1|chain_2|chain_2_cut|text_ctrl|text_chain1|text_chain2) ;;
    *) echo "bad mode '$MODE'" >&2; exit 2 ;;
esac
[ "$TAG" = "h1480chain" ] || { echo "bad tag '$TAG'" >&2; exit 2; }

TREE="${H1480_CHAIN_TREE:-${H1474_TREE:-/mnt/build_gaudi}}"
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
    "GGML_GAUDI_CONV_UPDATE=1"
    "GGML_GAUDI_CONV_SILU=1"
)
GENV=("${BASE_ENV[@]}")
WANT_MODE="unset"
WANT_CUT="0"
case "$MODE" in
    chain_1|text_chain1)          GENV+=("GGML_GAUDI_CHAIN_SUBMIT=1"); WANT_MODE="1" ;;
    chain_2|text_chain2)          GENV+=("GGML_GAUDI_CHAIN_SUBMIT=2"); WANT_MODE="2" ;;
    chain_2_cut)                  GENV+=("GGML_GAUDI_CHAIN_SUBMIT=2" "GGML_GAUDI_CHAIN_CUT=1"); WANT_MODE="2"; WANT_CUT="1" ;;
esac

M27="models/Qwen3.8-27B-q4.gguf"; [ -f "$M27" ] || M27="/mnt/models/Qwen3.8-27B-q4.gguf"
SOUT=""; SERR=""
case "$MODE" in
    chain_*)
        [ -f "$M27" ] || { echo "27B model missing ($M27)" >&2; exit 1; }
        CMD=(./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
        LOG="$OUT/h1480chain_${LABEL}.${REV}.log" ;;
    text_*)
        [ -f "$M27" ] || { echo "27B model missing ($M27)" >&2; exit 1; }
        CMD=(./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 64 --temp 0 -ngl 99 -lm dio -st -v)
        LOG="$OUT/h1480chain_${LABEL}.${REV}.log"
        SOUT="$OUT/h1480chain_${LABEL}.stdout.txt"; SERR="$OUT/h1480chain_${LABEL}.stderr.txt" ;;
esac

echo "=== $MODE ($LABEL) rev=$REV $(date -u +%FT%TZ) tree=$TREE ===" > "$LOG"
echo "cmd: ${CMD[*]}" >> "$LOG"
echo "knob_want: CHAIN_SUBMIT=$WANT_MODE CHAIN_CUT=$WANT_CUT CONV_UPDATE=1 CONV_SILU=1" >> "$LOG"
echo "binary_md5: $(md5sum ./libggml-gaudi.so ./llama-bench 2>/dev/null | tr '\n' ' ')" >> "$LOG"
for e in "${GENV[@]}"; do echo "  env $e" >> "$LOG"; done
echo "--- BEGIN $MODE ---" >> "$LOG"

if [ -n "$SOUT" ]; then
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >"$SOUT" 2>"$SERR"
    rc=$?
    cat "$SOUT" >>"$LOG"; echo "--- stderr ---" >>"$LOG"; cat "$SERR" >>"$LOG"
else
    timeout 1800 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "${CMD[@]}" </dev/null >>"$LOG" 2>&1
    rc=$?
fi

FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|exceeds SRAM|did not reach .* advancing chunk|sequence word read-back failed'
ERR_RE='op not supported|GGML_ASSERT|llama-bench: error|llama-cli: error|prepared pass submission failed'
ATT=$(grep -ac 'hlthunk launcher: card' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
FAULT=$(grep -acE "$FAULT_RE" "$LOG" || true)
ERRH=$(grep -acE "$ERR_RE" "$LOG" || true)
PC=$(grep -ao 'GGML_GAUDI_PASS_CACHE=[^ ]*' "$LOG" | head -1)
BT=$(grep -ao 'GGML_GAUDI_BATCH=[^ ]*' "$LOG" | head -1)
HITS=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
ENG_N=$(grep -ac '^\[gaudi-chain\] engaged:' "$LOG" || true)
DIS_N=$(grep -ac '\[gaudi-chain\] disabled:' "$LOG" || true)
CHAIN_TAIL=$(grep -a '^\[gaudi-chain\] mode=' "$LOG" | tail -1 | cut -c1-300)
SNAP_N=$(grep -ac '^\[gaudi-chain\] snap=' "$LOG" || true)
EXACT_N=$(grep -ac 'kernel ggml_silu_exact_f32:' "$LOG" || true)
UPD_N=$(grep -ac 'kernel ggml_ssm_conv_update_f32:' "$LOG" || true)
BENCH=$(grep -aE 'tg256' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
TEXT_SHA=""; [ -n "$SOUT" ] && [ -f "$SOUT" ] && TEXT_SHA="$(sha256sum "$SOUT" | cut -d' ' -f1)"

pass=1
[ "$rc" = 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0
[ "$ATT" -gt 0 ] || pass=0
[ "$PC" = "GGML_GAUDI_PASS_CACHE=1" ] || pass=0
[ "$BT" = "GGML_GAUDI_BATCH=1" ] || pass=0
[ "$HITS" -gt 0 ] || pass=0
[ "$EXACT_N" -gt 0 ] || pass=0
[ "$UPD_N" -gt 0 ] || pass=0
if [ "$WANT_MODE" = "unset" ]; then
    [ "$ENG_N" -eq 0 ] || pass=0
else
    [ "$ENG_N" -ge 1 ] || pass=0
    [ "$DIS_N" -eq 0 ] || pass=0
    printf '%s' "$CHAIN_TAIL" | grep -aq "mode=$WANT_MODE" || pass=0
    [ -n "$CHAIN_TAIL" ] || pass=0
fi
case "$MODE" in
    chain_*) echo "$BENCH" | grep -aq 'tg256' || pass=0 ;;
    text_*)  [ -s "$SOUT" ] || pass=0 ;;
esac

echo "  knobs: chain_want=$WANT_MODE cut_want=$WANT_CUT pass_cache=$PC batch=$BT"
echo "  att=$ATT mock=$MOCK fault=$FAULT err=$ERRH L10_hits=$HITS eng=$ENG_N dis=$DIS_N exact_n=$EXACT_N upd_n=$UPD_N snaps=$SNAP_N"
[ -n "$CHAIN_TAIL" ] && echo "  chain_tail: $CHAIN_TAIL"
echo "  bench: $BENCH"
[ -n "$TEXT_SHA" ] && echo "  stdout_sha256: $TEXT_SHA"
echo "  rc=$rc"
if [ "$pass" = 1 ]; then echo "  gate: PASS" >> "$LOG"; echo "  gate: PASS"; else echo "  gate: FAIL" >> "$LOG"; echo "  gate: FAIL"; exit 1; fi
