#!/bin/bash
# h850 -- the C-widen OUTRUN. ONE binary, the BATCH_RING_WORDS=1 arm on two
# fixtures. The audit (Item 0) showed the mailbox word VA under IMG_ARENA is
# mail_va_ + op*slots (NO pass term), so pass N+1's op K aliases pass N's op K;
# GGML_GAUDI_BATCH_RING_WORDS=1 indexes the words by batch_ring_pos_ too
# (mailbox ring, SRAM image untouched). This arm asks whether that separation
# makes the stuck words reach `want` within budget.
#
# Arms (1 card slot, model-free, each a separate process so the copy-qid staging
# wall is per-process):
#   fixture : test-gaudi-mulmat-shipped GaudiMulMatShipped.MultiOp_Publish_F16_512x5120x5120
#             (the h839 fixture; baseline 12/32 stuck at want 2, PASS(0/0) kept).
#             Reads: PASS(0/0) bit_equal/total, word STUCK count, [gaudi-h667-words]
#             reached lines, [h840-scoped] ENGAGED, MME seam ENGAGED.
#   f16     : test-backend-ops perf -o MUL_MAT -p 'type_a=f16,type_b=f32,m=4096,
#             n=1,k=14336,bs=1' (the h845 f16 case; baseline 16/32 stuck at want 4).
#             Same reads minus PASS (perf mode has no numerics gate).
#
# FALSIFIERS (from the plan): words reach `want` in the fixture but not the f16
# case => PARTIAL (case-specific); PASS(0/0) breaks => REGRESSION (record/revert);
# separated slots still stall => NOT ALIASING (a store/dispatch ordering).
#
# Usage: h850_probe.sh [fixture|f16|all]   (default all = fixture then f16)
set -u
[ -d /mnt/build_gaudi ] || { echo "h850: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1

MSH=./test-gaudi-mulmat-shipped; [ -f "$MSH" ] || MSH=./bin/test-gaudi-mulmat-shipped
BOP=./test-backend-ops;          [ -f "$BOP" ] || BOP=./bin/test-backend-ops
[ -f "$MSH" ] || { echo "h850: test-gaudi-mulmat-shipped not found" >&2; exit 1; }
[ -f "$BOP" ] || { echo "h850: test-backend-ops not found" >&2; exit 1; }
chmod +x "$MSH" "$BOP" 2>/dev/null || true

ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI'
RESET_RE='Going to reset|reset device|no usable device|fd=-1|Device or resource busy'

# the faithful fp16 claim env (the h839/h845 recorded env, NO MME_DT) + the h840
# scoped drain + the batch word traces; the h850 knob turns the word ring on.
FENV=( GGML_GAUDI_MME_MUL_MAT=1
       GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_STAGING_CG=1
       GGML_GAUDI_BATCH_WAIT=words GGML_GAUDI_CCB_AREA=host_shared
       GGML_GAUDI_MME_STATIC_OPCODE=sfg GGML_GAUDI_CS_TIMEOUT_S=900
       GGML_GAUDI_CLAIM_SCOPED_DRAIN=1
       GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_BATCH_WAIT_TRACE=1
       GGML_GAUDI_BATCH_TIMEOUT_US=5000000 GGML_GAUDI_CS_TRACE=1
       GGML_GAUDI_BATCH_RING_WORDS=1 )
# the f16 case also needs the routing flag so the claim owns the op (h845).
XENV=( "${FENV[@]}" GGML_GAUDI_F16_GEMM=1 )
CASES_F16='type_a=f16,type_b=f32,m=4096,n=1,k=14336,bs=1,'

linebuf=""
command -v stdbuf >/dev/null 2>&1 && linebuf="stdbuf -oL"

declare -A ARM_RC ARM_ENGAGED ARM_SCOPED ARM_STUCK ARM_FAULT ARM_RESET ARM_REACHED

# _run <tag> <budget_s> <env-array-name> -- <cmd...>
_run() {
    local tag=$1 bud=$2 envname=$3; shift 3
    [ "$1" = "--" ] && shift
    local -n _env=$envname
    local log="$OUT/h850_${tag}.${REV}.log"
    {
        echo "=== h850 $tag @ rev=$REV $(date -u +%FT%TZ) budget=${bud}s ==="
        echo "env: ${_env[*]}"
        echo "cmd: $*"
    } >"$log" 2>&1
    $linebuf env "${_env[@]}" "$@" </dev/null >>"$log" 2>&1 &
    local pid=$!
    ( sleep "$bud"; kill -9 "$pid" 2>/dev/null ) & local wd=$!
    local t0=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
        local st; st=$(ps -o stat= -o pcpu= -p "$pid" 2>/dev/null | tr -s ' ')
        [ -n "$st" ] && echo "[h850-watch] t=$(( $(date +%s) - t0 ))s stat/cpu=$st" >>"$log"
        sleep 3
    done
    wait "$pid"; local rc=$?
    kill "$wd" 2>/dev/null
    local wall=$(( $(date +%s) - t0 ))

    ARM_RC[$tag]=$rc
    ARM_ENGAGED[$tag]=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")
    ARM_SCOPED[$tag]=$(grep -ac '\[h840-scoped\].*ENGAGED' "$log")
    ARM_STUCK[$tag]=$(grep -ac 'word STUCK' "$log")
    ARM_REACHED[$tag]=$(grep -ac 'published words reached' "$log")
    local mid; mid=$(head -n -40 "$log" 2>/dev/null | grep -aEc "$FAULT_RE" || true)
    ARM_FAULT[$tag]=${mid:-0}
    ARM_RESET[$tag]=$(grep -acE "$RESET_RE" "$log")

    {
        echo "---- h850 $tag summary rev=$REV rc=$rc wall=${wall}s ----"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  RING_WORDS=$(grep -ac 'passes x 512 ops x 24 slots' "$log") mailbox:" \
             "$(grep -am1 'batch mode: pass image' "$log" || echo '(no mailbox line)')"
        echo "  ENGAGED=$(grep -ac 'mme-mulmat seam ENGAGED' "$log")" \
             "scoped-ENGAGED=$(grep -ac '\[h840-scoped\].*ENGAGED' "$log")" \
             "wordSTUCK=$(grep -ac 'word STUCK' "$log")" \
             "reached-lines=$(grep -ac 'published words reached' "$log")" \
             "reset/busy=$(grep -acE "$RESET_RE" "$log")" \
             "midrun-fault=$mid"
        grep -aE '^\[MULMAT MULTIOP\]|^\[MULMAT AXIS' "$log" | sed 's/^/    /'
        grep -aE 'batch op [0-9]+: .* parts ' "$log" | sed 's/^/    /'
        echo "  --- pass word waits (reached) ---"
        grep -aE 'published words reached|\[h840-scoped\] op [0-9]+:' "$log" | sed 's/^/    /'
        if grep -aqE 'word STUCK' "$log"; then
            echo "  --- STUCK (the OUTRUN residue) ---"
            echo "  stuck count by op:"
            grep -aoE 'word STUCK op [0-9]+' "$log" | sort | uniq -c | sed 's/^/    /'
            echo "  stuck want values:"
            grep -aoE 'word STUCK .*want [0-9]+' "$log" | grep -oE 'want [0-9]+$' | sort | uniq -c | sed 's/^/    /'
            grep -aE 'word STUCK' "$log" | head -16 | sed 's/^/    /'
        else
            echo "  --- no word STUCK: every published word reached want ---"
        fi
        if grep -aqE '\[gaudi-h667-word\]'; then
            echo "  --- per-word trace (last 6) ---"
            grep -aE '\[gaudi-h667-word\]' "$log" | tail -6 | sed 's/^/    /'
        fi
        if grep -aqE "$RESET_RE" "$log"; then
            echo "  RESET/BUSY lines ($(grep -acE "$RESET_RE" "$log")):"
            grep -aE "$RESET_RE" "$log" | sort | uniq -c | head -8 | sed 's/^/    /'
        fi
        echo "  last 6 lines:"
        tail -6 "$log" | sed 's/^/    /'
    } | tee -a "$log"
    echo "  log=$log"
}

MODE="${1:-all}"
declare -A DONE
case "$MODE" in
    fixture)
        _run fixture 600 FENV -- "$MSH" --gtest_filter='GaudiMulMatShipped.MultiOp_Publish_F16_512x5120x5120'
        DONE[fixture]=1 ;;
    f16)
        _run f16 600 XENV -- "$BOP" perf -o MUL_MAT -b GAUDI0 -p "$CASES_F16"
        DONE[f16]=1 ;;
    all|'')
        # fixture FIRST (the PASS(0/0) money measurement), f16 second.
        _run fixture 600 FENV -- "$MSH" --gtest_filter='GaudiMulMatShipped.MultiOp_Publish_F16_512x5120x5120'
        DONE[fixture]=1
        _run f16 600 XENV -- "$BOP" perf -o MUL_MAT -b GAUDI0 -p "$CASES_F16"
        DONE[f16]=1 ;;
    *) echo "usage: h850_probe.sh [fixture|f16|all]" >&2; exit 2 ;;
esac

echo "=== h850 MODE=$MODE rev=$REV DONE ==="
for t in fixture f16; do
    [ -n "${ARM_RC[$t]:-}" ] || continue
    echo "  $t: rc=${ARM_RC[$t]} ENGAGED=${ARM_ENGAGED[$t]} scoped=${ARM_SCOPED[$t]}" \
         "wordSTUCK=${ARM_STUCK[$t]} reached=${ARM_REACHED[$t]} reset/busy=${ARM_RESET[$t]} fault=${ARM_FAULT[$t]}"
done
exit 0
