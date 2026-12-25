#!/bin/bash
# h1453 C70 card driver -- strict-opt-in gate for the Qwen4 MoE router's
# SOFT_MAX and ARGSORT on the device (C2: accurate but inexact softmax; the
# lowest-index-stable argsort), behind two default-OFF knobs. One arm per
# invocation, one process at a time.
#
# ARMS (GGML_GAUDI_ROUTER_SOFTMAX, GGML_GAUDI_ROUTER_ARGSORT; strict, default OFF):
#   on    =1, =1  -> both router ops claimed (ggml_softmax_f32_router + ggml_argsort_f32_router)
#   off   unset   -> flagless shipped default (both ops stay on the CPU: the C70 island)
#
# PRE-REGISTERED (fixed before the run): off dump 974 = 487 / 487, decode-only
# passes ~591.0/token; on dump 894 = 447 / 447, passes ~551.0/token; text
# recorded (not required identical under C2); 0 faults; L10 hits > 0 in every arm.
#
# MODES:
#   attest               gaudi-bringup smoke (preflight attestation)
#   preflight            attest, then sd off, then sd on
#   smoke <arm>          one short F8 bench (-p 0 -n 4 -r 1)
#   f8 <arm> <round>     F8 bench: -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
#   f8all                8 interleaved rounds, alternating (odd: on off; even: off on)
#   text <arm>           F8 greedy 64-token llama-cli text (stdout captured)
#   textboth             text on, text off, compare stdout response (recorded, not gated)
#   textdet              textboth, then det on (8 x 16-token determinism)
#   sd <arm>             F8 scheduler dump + census: -p 0 -n 4 -r 1, GGML_SCHED_DEBUG=2
#   sdboth               sd off, sd on
#   det <arm>            8 consecutive 16-token greedy llama-cli runs (r1..r8)
#   ppl <arm>            llama-perplexity batch-1 decode PPL (h1450 recipe):
#                        -c 64 -b 1 --chunks 16 on h1363_ppl_corpus.txt
#   pplboth              ppl off, ppl on
#   q4 <arm> <round>     Qwen4 Q4 guard: -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
#   q4both               2 interleaved Qwen4 Q4 rounds per arm
#   b27 <arm> <round>    27B Q4 guard (ONE 27B load per invocation):
#                        -p 512 -n 256 -r 3 -ngl 99 -lm dio -v (+ mem/swap samples)
#   b27both              2 interleaved 27B rounds per arm (4 x ONE load each)
#   b1 <arm> <round>     1B Q8_0 guard: -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm dio -v
#   b1both               2 interleaved 1B rounds per arm
#
# Timing arms never set CLAIM_TRACE, OP_TRACE, BATCH_TRACE or SCAL_PASS_TRACE;
# inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG are unset first.
# Regime: hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1,
# PASS_CACHE=1, SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1453/ (h1453_c70_* prefix).
set -u

MODE="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
case "$MODE" in
    attest|preflight|smoke|f8|f8all|text|textboth|textdet|sd|sdboth|det|ppl|pplboth|q4|q4both|b27|b27both|b1|b1both) ;;
    *) echo "usage: $0 attest | preflight | smoke <arm> | f8 <arm> <1..8> | f8all | text <arm> | textboth | textdet | sd <arm> | sdboth | det <arm> | ppl <arm> | pplboth | q4 <arm> <1|2> | q4both | b27 <arm> <1|2> | b27both | b1 <arm> <1|2> | b1both" >&2; exit 2 ;;
esac

TREE="${H1453_C70_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1453_c70: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 h1453_c70_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="3a1746125c_c70"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1453"
mkdir -p "$OUT" || exit 1

pick_model() { # <basename>: first existing under /mnt/models, $TREE/../models, $TREE/models
    local b=$1 c
    for c in "/mnt/models/$b" "$TREE/../models/$b" "$TREE/models/$b"; do
        [ -f "$c" ] && { echo "$c"; return 0; }
    done
    echo "/mnt/models/$b"
    return 1
}
MODEL_A="${H1453_C70_F8_MODEL:-$(pick_model h1409_qwen4_lossless_l0_39_f8_aligned.gguf)}"
MODEL_Q4="${H1453_C70_Q4_MODEL:-$(pick_model Qwen4-35B-A3B-q4.gguf)}"
MODEL_27B="${H1453_C70_27B_MODEL:-$(pick_model Qwen3.8-27B-q4.gguf)}"
MODEL_1B="${H1453_C70_1B_MODEL:-$(pick_model meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf)}"
CORPUS="$TREE/h1363_ppl_corpus.txt"
CORPUS_SHA256=e06513a4d5384ba24b131297501d55308a289a18ebfd6e443bf40b2f4b86afad
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|llama-perplexity: error|prepared pass submission failed'
TMO="${H1453_C70_TIMEOUT:-5400}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so build_rev.txt \
         kernels/softmax_f32_router_gaudi2.o kernels/argsort_f32_router_gaudi2.o; do
    [ -f "$f" ] || { echo "h1453_c70: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done
[ -x ./llama-bench ] || { echo "h1453_c70: missing ./llama-bench in $TREE" >&2; exit 1; }
[ -x ./llama-cli ] || { echo "h1453_c70: missing ./llama-cli in $TREE" >&2; exit 1; }
[ -x ./llama-perplexity ] || { echo "h1453_c70: missing ./llama-perplexity in $TREE" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
perf_n="${perf_n:-0}"
if [ "$perf_n" -ne 0 ]; then
    echo "h1453_c70: $TREE is a profiling tree (libggml-gaudi.so has PERF_LOGGER); gate needs the release tree" >&2
    exit 1
fi
knob_sm_n=$(grep -ao 'GGML_GAUDI_ROUTER_SOFTMAX' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
knob_ar_n=$(grep -ao 'GGML_GAUDI_ROUTER_ARGSORT' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
kern_sm_n=$(grep -ao 'ggml_softmax_f32_router' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
kern_ar_n=$(grep -ao 'ggml_argsort_f32_router' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
if [ "${knob_sm_n:-0}" -le 0 ] || [ "${knob_ar_n:-0}" -le 0 ] || [ "${kern_sm_n:-0}" -le 0 ] || [ "${kern_ar_n:-0}" -le 0 ]; then
    echo "h1453_c70: $TREE libggml-gaudi.so lacks the C70 knobs/kernels (sm knob=$knob_sm_n ar knob=$knob_ar_n sm kern=$kern_sm_n ar kern=$kern_ar_n) -- wrong binary" >&2
    exit 1
fi

UNSET_ARGS=(-u GGML_SCHED_DEBUG)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
    unset "$_k"
done
BASE_ENV=(
    "LD_LIBRARY_PATH=${TREE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_WEIGHT_ON_DEVICE=1"
)

arm_ok() { case "$1" in on|off|sm|ar) return 0 ;; *) return 1 ;; esac; }
arm_knob_env() { # fills KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        on)  KNOB_ENV+=("GGML_GAUDI_ROUTER_SOFTMAX=1" "GGML_GAUDI_ROUTER_ARGSORT=1") ;;
        sm)  KNOB_ENV+=("GGML_GAUDI_ROUTER_SOFTMAX=1") ;;
        ar)  KNOB_ENV+=("GGML_GAUDI_ROUTER_ARGSORT=1") ;;
        off) ;;
        *) echo "h1453_c70: bad arm $1" >&2; exit 2 ;;
    esac
}
knob_off_or_unset() { case "$1" in "(unset)"|"(empty)"|"") return 0 ;; *) return 1 ;; esac; }

RUN_RC=0
run_to_log() { # <log> <timeout> <cmd...>
    local log=$1 tmo=$2; shift 2
    local out rc
    out=$(timeout "$tmo" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "$@" </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    unset out
    RUN_RC=$rc
}

kv() { # <name>: raw value from KNOBS, or (unset)
    local v
    v=$(printf '%s\n' "${KNOBS:-}" | grep -ao "$1=[^ ]*" | head -1)
    echo "${v:+$(echo "$v" | cut -d= -f2)}"
}
normval() { # strip a stray single-letter INFO marker a concurrent stderr thread can
            # interleave after the value inside the [gaudi-knobs] line
    printf '%s' "$1" | sed -E 's/^([0-9]+)[A-Za-z]$/\1/; s/^\(unset\)[A-Za-z]$/(unset)/; s/^\(empty\)[A-Za-z]$/(empty)/'
}
val_or_unset() { # <name>
    local v
    v=$(kv "$1"); v=$(normval "$v")
    echo "${v:-(unset)}"
}

collect() { # <log> [outfile]
    local log=$1 out="${2:-}"
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true); ATT=${ATT:-0}
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true); MOCK=${MOCK:-0}
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true); FAULT=${FAULT:-0}
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true); STOP=${STOP:-0}
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true); ERRH=${ERRH:-0}
    ALINE=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-180)
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    HITS=$(printf '%s\n' "$L10_LINE" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); [ -n "$HITS" ] || HITS=0
    CENSUS=$(grep -a 'L10 census:' "$log" 2>/dev/null | tail -1 | cut -c1-300)
    MULTI=$(grep -a 'L10 multicache:' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    CLOSER=$(grep -a '\[gaudi-batch-closer\]' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    KNOBS=$(awk '
        /\[gaudi-knobs\]/ { rec = $0; on = 1; next }
        on {
            if ($0 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ / || $0 !~ /GGML_GAUDI_/) { on = 0; next }
            rec = rec $0
        }
        END { print rec }
    ' "$log" 2>/dev/null)
    K_RS=$(val_or_unset GGML_GAUDI_ROUTER_SOFTMAX)
    K_RA=$(val_or_unset GGML_GAUDI_ROUTER_ARGSORT)
    K_RN=$(val_or_unset GGML_GAUDI_ROUTER_NORM_EXACT)
    K_RF=$(val_or_unset GGML_GAUDI_ROUTER_NORM_FUSED)
    K_TPC=$(val_or_unset GGML_GAUDI_MOE_SLOT_TPC)
    K_CUT=$(val_or_unset GGML_GAUDI_BATCH_CUT_OPS)
    K_PC=$(val_or_unset GGML_GAUDI_PASS_CACHE)
    K_CT=$(val_or_unset GGML_GAUDI_CLAIM_TRACE)
    K_OT=$(val_or_unset GGML_GAUDI_OP_TRACE)
    K_BT=$(val_or_unset GGML_GAUDI_BATCH_TRACE)
    K_ST=$(val_or_unset GGML_GAUDI_SCAL_PASS_TRACE)
    L_SM=$(grep -ac 'ggml-gaudi: kernel ggml_softmax_f32_router:' "$log" 2>/dev/null || true); L_SM=${L_SM:-0}
    L_AR=$(grep -ac 'ggml-gaudi: kernel ggml_argsort_f32_router:' "$log" 2>/dev/null || true); L_AR=${L_AR:-0}
    C_GRAPHS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*L10 census: ([0-9]+) graphs.*/\1/p'); [ -n "$C_GRAPHS" ] || C_GRAPHS=0
    C_CHUNKS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*submitted ([0-9]+) chunks.*/\1/p'); [ -n "$C_CHUNKS" ] || C_CHUNKS=0
    C_OPS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.* ([0-9]+) ops over .*/\1/p'); [ -n "$C_OPS" ] || C_OPS=0
    C_FLUSHES=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*ops over ([0-9]+) flushes.*/\1/p'); [ -n "$C_FLUSHES" ] || C_FLUSHES=0
    C_FILLS=$(printf '%s\n' "$CENSUS" | sed -nE 's/.*flushes, ([0-9]+) host fills.*/\1/p'); [ -n "$C_FILLS" ] || C_FILLS=0
    C_EVAL=$(grep -a 'eval time =' "$log" 2>/dev/null | tail -1 | sed -nE 's/.*\/ *([0-9]+) runs.*/\1/p')
    if [ -z "$C_EVAL" ] && [ -n "$out" ] && [ -f "$out" ]; then
        C_EVAL=$(grep -a 'eval time =' "$out" 2>/dev/null | tail -1 | sed -nE 's/.*\/ *([0-9]+) runs.*/\1/p')
    fi
    [ -n "$C_EVAL" ] || C_EVAL=0
}

knob_line() {
    echo "knobs: ROUTER_SOFTMAX=$K_RS ROUTER_ARGSORT=$K_RA ROUTER_NORM_EXACT=$K_RN ROUTER_NORM_FUSED=$K_RF MOE_SLOT_TPC=$K_TPC BATCH_CUT_OPS=$K_CUT PASS_CACHE=$K_PC CLAIM_TRACE=$K_CT OP_TRACE=$K_OT BATCH_TRACE=$K_BT SCAL_PASS_TRACE=$K_ST loads: softmax=$L_SM argsort=$L_AR"
}
traces_off() {
    [ "$K_CT" = "(unset)" ] && [ "$K_OT" = "(unset)" ] && [ "$K_BT" = "(unset)" ] && [ "$K_ST" = "(unset)" ]
}

write_header() { # <log> <label> <model> <cmdstr> <aenv...>
    local log=$1 label=$2 model=$3 cmdstr=$4; shift 4
    {
        echo "=== h1453 C70 $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./llama-perplexity ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "kernels_md5: $(md5sum kernels/softmax_f32_router_gaudi2.o kernels/argsort_f32_router_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "lib_c70_strings: sm_knob=$knob_sm_n ar_knob=$knob_ar_n sm_kern=$kern_sm_n ar_kern=$kern_ar_n"
        echo "model: $model"
        echo "cmd: $cmdstr"
        local e
        for e in "$@"; do echo "  env $e"; done
        echo "--- BEGIN $label ---"
    } >"$log" 2>&1
}

print_verdict() { # <log> <label> <rc> <pass> <extra...>
    local log=$1 label=$2 rc=$3 pass=$4; shift 4
    {
        echo "--- END $label rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT"
        echo "  attest: count=$ATT first=${ALINE:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT"
        echo "  stop: count=$STOP"
        echo "  errors: count=$ERRH"
        echo "  $(knob_line)"
        echo "  L10: ${L10_LINE:-(missing)} (hits=$HITS)"
        echo "  L10CEN: ${CENSUS:-(none)}"
        echo "  L10MULTI: ${MULTI:-(none)}"
        echo "  closer: ${CLOSER:-(none)}"
        local x
        for x in "$@"; do echo "  $x" | cut -c1-600; done
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
}

common_pass() { # <arm> [expect_engage=1]
    local arm=$1 engage="${2:-1}"
    pass=1
    [ "$RUN_RC" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" -eq 0 ] || pass=0
    [ "$FAULT" -eq 0 ] || pass=0
    [ "$STOP" -eq 0 ] || pass=0
    [ "$ERRH" -eq 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ -n "$L10_LINE" ] || pass=0
    [ -n "$KNOBS" ] || pass=0
    case "$arm" in
        on)
            [ "$K_RS" = "1" ] || pass=0
            [ "$K_RA" = "1" ] || pass=0
            if [ "$engage" = 1 ]; then
                [ "$L_SM" -gt 0 ] || pass=0
                [ "$L_AR" -gt 0 ] || pass=0
            fi ;;
        off)
            knob_off_or_unset "$K_RS" || pass=0
            knob_off_or_unset "$K_RA" || pass=0
            if [ "$engage" = 1 ]; then
                [ "$L_SM" -eq 0 ] || pass=0
                [ "$L_AR" -eq 0 ] || pass=0
            fi ;;
        sm)
            [ "$K_RS" = "1" ] || pass=0
            knob_off_or_unset "$K_RA" || pass=0
            [ "$L_SM" -gt 0 ] || pass=0
            [ "$L_AR" -eq 0 ] || pass=0 ;;
        ar)
            knob_off_or_unset "$K_RS" || pass=0
            [ "$K_RA" = "1" ] || pass=0
            [ "$L_AR" -gt 0 ] || pass=0
            [ "$L_SM" -eq 0 ] || pass=0 ;;
        *) pass=0 ;;
    esac
    [ "$K_CUT" = "(unset)" ] || pass=0
    [ "$K_PC" = "1" ] || pass=0
    traces_off || pass=0
}

numval() { # <row>: numeric value of the last non-empty bench cell (t/s; handles the extra nkvo column)
    printf '%s\n' "$1" | awk -F'|' '{v=$(NF-1); gsub(/^[ \t]+/,"",v); if (match(v, /^[0-9.]+/)) print substr(v, RSTART, RLENGTH)}'
}
bench_row() { # <log> <test>
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" 2>/dev/null | tr -d '\r' | grep -aE "^\|.*\| *$2 *\|" | tail -1 | cut -c1-200
}

mem_state() {
    echo "free -g:"
    if command -v free >/dev/null 2>&1; then free -g 2>&1 || true; else grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>&1 || true; fi
    echo "pswp: $(grep -E '^(pswpin|pswpout)' /proc/vmstat 2>/dev/null | tr '\n' ' ')"
}
mem_summary() { # <memf>
    [ -f "$1" ] || { echo "samples=0 pswpin_delta=NA pswpout_delta=NA memavail_min_kb=NA"; return; }
    awk '
        { for (i=1;i<=NF;i++) { split($i,a,"="); v[a[1]]=a[2] }
          if (NR==1) { pin0=v["pswpin"]+0; pout0=v["pswpout"]+0; minv=v["memavail_kb"]+0 }
          pin=v["pswpin"]+0; pout=v["pswpout"]+0
          if (v["memavail_kb"]+0 < minv) minv=v["memavail_kb"]+0
          n++ }
        END { if (n>0) printf "samples=%d pswpin_delta=%d pswpout_delta=%d memavail_min_kb=%d", n, pin-pin0, pout-pout0, minv;
              else print "samples=0 pswpin_delta=NA pswpout_delta=NA memavail_min_kb=NA" }
    ' "$1" 2>/dev/null
}

# ---------------------------------------------------------------- F8 bench
run_f8() { # <arm> <round> <logpath>
    local arm=$1 rnd=$2 log=$3 model="$MODEL_A" lm=mmap
    [ -f "$model" ] || { echo "h1453_c70: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_c70: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm $lm -v  (arm=$arm round=$rnd)"
    write_header "$log" "f8_${arm}r${rnd}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local pp_r tg_r pp tg
    pp_r=$(bench_row "$log" pp512)
    tg_r=$(bench_row "$log" tg128)
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    common_pass "$arm" 1
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    print_verdict "$log" "f8_${arm}r${rnd}" "$RUN_RC" "$pass" \
        "bench pp512: ${pp_r:-(none)}" \
        "bench tg128: ${tg_r:-(none)}" \
        "pp512=${pp:-(none)} tg128=${tg:-(none)} eval_runs=${C_EVAL}" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- text / det
ids_of() {
    sed -E 's/\x1b\[[0-9;]*[A-Za-z]//g; s/\r$//' "$1" 2>/dev/null \
        | grep -aoE 'next token: +[0-9]+' | sed -E 's/.*: +//' | tr '\n' ' ' | sed 's/ $//'
}
resp_of() { # <stdout-file>: prints "bytes sha16" of the response region (stdout only)
    python3 -I - "$1" <<'PY'
import re, sys, hashlib
try:
    t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    print("0 -"); raise SystemExit
a = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', t)
i = a.find('\n> ')
j = a.find('\n\n[ Prompt:')
if i < 0 or j < 0 or j <= i:
    print("0 -")
else:
    r = a[i + 3:j]
    print(len(r), hashlib.sha256(r.encode()).hexdigest()[:16])
PY
}
run_cli_arm() { # <arm> <logpath> <ntok> <label> <model> <lm> [with_mem]
    local arm=$1 log=$2 ntok=$3 label=$4 model=$5 lm=$6 with_mem="${7:-0}"
    [ -f "$model" ] || { echo "h1453_c70: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_c70: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local stdoutf="${log%.log}.stdout.txt" errf="${log%.log}.stderr.tmp" memf="${log%.log}.mem.txt"
    local cmdstr="./llama-cli -m $model -c 512 -p \"$PROMPT\" -n $ntok --temp 0 -ngl 99 -lm $lm -st -v  (arm=$arm)"
    write_header "$log" "$label" "$model" "$cmdstr" "${aenv[@]}"
    if [ "$with_mem" = 1 ]; then
        { echo "--- mem before $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
        (
            while :; do
                printf '%s pswpin=%s pswpout=%s memavail_kb=%s\n' "$(date +%s)" \
                    "$(awk '/^pswpin/{print $2}' /proc/vmstat 2>/dev/null)" \
                    "$(awk '/^pswpout/{print $2}' /proc/vmstat 2>/dev/null)" \
                    "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null)"
                sleep 1
            done
        ) >"$memf" 2>&1 &
        local _sp=$!
        timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" ./llama-cli -m "$model" -c 512 -p "$PROMPT" -n "$ntok" --temp 0 -ngl 99 -lm "$lm" -st -v </dev/null >"$stdoutf" 2>"$errf"
        RUN_RC=$?
        kill "$_sp" 2>/dev/null; wait "$_sp" 2>/dev/null
        { echo "--- mem after $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
    else
        timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" ./llama-cli -m "$model" -c 512 -p "$PROMPT" -n "$ntok" --temp 0 -ngl 99 -lm "$lm" -st -v </dev/null >"$stdoutf" 2>"$errf"
        RUN_RC=$?
    fi
    cat "$errf" >>"$log" 2>/dev/null || true
    rm -f "$errf"
    collect "$log" "$stdoutf"
    local perf_line ids n_ids ids_sha text_bytes text_sha resp resp_bytes resp_sha memline=""
    perf_line=$(grep -aF "[ Prompt:" "$log" 2>/dev/null | tail -1 | cut -c1-160)
    [ -n "$perf_line" ] || perf_line=$(grep -aF "[ Prompt:" "$stdoutf" 2>/dev/null | tail -1 | cut -c1-160)
    [ -n "$perf_line" ] || perf_line=$(grep -a 'slot print_timing' "$log" 2>/dev/null | tail -1 | cut -c1-160)
    ids=$(ids_of "$log"); n_ids=$(printf '%s\n' "$ids" | wc -w | tr -d ' ')
    ids_sha=$(printf '%s\n' "$ids" | sha256sum | cut -c1-16)
    text_bytes=$(wc -c <"$stdoutf" 2>/dev/null | tr -d ' '); text_bytes=${text_bytes:-0}
    text_sha=$(sha256sum "$stdoutf" 2>/dev/null | cut -c1-16)
    resp=$(resp_of "$stdoutf"); resp_bytes=${resp%% *}; resp_sha=${resp##* }
    if [ "$with_mem" = 1 ]; then memline="mem: $(mem_summary "$memf") file=$memf"; fi
    common_pass "$arm" 1
    [ -n "$perf_line" ] || pass=0
    [ "$n_ids" = "$ntok" ] || pass=0
    [ "$text_bytes" -gt 0 ] || pass=0
    [ "$resp_bytes" -gt 0 ] || pass=0
    print_verdict "$log" "$label" "$RUN_RC" "$pass" \
        "perf_line: ${perf_line:-(none)}" \
        "next_token_ids: n=$n_ids sha=$ids_sha ids=$ids" \
        "stdout_response: bytes=$resp_bytes sha=$resp_sha" \
        "stdout_text: bytes=$text_bytes sha=$text_sha file=$stdoutf" \
        ${memline:+"$memline"}
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- scheduler dump
run_sd() { # <arm> <logpath>
    local arm=$1 log=$2 model="$MODEL_A" lm=mmap
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"} "GGML_SCHED_DEBUG=2")
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_c70: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2, arm=$arm)"
    write_header "$log" "sd_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local sd blocks splits cpu gaudi seqsha csm cas gsm gas
    sd=$(python3 -I - "$log" <<'PY'
import re, sys, collections, hashlib
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
tok = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs')
graphs = []; cur = None
for m in tok.finditer(t):
    if m.group(1) == '0':
        cur = []; graphs.append(cur)
    if cur is not None:
        cur.append((m.group(2), m.group(3)))
if not graphs:
    print('blocks=0 splits=0 cpu=0 gaudi=0 sha=- csm=0 cas=0 gsm=0 gas=0')
else:
    last = graphs[-1]; c = collections.Counter(b for b, _ in last)
    seq = ';'.join(f'{b}:{n}' for b, n in last)
    sha = hashlib.sha256(seq.encode()).hexdigest()[:16]
    i = t.rfind('## SPLIT #0:')
    tail = t[i:] if i >= 0 else ''
    csm = cas = gsm = gas = 0
    for line in tail.splitlines():
        if not line.startswith('node #'):
            continue
        op = re.search(r'\(\s*(\w+)\)', line)
        dev = re.search(r'\[\s*(CPU|GAUDI)\s*\]', line)
        if not op or not dev:
            continue
        o = op.group(1)
        if o == 'SOFT_MAX':
            if dev.group(1) == 'CPU': csm += 1
            else: gsm += 1
        elif o == 'ARGSORT':
            if dev.group(1) == 'CPU': cas += 1
            else: gas += 1
    print(f'blocks={len(graphs)} splits={len(last)} cpu={c.get("CPU",0)} gaudi={c.get("GAUDI",0)} sha={sha} csm={csm} cas={cas} gsm={gsm} gas={gas}')
PY
)
    blocks=$(printf '%s\n' "$sd" | sed -nE 's/.*blocks=([0-9]+).*/\1/p')
    splits=$(printf '%s\n' "$sd" | sed -nE 's/.*splits=([0-9]+).*/\1/p')
    cpu=$(printf '%s\n' "$sd" | sed -nE 's/.*cpu=([0-9]+).*/\1/p')
    gaudi=$(printf '%s\n' "$sd" | sed -nE 's/.*gaudi=([0-9]+).*/\1/p')
    seqsha=$(printf '%s\n' "$sd" | sed -nE 's/.*sha=([^ ]+).*/\1/p')
    csm=$(printf '%s\n' "$sd" | sed -nE 's/.*csm=([0-9]+).*/\1/p')
    cas=$(printf '%s\n' "$sd" | sed -nE 's/.*cas=([0-9]+).*/\1/p')
    gsm=$(printf '%s\n' "$sd" | sed -nE 's/.*gsm=([0-9]+).*/\1/p')
    gas=$(printf '%s\n' "$sd" | sed -nE 's/.*gas=([0-9]+).*/\1/p')
    [ -n "$blocks" ] || blocks=0; [ -n "$splits" ] || splits=0; [ -n "$cpu" ] || cpu=0; [ -n "$gaudi" ] || gaudi=0
    [ -n "$seqsha" ] || seqsha=-; for v in csm cas gsm gas; do eval "[ -n \"\$$v\" ] || $v=0"; done
    local exp_splits exp_cpu exp_gaudi exp_csm exp_cas exp_gsm exp_gas exp_flush
    if [ "$arm" = off ]; then
        exp_splits=974; exp_cpu=487; exp_gaudi=487; exp_csm=40; exp_cas=40; exp_gsm=0; exp_gas=0; exp_flush=591
    else
        exp_splits=894; exp_cpu=447; exp_gaudi=447; exp_csm=0; exp_cas=0; exp_gsm=40; exp_gas=40; exp_flush=551
    fi
    local pmatch=MISS opmatch=MISS flush flush_ok=MISS
    if [ "$blocks" -gt 0 ] && [ "$splits" = "$exp_splits" ] && [ "$cpu" = "$exp_cpu" ] && [ "$gaudi" = "$exp_gaudi" ]; then pmatch=MATCH; fi
    if [ "$csm" = "$exp_csm" ] && [ "$cas" = "$exp_cas" ] && [ "$gsm" = "$exp_gsm" ] && [ "$gas" = "$exp_gas" ]; then opmatch=MATCH; fi
    flush=$(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')
    if [ "$flush" != "NA" ]; then
        flush_ok=$(awk -v f="$flush" -v e="$exp_flush" 'BEGIN{print (f>=e-0.5 && f<=e+0.5)?"MATCH":"MISS"}')
    fi
    common_pass "$arm" 1
    [ "$pmatch" = MATCH ] || pass=0
    [ "$opmatch" = MATCH ] || pass=0
    [ "$flush_ok" = MATCH ] || pass=0
    print_verdict "$log" "sd_${arm}" "$RUN_RC" "$pass" \
        "sched_debug: blocks=$blocks last_splits=$splits cpu=$cpu gaudi=$gaudi seq_sha=$seqsha prediction ${exp_splits}=${exp_cpu}/${exp_gaudi}: $pmatch" \
        "router_ops: cpu_softmax=$csm cpu_argsort=$cas gaudi_softmax=$gsm gaudi_argsort=$gas prediction ${exp_csm}/${exp_cas}/${exp_gsm}/${exp_gas}: $opmatch" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
        "per_token_flush_sd: $flush (prediction $exp_flush: $flush_ok)"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- attest
run_attest() {
    local log="$OUT/h1453_c70_attest.${REV}.log"
    [ ! -e "$log" ] || log="$OUT/h1453_c70_attest.${REV}.$(date +%s).log"
    local out rc ok=0
    out=$(timeout 600 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ./gaudi-bringup smoke </dev/null 2>&1); rc=$?
    [ "$rc" = 0 ] || ok=1
    printf '%s\n' "$out" | grep -aq 'gaudi-bringup: smoke OK' || ok=1
    printf '%s\n' "$out" | grep -aq '\[RUNG 1 PASS\]' || ok=1
    {
        echo "=== h1453 C70 attest @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./gaudi-bringup 2>/dev/null | tr -d '\r')"
        echo "--- BEGIN attest ---"
        printf '%s\n' "$out"
        echo "--- END attest rc=$rc ---"
        echo "  attest_rc=$rc smoke_ok_marker=$([ "$ok" = 0 ] && echo yes || echo no)"
        echo "  gate: $([ "$ok" = 0 ] && echo PASS || echo FAIL)"
    } >"$log"
    cat "$log"
    return $ok
}

# ---------------------------------------------------------------- perplexity
run_ppl() { # <arm>
    local arm=$1 model="$MODEL_A"
    [ -f "$model" ] || { echo "h1453_c70: model missing: $model" >&2; exit 1; }
    [ -f "$CORPUS" ] || { echo "h1453_c70: corpus missing: $CORPUS" >&2; exit 1; }
    local csha
    csha=$(sha256sum "$CORPUS" 2>/dev/null | awk '{print $1}')
    [ "$csha" = "$CORPUS_SHA256" ] || { echo "h1453_c70: corpus sha256 mismatch: $csha != $CORPUS_SHA256" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    local log="$OUT/h1453_c70_ppl_${arm}.${REV}.log"
    [ ! -e "$log" ] || { echo "h1453_c70: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-perplexity -m $model -f $CORPUS -c 64 -b 1 --chunks 16 -ngl 99 -nkvo -lm mmap -v  (arm=$arm)"
    write_header "$log" "ppl_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-perplexity -m "$model" -f "$CORPUS" -c 64 -b 1 --chunks 16 -ngl 99 -nkvo -lm mmap -v
    collect "$log"
    local ppl_line chunks_line ppl
    ppl_line=$(sed -E 's/\x1b\[[0-9;]*[A-Za-z]//g' "$log" 2>/dev/null | grep -aE 'Final estimate: PPL' | tail -1 | cut -c1-200)
    chunks_line=$(sed -E 's/\x1b\[[0-9;]*[A-Za-z]//g' "$log" 2>/dev/null | grep -aE '^\[1\][0-9]' | tail -1 | cut -c1-400)
    ppl=$(printf '%s\n' "$ppl_line" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')
    common_pass "$arm" 1
    [ -n "$ppl_line" ] || pass=0
    print_verdict "$log" "ppl_${arm}" "$RUN_RC" "$pass" \
        "ppl: ${ppl_line:-(none)}" \
        "ppl_value: ${ppl:-(none)}" \
        "ppl_chunks: ${chunks_line:-(none)}" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

compare_text() { # <log_on> <log_off>: compares stdout response only (RECORDED, not gated under C2)
    local lon=$1 loff=$2
    local ron roff bon bon_sha boff boff_sha ion ioff
    ron=$(grep -a 'stdout_response:' "$lon" 2>/dev/null | tail -1)
    roff=$(grep -a 'stdout_response:' "$loff" 2>/dev/null | tail -1)
    bon=$(printf '%s\n' "$ron" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\1/p')
    bon_sha=$(printf '%s\n' "$ron" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\2/p')
    boff=$(printf '%s\n' "$roff" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\1/p')
    boff_sha=$(printf '%s\n' "$roff" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\2/p')
    ion=$(grep -a 'next_token_ids:' "$lon" 2>/dev/null | tail -1 | cut -c1-120)
    ioff=$(grep -a 'next_token_ids:' "$loff" 2>/dev/null | tail -1 | cut -c1-120)
    local verdict=MISMATCH
    if [ -n "$bon" ] && [ -n "$boff" ] && [ "$bon" -gt 0 ] && [ "$boff" -gt 0 ] && [ "$bon_sha" = "$boff_sha" ]; then
        verdict=MATCH
    fi
    echo "  text_cmp: on(bytes=$bon sha=$bon_sha) off(bytes=$boff sha=$boff_sha) verdict=$verdict (recorded, C2 does not require identity)"
    echo "  text_cmp_ids: on=[$ion] off=[$ioff]"
    [ "$verdict" = MATCH ]
}

# ---------------------------------------------------------------- guards
run_guard_bench() { # <kind q4|b27|b1> <arm> <r> <logpath>
    local kind=$1 arm=$2 r=$3 log=$4 model lm ppname tgname engage=0
    if [ "$kind" = q4 ]; then
        model="$MODEL_Q4"; lm=dio; ppname=pp512; tgname=tg256; engage=1
    elif [ "$kind" = b27 ]; then
        model="$MODEL_27B"; lm=dio; ppname=pp512; tgname=tg256; engage=0
    else
        model="$MODEL_1B"; lm=dio; ppname=pp32; tgname=tg16; engage=0
    fi
    [ -f "$model" ] || { echo "h1453_c70: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_c70: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr memf mems="" _sp
    if [ "$kind" = b1 ]; then
        cmdstr="./llama-bench -m $model -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm $lm -v  (arm=$arm round=$r)"
    else
        cmdstr="./llama-bench -m $model -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm $lm -v  (arm=$arm round=$r)"
    fi
    write_header "$log" "${kind}_${arm}r${r}" "$model" "$cmdstr" "${aenv[@]}"
    if [ "$kind" = b27 ]; then
        memf="${log%.log}.mem.txt"
        { echo "--- mem before $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
        (
            while :; do
                printf '%s pswpin=%s pswpout=%s memavail_kb=%s\n' "$(date +%s)" \
                    "$(awk '/^pswpin/{print $2}' /proc/vmstat 2>/dev/null)" \
                    "$(awk '/^pswpout/{print $2}' /proc/vmstat 2>/dev/null)" \
                    "$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null)"
                sleep 1
            done
        ) >"$memf" 2>&1 &
        _sp=$!
        run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
        kill "$_sp" 2>/dev/null; wait "$_sp" 2>/dev/null
        { echo "--- mem after $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
        mems=$(mem_summary "$memf")
    else
        if [ "$kind" = b1 ]; then
            run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm "$lm" -v
        else
            run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
        fi
    fi
    collect "$log"
    local pp_r tg_r pp tg
    pp_r=$(bench_row "$log" "$ppname")
    tg_r=$(bench_row "$log" "$tgname")
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    common_pass "$arm" "$engage"
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    print_verdict "$log" "${kind}_${arm}r${r}" "$RUN_RC" "$pass" \
        "bench $ppname: ${pp_r:-(none)}" \
        "bench $tgname: ${tg_r:-(none)}" \
        "$ppname=${pp:-(none)} $tgname=${tg:-(none)} eval_runs=${C_EVAL}" \
        ${mems:+"mem: $mems file=$memf"} \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- dispatch
case "$MODE" in
    attest)
        run_attest || exit 1
        ;;
    preflight)
        PFAIL=0
        run_attest || { echo "preflight: ATTEST FAIL -- stopping"; exit 1; }
        for A in off on; do
            L="$OUT/h1453_c70_sd_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd $A (already PASS)"; continue; fi
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L"; then echo "preflight sd $A FAIL"; PFAIL=1; fi
        done
        if [ "$PFAIL" = 0 ]; then echo "preflight: PASS"; else echo "preflight: FAIL"; exit 1; fi
        ;;
    smoke)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        arm_knob_env "$ARG2"
        GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        aenv=("${GENV[@]}")
        L="$OUT/h1453_c70_smoke_${ARG2}.${REV}.log"
        [ ! -e "$L" ] || { echo "h1453_c70: log exists, refusing to overwrite: $L" >&2; exit 1; }
        write_header "$L" "smoke_${ARG2}" "$MODEL_A" "./llama-bench -m $MODEL_A -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v" "${aenv[@]}"
        run_to_log "$L" "$TMO" ./llama-bench -m "$MODEL_A" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v
        collect "$L"
        common_pass "$ARG2" 1
        print_verdict "$L" "smoke_${ARG2}" "$RUN_RC" "$pass" \
            "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
            "per_token_flush_sd: $(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')"
        [ "$pass" = 1 ] || exit 1
        echo "smoke $ARG2: PASS"
        ;;
    f8)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2|3|4|5|6|7|8) ;; *) echo "usage: $0 f8 <on|off> <1..8>" >&2; exit 2 ;; esac
        run_f8 "$ARG2" "$ARG3" "$OUT/h1453_c70_f8_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "f8 $ARG2 r$ARG3: PASS"
        ;;
    f8all)
        F8FAIL=0
        for R in 1 2 3 4 5 6 7 8; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== f8 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1453_c70_f8_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP f8 $A r$R (already PASS)"; continue; fi
                echo "--- f8 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_f8 "$A" "$R" "$L"; then echo "F8 round $R arm $A FAIL"; F8FAIL=1; break; fi
            done
            [ "$F8FAIL" = 0 ] || break
        done
        [ "$F8FAIL" = 0 ] && echo "f8all: PASS" || { echo "f8all: FAIL"; exit 1; }
        ;;
    text)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_cli_arm "$ARG2" "$OUT/h1453_c70_text_${ARG2}.${REV}.log" 64 "text_${ARG2}" "$MODEL_A" mmap || exit 1
        echo "text $ARG2: PASS"
        ;;
    textboth)
        TFAIL=0
        for A in on off; do
            L="$OUT/h1453_c70_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            echo "--- text arm $A $(date -u +%FT%TZ) ---"
            if ! run_cli_arm "$A" "$L" 64 "text_${A}" "$MODEL_A" mmap; then echo "text $A FAIL"; TFAIL=1; fi
        done
        if [ "$TFAIL" = 0 ]; then
            cmpout=$(compare_text "$OUT/h1453_c70_text_on.${REV}.log" "$OUT/h1453_c70_text_off.${REV}.log" || true)
            printf '%s\n' "$cmpout" | tee -a "$OUT/h1453_c70_textboth.${REV}.console.txt"
        fi
        [ "$TFAIL" = 0 ] && echo "textboth: PASS" || { echo "textboth: FAIL"; exit 1; }
        ;;
    textdet)
        TFAIL=0
        for A in on off; do
            L="$OUT/h1453_c70_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            if ! run_cli_arm "$A" "$L" 64 "text_${A}" "$MODEL_A" mmap; then echo "text $A FAIL"; TFAIL=1; fi
        done
        if [ "$TFAIL" = 0 ]; then
            cmpout=$(compare_text "$OUT/h1453_c70_text_on.${REV}.log" "$OUT/h1453_c70_text_off.${REV}.log" || true)
            printf '%s\n' "$cmpout" | tee -a "$OUT/h1453_c70_textboth.${REV}.console.txt"
        fi
        [ "$TFAIL" = 0 ] || { echo "textdet: text FAIL"; exit 1; }
        DFAIL=0
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1453_c70_det_onr${r}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP det on r$r (already PASS)"; continue; fi
            echo "--- det on r$r $(date -u +%FT%TZ) ---"
            if ! run_cli_arm on "$L" 16 "det_onr${r}" "$MODEL_A" mmap; then echo "det r$r FAIL"; DFAIL=1; break; fi
        done
        if [ "$DFAIL" = 0 ]; then
            ids_s=""; resp_s=""
            for r in 1 2 3 4 5 6 7 8; do
                L="$OUT/h1453_c70_det_onr${r}.${REV}.log"
                ids_s="$ids_s $(grep -a 'next_token_ids:' "$L" | tail -1 | sed -nE 's/.*sha=([^ ]+).*/\1/p')"
                resp_s="$resp_s $(grep -a 'stdout_response:' "$L" | tail -1 | sed -nE 's/.*sha=([^ ]+).*/\1/p')"
            done
            ids_u=$(printf '%s\n' $ids_s | sort -u | wc -l | tr -d ' ')
            resp_u=$(printf '%s\n' $resp_s | sort -u | wc -l | tr -d ' ')
            echo "det: ids_shas=[$ids_s ] unique=$ids_u resp_shas=[$resp_s ] unique=$resp_u"
            if [ "$ids_u" = 1 ] && [ "$resp_u" = 1 ]; then echo "det on: PASS"; else echo "det on: FAIL"; exit 1; fi
        else
            echo "det on: FAIL"; exit 1
        fi
        ;;
    sd)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_sd "$ARG2" "$OUT/h1453_c70_sd_${ARG2}.${REV}.log" || exit 1
        echo "sd $ARG2: PASS"
        ;;
    sdboth)
        SFAIL=0
        for A in off on; do
            L="$OUT/h1453_c70_sd_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd $A (already PASS)"; continue; fi
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L"; then echo "sd $A FAIL"; SFAIL=1; fi
        done
        [ "$SFAIL" = 0 ] && echo "sdboth: PASS" || { echo "sdboth: FAIL"; exit 1; }
        ;;
    det)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1453_c70_det_${ARG2}r${r}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP det $ARG2 r$r"; continue; fi
            run_cli_arm "$ARG2" "$L" 16 "det_${ARG2}r${r}" "$MODEL_A" mmap || exit 1
        done
        echo "det $ARG2: PASS"
        ;;
    ppl)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_ppl "$ARG2" || exit 1
        echo "ppl $ARG2: PASS"
        ;;
    pplboth)
        PFAIL=0
        for A in off on; do
            L="$OUT/h1453_c70_ppl_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP ppl $A (already PASS)"; continue; fi
            echo "--- ppl arm $A $(date -u +%FT%TZ) ---"
            if ! run_ppl "$A"; then echo "ppl $A FAIL"; PFAIL=1; fi
        done
        [ "$PFAIL" = 0 ] && echo "pplboth: PASS" || { echo "pplboth: FAIL"; exit 1; }
        ;;
    q4|b27|b1)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 $MODE <on|off> <1|2>" >&2; exit 2 ;; esac
        run_guard_bench "$MODE" "$ARG2" "$ARG3" "$OUT/h1453_c70_${MODE}_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "$MODE $ARG2 r$ARG3: PASS"
        ;;
    q4both|b27both|b1both)
        kind="${MODE%both}"
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== $kind round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1453_c70_${kind}_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP $kind $A r$R (already PASS)"; continue; fi
                echo "--- $kind arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_guard_bench "$kind" "$A" "$R" "$L"; then echo "$kind round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        if [ "$QFAIL" = 0 ]; then echo "${kind}both: PASS"; else echo "${kind}both: FAIL"; exit 1; fi
        ;;
esac
