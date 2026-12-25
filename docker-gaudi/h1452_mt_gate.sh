#!/bin/bash
# h1452 MT card driver -- the merge-tail gate (route-C MoE merge default ON, the
# merged-MoE graph exempt from the op-count cut, and 1-2 launch tails merged
# into the previous pass). One arm per invocation, one process at a time.
#
# ARMS (GGML_GAUDI_MOE_SLOT_MERGE, GGML_GAUDI_BATCH_CUT_TAIL_MERGE):
#   new     unset, unset -> the lane's flagless defaults (both ON)
#   old     0,     0     -> today's behaviour (flush + up-front reserve, cut as is)
#   notail  unset, 0     -> merge + exemption on, tail merge off (information)
#
# MODES:
#   attest               gaudi-bringup smoke (preflight attestation)
#   preflight            attest, then sd new, old, notail
#   smoke <arm>          one short F8 bench (-p 0 -n 4 -r 1)
#   f8 <arm> <round>     F8 bench: -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
#   f8all                8 interleaved rounds, alternating (odd: new old notail;
#                        even: notail old new)
#   text <arm>           F8 greedy 64-token llama-cli text (stdout captured)
#   textboth             text for new, old, notail; compare stdout response + ids vs old
#   textdet              textboth, then det new (8 x 16-token determinism)
#   sd <arm>             F8 scheduler dump + census: -p 0 -n 4 -r 1, GGML_SCHED_DEBUG=2
#   sdall                sd for new, old, notail
#   det <arm>            8 consecutive 16-token greedy llama-cli runs (r1..r8)
#   q4 <arm> <round>     Qwen4 Q4 guard: -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
#   q4both               2 interleaved Qwen4 Q4 rounds per arm (new, old)
#   b27 <arm> <round>    27B Q4 guard (ONE 27B load per invocation):
#                        -p 512 -n 256 -r 3 -ngl 99 -lm dio -v (+ mem/swap samples)
#   b27text <arm>        27B greedy 64-token text (ONE 27B load; + mem/swap samples)
#   b27all               b27 rounds 1-2 per arm (interleaved) then b27text (new, old)
#   b1 <arm> <round>     1B Q8_0 guard: -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm dio -v
#   b1both               2 interleaved 1B rounds per arm (new, old)
#   b1rep                repeat pair (rounds 3,4, order reversed) for the 1B mode flip
#   q4b1                 q4both then b1both
#
# Timing arms never set CLAIM_TRACE, OP_TRACE, BATCH_TRACE or SCAL_PASS_TRACE;
# inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG are unset first.
# Regime: hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1,
# PASS_CACHE=1, SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1452/ (h1452_mt_* prefix).
set -u

MODE="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
case "$MODE" in
    attest|preflight|smoke|f8|f8all|text|textboth|textdet|sd|sdall|det|diag|q4|q4both|q4b1|b27|b27text|b27all|b1|b1both|b1all|b1rep) ;;
    *) echo "usage: $0 attest | preflight | smoke <arm> | f8 <arm> <1..8> | f8all | text <arm> | textboth | textdet | sd <arm> | sdall | det <arm> | diag <arm> | q4 <arm> <1|2> | q4both | q4b1 | b27 <arm> <1|2> | b27text <arm> | b27all | b1 <arm> <1..4> | b1both | b1all | b1rep" >&2; exit 2 ;;
esac

TREE="${H1452_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1452_mt: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="3f306716a9_mt"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1452"
mkdir -p "$OUT" || exit 1

MODEL_A="$TREE/../models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf"
[ -f "$MODEL_A" ] || MODEL_A=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
MODEL_Q4="$TREE/models/Qwen4-35B-A3B-q4.gguf"
MODEL_27B="$TREE/models/Qwen3.8-27B-q4.gguf"
MODEL_1B="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1452_TIMEOUT:-5400}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so build_rev.txt; do
    [ -f "$f" ] || { echo "h1452_mt: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done
[ -x ./llama-bench ] || { echo "h1452_mt: missing ./llama-bench in $TREE" >&2; exit 1; }
[ -x ./llama-cli ] || { echo "h1452_mt: missing ./llama-cli in $TREE" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
perf_n="${perf_n:-0}"
if [ "$perf_n" -ne 0 ]; then
    echo "h1452_mt: $TREE is a profiling tree (libggml-gaudi.so has PERF_LOGGER); gate needs the release tree" >&2
    exit 1
fi
knob_n=$(grep -ao 'GGML_GAUDI_MOE_SLOT_MERGE' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
knob_n="${knob_n:-0}"
if [ "$knob_n" -le 0 ]; then
    echo "h1452_mt: $TREE libggml-gaudi.so lacks the GGML_GAUDI_MOE_SLOT_MERGE knob -- wrong binary" >&2
    exit 1
fi
tail_n=$(grep -ao 'GGML_GAUDI_BATCH_CUT_TAIL_MERGE' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
tail_n="${tail_n:-0}"
if [ "$tail_n" -le 0 ]; then
    echo "h1452_mt: $TREE libggml-gaudi.so lacks the GGML_GAUDI_BATCH_CUT_TAIL_MERGE knob -- wrong binary" >&2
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

arm_ok() { case "$1" in new|old|notail) return 0 ;; *) return 1 ;; esac; }
arm_knob_env() { # fills KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        new)    ;;
        old)    KNOB_ENV+=("GGML_GAUDI_MOE_SLOT_MERGE=0" "GGML_GAUDI_BATCH_CUT_TAIL_MERGE=0") ;;
        notail) KNOB_ENV+=("GGML_GAUDI_BATCH_CUT_TAIL_MERGE=0") ;;
        *) echo "h1452_mt: bad arm '$1'" >&2; exit 2 ;;
    esac
}
expect_merge() { # <arm>: the expected value of GGML_GAUDI_MOE_SLOT_MERGE in [gaudi-knobs]
    case "$1" in
        new|notail) echo "(unset)" ;;
        old)        echo "0" ;;
    esac
}
expect_tail() { # <arm>: the expected value of GGML_GAUDI_BATCH_CUT_TAIL_MERGE in [gaudi-knobs]
    case "$1" in
        new)        echo "(unset)" ;;
        old|notail) echo "0" ;;
    esac
}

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
            # interleave after the value inside the [gaudi-knobs] line (seen once:
            # PASS_CACHE=1I ggml-gaudi: ...); normal knob values are unaffected.
    printf '%s' "$1" | sed -E 's/^([0-9]+)[A-Za-z]$/\1/; s/^\(unset\)[A-Za-z]$/(unset)/; s/^\(empty\)[A-Za-z]$/(empty)/'
}
val_or_unset() { # <name>
    local v
    v=$(kv "$1"); v=$(normval "$v")
    echo "${v:-(unset)}"
}

collect() { # <log> [outfile]; sets ATT MOCK FAULT STOP ERRH ALINE L10_LINE HITS CENSUS MULTI CLOSER KNOBS C_EVAL C_* and K_*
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
    K_MSM=$(val_or_unset GGML_GAUDI_MOE_SLOT_MERGE)
    K_TAIL=$(val_or_unset GGML_GAUDI_BATCH_CUT_TAIL_MERGE)
    K_TPC=$(val_or_unset GGML_GAUDI_MOE_SLOT_TPC)
    K_CUT=$(val_or_unset GGML_GAUDI_BATCH_CUT_OPS)
    K_PC=$(val_or_unset GGML_GAUDI_PASS_CACHE)
    K_RN=$(val_or_unset GGML_GAUDI_ROUTER_NORM_EXACT)
    K_CT=$(val_or_unset GGML_GAUDI_CLAIM_TRACE)
    K_OT=$(val_or_unset GGML_GAUDI_OP_TRACE)
    K_BT=$(val_or_unset GGML_GAUDI_BATCH_TRACE)
    K_ST=$(val_or_unset GGML_GAUDI_SCAL_PASS_TRACE)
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
    echo "knobs: MOE_SLOT_MERGE=$K_MSM BATCH_CUT_TAIL_MERGE=$K_TAIL MOE_SLOT_TPC=$K_TPC BATCH_CUT_OPS=$K_CUT ROUTER_NORM_EXACT=$K_RN PASS_CACHE=$K_PC CLAIM_TRACE=$K_CT OP_TRACE=$K_OT BATCH_TRACE=$K_BT SCAL_PASS_TRACE=$K_ST"
}
traces_off() {
    [ "$K_CT" = "(unset)" ] && [ "$K_OT" = "(unset)" ] && [ "$K_BT" = "(unset)" ] && [ "$K_ST" = "(unset)" ]
}

write_header() { # <log> <label> <model> <cmdstr> <aenv...>
    local log=$1 label=$2 model=$3 cmdstr=$4; shift 4
    {
        echo "=== h1452 MT $label @ rev=$REV lane=h1452-merge-tail $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "lib_merge_knob_strings: $knob_n"
        echo "lib_tail_knob_strings: $tail_n"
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

common_pass() { # <arm>; sets pass=1/0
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
    [ "$K_MSM" = "$(expect_merge "$1")" ] || pass=0
    [ "$K_TAIL" = "$(expect_tail "$1")" ] || pass=0
    [ "$K_TPC" = "(unset)" ] || pass=0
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

mem_state() { # describe host memory and swap counters
    echo "free -g:"
    if command -v free >/dev/null 2>&1; then free -g 2>&1 || true; else grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo 2>&1 || true; fi
    echo "pswp: $(grep -E '^(pswpin|pswpout)' /proc/vmstat 2>/dev/null | tr '\n' ' ')"
}
mem_summary() { # <memf>: samples, swap deltas, min MemAvailable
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
    [ -f "$model" ] || { echo "h1452_mt: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_mt: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm $lm -v  (arm=$arm round=$rnd)"
    write_header "$log" "f8_${arm}r${rnd}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local pp_r tg_r pp tg
    pp_r=$(bench_row "$log" pp512)
    tg_r=$(bench_row "$log" tg128)
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    common_pass "$arm"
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
ids_of() { # <log>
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
    [ -f "$model" ] || { echo "h1452_mt: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_mt: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    common_pass "$arm"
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
    [ ! -e "$log" ] || { echo "h1452_mt: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2, arm=$arm)"
    write_header "$log" "sd_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local sd blocks splits cpu gaudi
    sd=$(python3 -I - "$log" <<'PY'
import re, sys, collections
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
tok = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs')
graphs = []; cur = None
for m in tok.finditer(t):
    if m.group(1) == '0':
        cur = []; graphs.append(cur)
    if cur is not None:
        cur.append(m.group(2))
if not graphs:
    print('blocks=0 splits=0 cpu=0 gaudi=0')
else:
    last = graphs[-1]; c = collections.Counter(last)
    print(f'blocks={len(graphs)} splits={len(last)} cpu={c.get("CPU",0)} gaudi={c.get("GAUDI",0)}')
PY
)
    blocks=$(printf '%s\n' "$sd" | sed -nE 's/.*blocks=([0-9]+).*/\1/p')
    splits=$(printf '%s\n' "$sd" | sed -nE 's/.*splits=([0-9]+).*/\1/p')
    cpu=$(printf '%s\n' "$sd" | sed -nE 's/.*cpu=([0-9]+).*/\1/p')
    gaudi=$(printf '%s\n' "$sd" | sed -nE 's/.*gaudi=([0-9]+).*/\1/p')
    [ -n "$blocks" ] || blocks=0; [ -n "$splits" ] || splits=0; [ -n "$cpu" ] || cpu=0; [ -n "$gaudi" ] || gaudi=0
    local pmatch=MISS
    if [ "$blocks" -gt 0 ] && [ "$splits" = 1054 ] && [ "$cpu" = 527 ] && [ "$gaudi" = 527 ]; then pmatch=MATCH; fi
    local flush flush_ok=INFO
    flush=$(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')
    if [ "$arm" = old ] && [ "$flush" != "NA" ]; then
        flush_ok=$(awk -v f="$flush" 'BEGIN{print (f>=849.5 && f<=850.5)?"MATCH":"MISS"}')
    elif [ "$flush" != "NA" ]; then
        flush_ok=REPORTED
    fi
    common_pass "$arm"
    [ "$pmatch" = MATCH ] || pass=0
    [ "$flush_ok" != MISS ] || pass=0
    print_verdict "$log" "sd_${arm}" "$RUN_RC" "$pass" \
        "sched_debug: blocks=$blocks last_splits=$splits cpu=$cpu gaudi=$gaudi prediction 1054=527/527: $pmatch" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
        "per_token_flush_sd: $flush (old=850; new expected ~619 or 578; notail info: $flush_ok)"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- attest
run_attest() {
    local log="$OUT/h1452_mt_attest.${REV}.log"
    [ ! -e "$log" ] || log="$OUT/h1452_mt_attest.${REV}.$(date +%s).log"
    local out rc ok=0
    out=$(timeout 600 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ./gaudi-bringup smoke </dev/null 2>&1); rc=$?
    [ "$rc" = 0 ] || ok=1
    printf '%s\n' "$out" | grep -aq 'gaudi-bringup: smoke OK' || ok=1
    printf '%s\n' "$out" | grep -aq '\[RUNG 1 PASS\]' || ok=1
    {
        echo "=== h1452 MT attest @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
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

# ---------------------------------------------------------------- guards
run_guard_bench() { # <kind q4|b1> <arm> <r> <logpath>
    local kind=$1 arm=$2 r=$3 log=$4 model lm ppname tgname
    if [ "$kind" = q4 ]; then
        model="$MODEL_Q4"; lm=dio; ppname=pp512; tgname=tg256
    else
        model="$MODEL_1B"; lm=dio; ppname=pp32; tgname=tg16
    fi
    [ -f "$model" ] || { echo "h1452_mt: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_mt: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr
    if [ "$kind" = q4 ]; then
        cmdstr="./llama-bench -m $model -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm $lm -v  (arm=$arm round=$r)"
    else
        cmdstr="./llama-bench -m $model -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm $lm -v  (arm=$arm round=$r)"
    fi
    write_header "$log" "${kind}_${arm}r${r}" "$model" "$cmdstr" "${aenv[@]}"
    if [ "$kind" = q4 ]; then
        run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
    else
        run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm "$lm" -v
    fi
    collect "$log"
    local pp_r tg_r pp tg
    pp_r=$(bench_row "$log" "$ppname")
    tg_r=$(bench_row "$log" "$tgname")
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    common_pass "$arm"
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    print_verdict "$log" "${kind}_${arm}r${r}" "$RUN_RC" "$pass" \
        "bench $ppname: ${pp_r:-(none)}" \
        "bench $tgname: ${tg_r:-(none)}" \
        "$ppname=${pp:-(none)} $tgname=${tg:-(none)} eval_runs=${C_EVAL}" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

run_b27() { # <arm> <r> <logpath>
    local arm=$1 r=$2 log=$3 model="$MODEL_27B" lm=dio
    [ -f "$model" ] || { echo "h1452_mt: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_mt: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local memf="${log%.log}.mem.txt"
    local cmdstr="./llama-bench -m $model -p 512 -n 256 -r 3 -ngl 99 -lm $lm -v  (arm=$arm round=$r)"
    write_header "$log" "b27_${arm}r${r}" "$model" "$cmdstr" "${aenv[@]}"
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
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 256 -r 3 -ngl 99 -lm "$lm" -v
    kill "$_sp" 2>/dev/null; wait "$_sp" 2>/dev/null
    { echo "--- mem after $(date -u +%FT%TZ) ---"; mem_state; } >>"$log"
    collect "$log"
    local pp_r tg_r pp tg mems
    pp_r=$(bench_row "$log" pp512)
    tg_r=$(bench_row "$log" tg256)
    pp=$(numval "$pp_r")
    tg=$(numval "$tg_r")
    mems=$(mem_summary "$memf")
    common_pass "$arm"
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    print_verdict "$log" "b27_${arm}r${r}" "$RUN_RC" "$pass" \
        "bench pp512: ${pp_r:-(none)}" \
        "bench tg256: ${tg_r:-(none)}" \
        "pp512=${pp:-(none)} tg256=${tg:-(none)} eval_runs=${C_EVAL}" \
        "mem: $mems file=$memf" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

compare_text() { # <log_a> <log_ref>; compares stdout response and next-token ids
    local la=$1 lref=$2
    local ra rref ba bsha_a b_ref bsha_ref n_a n_ref sha_a sha_ref
    ra=$(grep -a 'stdout_response:' "$la" 2>/dev/null | tail -1)
    rref=$(grep -a 'stdout_response:' "$lref" 2>/dev/null | tail -1)
    ba=$(printf '%s\n' "$ra" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\1/p')
    bsha_a=$(printf '%s\n' "$ra" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\2/p')
    b_ref=$(printf '%s\n' "$rref" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\1/p')
    bsha_ref=$(printf '%s\n' "$rref" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\2/p')
    local ia iref
    ia=$(grep -a 'next_token_ids:' "$la" 2>/dev/null | tail -1)
    iref=$(grep -a 'next_token_ids:' "$lref" 2>/dev/null | tail -1)
    n_a=$(printf '%s\n' "$ia" | sed -nE 's/.*n=([0-9]+) sha=([^ ]+).*/\1/p')
    n_ref=$(printf '%s\n' "$iref" | sed -nE 's/.*n=([0-9]+) sha=([^ ]+).*/\1/p')
    sha_a=$(printf '%s\n' "$ia" | sed -nE 's/.*n=([0-9]+) sha=([^ ]+).*/\2/p')
    sha_ref=$(printf '%s\n' "$iref" | sed -nE 's/.*n=([0-9]+) sha=([^ ]+).*/\2/p')
    local verdict=MISMATCH
    if [ -n "$ba" ] && [ -n "$b_ref" ] && [ "$ba" -gt 0 ] && [ "$b_ref" -gt 0 ] && [ "$bsha_a" = "$bsha_ref" ] &&
       [ "$n_a" = "64" ] && [ "$n_ref" = "64" ] && [ -n "$sha_a" ] && [ "$sha_a" = "$sha_ref" ]; then
        verdict=MATCH
    fi
    echo "  text_cmp_a: $la response(bytes=$ba sha=$bsha_a) ids(n=$n_a sha=$sha_a)"
    echo "  text_cmp_ref: $lref response(bytes=$b_ref sha=$bsha_ref) ids(n=$n_ref sha=$sha_ref)"
    echo "  text_cmp: verdict=$verdict"
    [ "$verdict" = MATCH ]
}

# ---------------------------------------------------------------- dispatch
case "$MODE" in
    attest)
        run_attest || exit 1
        ;;
    smoke)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        arm_knob_env "$ARG2"
        GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
        aenv=("${GENV[@]}")
        L="$OUT/h1452_mt_smoke_${ARG2}.${REV}.log"
        [ ! -e "$L" ] || { echo "h1452_mt: log exists, refusing to overwrite: $L" >&2; exit 1; }
        write_header "$L" "smoke_${ARG2}" "$MODEL_A" "./llama-bench -m $MODEL_A -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v" "${aenv[@]}"
        run_to_log "$L" "$TMO" ./llama-bench -m "$MODEL_A" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v
        collect "$L"
        common_pass "$ARG2"
        print_verdict "$L" "smoke_${ARG2}" "$RUN_RC" "$pass" \
            "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
            "per_token_flush_sd: $(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')"
        [ "$pass" = 1 ] || exit 1
        echo "smoke $ARG2: PASS"
        ;;
    preflight)
        PFAIL=0
        run_attest || { echo "preflight: ATTEST FAIL -- stopping"; exit 1; }
        for A in new old notail; do
            L="$OUT/h1452_mt_sd_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd $A (already PASS)"; continue; fi
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L"; then echo "preflight sd $A FAIL"; PFAIL=1; fi
        done
        if [ "$PFAIL" = 0 ]; then echo "preflight: PASS"; else echo "preflight: FAIL"; exit 1; fi
        ;;
    f8)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2|3|4|5|6|7|8) ;; *) echo "usage: $0 f8 <new|old|notail> <1..8>" >&2; exit 2 ;; esac
        run_f8 "$ARG2" "$ARG3" "$OUT/h1452_mt_f8_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "f8 $ARG2 r$ARG3: PASS"
        ;;
    f8all)
        F8FAIL=0
        for R in 1 2 3 4 5 6 7 8; do
            if [ $((R % 2)) = 1 ]; then ARMS=(new old notail); else ARMS=(notail old new); fi
            echo "=== f8 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_mt_f8_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP f8 $A r$R (already PASS)"; continue; fi
                echo "--- f8 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_f8 "$A" "$R" "$L"; then echo "F8 round $R arm $A FAIL"; F8FAIL=1; break; fi
            done
            [ "$F8FAIL" = 0 ] || break
        done
        [ "$F8FAIL" = 0 ] && echo "f8all: PASS" || { echo "f8all: FAIL"; exit 1; }
        ;;
    cleantext)
        # One-off: the first text attempt (2026-12-24T18:38Z) hit a driver
        # perf_line parse bug (the model text itself was identical); drop its
        # logs so the clean rerun can write the canonical names.
        rm -f "$OUT/h1452_mt_text_on.${REV}.log" "$OUT/h1452_mt_text_on.${REV}.stdout.txt" \
              "$OUT/h1452_mt_text_off.${REV}.log" "$OUT/h1452_mt_text_off.${REV}.stdout.txt"
        echo "cleantext: removed stale text logs for rev=$REV"
        ;;
    text)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_cli_arm "$ARG2" "$OUT/h1452_mt_text_${ARG2}.${REV}.log" 64 "text_${ARG2}" "$MODEL_A" mmap || exit 1
        echo "text $ARG2: PASS"
        ;;
    textboth)
        TFAIL=0
        for A in new old notail; do
            L="$OUT/h1452_mt_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            echo "--- text arm $A $(date -u +%FT%TZ) ---"
            if ! run_cli_arm "$A" "$L" 64 "text_${A}" "$MODEL_A" mmap; then echo "text $A FAIL"; TFAIL=1; fi
        done
        if [ "$TFAIL" = 0 ]; then
            for A in new notail; do
                cmpout=$(compare_text "$OUT/h1452_mt_text_${A}.${REV}.log" "$OUT/h1452_mt_text_old.${REV}.log"); cmprc=$?
                printf '  [%s vs old]\n%s\n' "$A" "$cmpout" | tee -a "$OUT/h1452_mt_textboth.${REV}.console.txt"
                [ "$A" = new ] && [ "$cmprc" != 0 ] && TFAIL=1
            done
        fi
        [ "$TFAIL" = 0 ] && echo "textboth: PASS" || { echo "textboth: FAIL"; exit 1; }
        ;;
    textdet)
        TFAIL=0
        for A in new old notail; do
            L="$OUT/h1452_mt_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            if ! run_cli_arm "$A" "$L" 64 "text_${A}" "$MODEL_A" mmap; then echo "text $A FAIL"; TFAIL=1; fi
        done
        if [ "$TFAIL" = 0 ]; then
            for A in new notail; do
                cmpout=$(compare_text "$OUT/h1452_mt_text_${A}.${REV}.log" "$OUT/h1452_mt_text_old.${REV}.log"); cmprc=$?
                printf '  [%s vs old]\n%s\n' "$A" "$cmpout" | tee -a "$OUT/h1452_mt_textboth.${REV}.console.txt"
                [ "$A" = new ] && [ "$cmprc" != 0 ] && TFAIL=1
            done
        fi
        [ "$TFAIL" = 0 ] || { echo "textdet: text FAIL"; exit 1; }
        DFAIL=0
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1452_mt_det_newr${r}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP det new r$r (already PASS)"; continue; fi
            echo "--- det new r$r $(date -u +%FT%TZ) ---"
            if ! run_cli_arm new "$L" 16 "det_newr${r}" "$MODEL_A" mmap; then echo "det r$r FAIL"; DFAIL=1; break; fi
        done
        if [ "$DFAIL" = 0 ]; then
            ids_s=""; resp_s=""
            for r in 1 2 3 4 5 6 7 8; do
                L="$OUT/h1452_mt_det_newr${r}.${REV}.log"
                ids_s="$ids_s $(grep -a 'next_token_ids:' "$L" | tail -1 | sed -nE 's/.*sha=([^ ]+).*/\1/p')"
                resp_s="$resp_s $(grep -a 'stdout_response:' "$L" | tail -1 | sed -nE 's/.*sha=([^ ]+).*/\1/p')"
            done
            ids_u=$(printf '%s\n' $ids_s | sort -u | wc -l | tr -d ' ')
            resp_u=$(printf '%s\n' $resp_s | sort -u | wc -l | tr -d ' ')
            echo "det: ids_shas=[$ids_s ] unique=$ids_u resp_shas=[$resp_s ] unique=$resp_u"
            if [ "$ids_u" = 1 ] && [ "$resp_u" = 1 ]; then echo "det new: PASS"; else echo "det new: FAIL"; exit 1; fi
        else
            echo "det new: FAIL"; exit 1
        fi
        ;;
    diag)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        arm_knob_env "$ARG2"
        GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"} "GGML_GAUDI_OP_TRACE=1" "GGML_GAUDI_BATCH_TRACE=1" "GGML_GAUDI_Q8_TRACE=1")
        aenv=("${GENV[@]}")
        L="$OUT/h1452_mt_diag_${ARG2}.${REV}.log"
        [ ! -e "$L" ] || { echo "h1452_mt: log exists, refusing to overwrite: $L" >&2; exit 1; }
        write_header "$L" "diag_${ARG2}" "$MODEL_A" "./llama-bench -m $MODEL_A -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v (traces ON, arm=$ARG2)" "${aenv[@]}"
        run_to_log "$L" "$TMO" ./llama-bench -m "$MODEL_A" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v
        collect "$L"
        print_verdict "$L" "diag_${ARG2}" "$RUN_RC" 1 \
            "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
            "per_token_flush_sd: $(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')"
        echo "diag $ARG2: done"
        ;;
    sd)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_sd "$ARG2" "$OUT/h1452_mt_sd_${ARG2}.${REV}.log" || exit 1
        echo "sd $ARG2: PASS"
        ;;
    sdall)
        SFAIL=0
        for A in new old notail; do
            L="$OUT/h1452_mt_sd_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd $A (already PASS)"; continue; fi
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L"; then echo "sd $A FAIL"; SFAIL=1; fi
        done
        [ "$SFAIL" = 0 ] && echo "sdall: PASS" || { echo "sdall: FAIL"; exit 1; }
        ;;
    det)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1452_mt_det_${ARG2}r${r}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP det $ARG2 r$r"; continue; fi
            run_cli_arm "$ARG2" "$L" 16 "det_${ARG2}r${r}" "$MODEL_A" mmap || exit 1
        done
        echo "det $ARG2: PASS"
        ;;
    q4)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 q4 <new|old|notail> <1|2>" >&2; exit 2 ;; esac
        run_guard_bench q4 "$ARG2" "$ARG3" "$OUT/h1452_mt_q4_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "q4 $ARG2 r$ARG3: PASS"
        ;;
    q4both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(new old); else ARMS=(old new); fi
            echo "=== q4 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_mt_q4_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP q4 $A r$R (already PASS)"; continue; fi
                echo "--- q4 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_guard_bench q4 "$A" "$R" "$L"; then echo "q4 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "q4both: PASS" || { echo "q4both: FAIL"; exit 1; }
        ;;
    b1)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2|3|4) ;; *) echo "usage: $0 b1 <new|old|notail> <1..4>" >&2; exit 2 ;; esac
        run_guard_bench b1 "$ARG2" "$ARG3" "$OUT/h1452_mt_b1_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b1 $ARG2 r$ARG3: PASS"
        ;;
    q4b1)
        QFAIL=0
        for KIND in q4 b1; do
            for R in 1 2; do
                if [ $((R % 2)) = 1 ]; then ARMS=(new old); else ARMS=(old new); fi
                echo "=== $KIND round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
                for A in "${ARMS[@]}"; do
                    L="$OUT/h1452_mt_${KIND}_${A}r${R}.${REV}.log"
                    if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP $KIND $A r$R (already PASS)"; continue; fi
                    echo "--- $KIND arm $A round $R $(date -u +%FT%TZ) ---"
                    if ! run_guard_bench "$KIND" "$A" "$R" "$L"; then echo "$KIND round $R arm $A FAIL"; QFAIL=1; fi
                done
            done
        done
        [ "$QFAIL" = 0 ] && echo "q4b1: PASS" || { echo "q4b1: FAIL"; exit 1; }
        ;;
    cleanb1)
        # One-off: drop the b1 r1/r2 logs whose gate verdict was hit by the
        # numval parse bug (missing the nkvo column; the rows themselves are fine).
        rm -f "$OUT"/h1452_mt_b1_onr1.${REV}.log "$OUT"/h1452_mt_b1_offr1.${REV}.log \
              "$OUT"/h1452_mt_b1_offr2.${REV}.log "$OUT"/h1452_mt_b1_onr2.${REV}.log
        echo "cleanb1: removed stale b1 r1/r2 logs for rev=$REV"
        ;;
    b1all)
        QFAIL=0
        for R in 1 2 3 4; do
            case "$R" in
                1) ARMS=(new old) ;;
                2) ARMS=(old new) ;;
                3) ARMS=(old new) ;;
                4) ARMS=(new old) ;;
            esac
            echo "=== b1 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_mt_b1_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b1 $A r$R (already PASS)"; continue; fi
                echo "--- b1 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_guard_bench b1 "$A" "$R" "$L"; then echo "b1 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "b1all: PASS" || { echo "b1all: FAIL"; exit 1; }
        ;;
    b1both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(new old); else ARMS=(old new); fi
            echo "=== b1 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_mt_b1_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b1 $A r$R (already PASS)"; continue; fi
                echo "--- b1 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_guard_bench b1 "$A" "$R" "$L"; then echo "b1 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "b1both: PASS" || { echo "b1both: FAIL"; exit 1; }
        ;;
    b1rep)
        QFAIL=0
        for R in 3 4; do
            if [ "$R" = 3 ]; then ARMS=(old new); else ARMS=(new old); fi
            echo "=== b1 repeat round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_mt_b1_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b1 $A r$R (already PASS)"; continue; fi
                echo "--- b1 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_guard_bench b1 "$A" "$R" "$L"; then echo "b1 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "b1rep: PASS" || { echo "b1rep: FAIL"; exit 1; }
        ;;
    b27)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 b27 <new|old|notail> <1|2>" >&2; exit 2 ;; esac
        run_b27 "$ARG2" "$ARG3" "$OUT/h1452_mt_b27_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b27 $ARG2 r$ARG3: PASS"
        ;;
    b27text)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_cli_arm "$ARG2" "$OUT/h1452_mt_b27text_${ARG2}.${REV}.log" 64 "b27text_${ARG2}" "$MODEL_27B" dio 1 || exit 1
        echo "b27text $ARG2: PASS"
        ;;
    b27all)
        BFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(new old); else ARMS=(old new); fi
            echo "=== b27 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_mt_b27_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b27 $A r$R (already PASS)"; continue; fi
                echo "--- b27 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_b27 "$A" "$R" "$L"; then echo "b27 round $R arm $A FAIL"; BFAIL=1; fi
            done
        done
        for A in new old; do
            L="$OUT/h1452_mt_b27text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b27text $A (already PASS)"; continue; fi
            echo "--- b27text arm $A $(date -u +%FT%TZ) ---"
            if ! run_cli_arm "$A" "$L" 64 "b27text_${A}" "$MODEL_27B" dio 1; then echo "b27text $A FAIL"; BFAIL=1; fi
        done
        if [ "$BFAIL" = 0 ]; then
            cmpout=$(compare_text "$OUT/h1452_mt_b27text_new.${REV}.log" "$OUT/h1452_mt_b27text_old.${REV}.log"); cmprc=$?
            printf '%s\n' "$cmpout" | tee -a "$OUT/h1452_mt_b27all.${REV}.console.txt"
            [ "$cmprc" = 0 ] || BFAIL=1
        fi
        [ "$BFAIL" = 0 ] && echo "b27all: PASS" || { echo "b27all: FAIL"; exit 1; }
        ;;
esac
