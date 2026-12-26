#!/bin/bash
# h1456 card driver -- strict-opt-in gate for GGML_GAUDI_MOE_SLOT_WIDE
# (route-C MoE FP8 slot GEMV: wide 4-row work item for shapes with K >= 1024
# and N >= 4; gate/up 2048x512 wide, down 512x2048 stays on the base body).
# One arm per invocation, one process at a time.
#
# ARMS (GGML_GAUDI_MOE_SLOT_WIDE, default OFF):
#   on    =1     -> qualifying shapes launch ggml_moe_f8_slot_gemv_kc_wide
#   off   unset  -> shipped default, base kernel only
#
# MODES:
#   attest               gaudi-bringup smoke (preflight attestation)
#   preflight            attest, then sd off/on, then trace off/on
#   smoke <arm>          one short F8 bench (-p 0 -n 4 -r 1)
#   f8 <arm> <round>     F8 bench: -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
#   f8all                8 interleaved rounds (odd: on off; even: off on)
#   text <arm>           F8 greedy 64-token llama-cli text (stdout captured)
#   textboth             text on/off, compare ids and stdout response sha
#   det <arm>            8 consecutive 16-token greedy llama-cli runs (r1..r8)
#   sd <arm>             F8 scheduler dump + census: -p 0 -n 4 -r 1, GGML_SCHED_DEBUG=2
#   sdboth               sd off then sd on
#   trace <arm>          F8 short run with GGML_GAUDI_Q8_TRACE=1 (launch census)
#   traceboth            trace off then trace on
#   q4 <arm> <round>     Qwen4 Q4 guard: -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
#   q4both               2 interleaved Qwen4 Q4 rounds per arm
#   b27 <arm> <round>    27B Q4 guard: -p 512 -n 256 -r 3 -ngl 99 -lm dio -v
#   b27both              2 interleaved 27B rounds per arm (ONE 27B load each)
#   b1 <arm> <round>     1B Q8_0 guard: -p 32 -n 16 -r 2 -ngl 99 -nkvo 1 -lm dio -v
#   b1both               2 interleaved 1B rounds per arm
#
# Timing arms never set CLAIM_TRACE, OP_TRACE, BATCH_TRACE or SCAL_PASS_TRACE;
# inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG are unset first.
# GGML_GAUDI_LAUNCH_TIMING=1 is set on every arm so each run carries the
# [gaudi-timing] bucket summary (the run-to-run state indicator); it is
# symmetric across arms and does not change the carrier.
# Regime: hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1,
# PASS_CACHE=1, SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1456/.
set -u

MODE="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
case "$MODE" in
    attest|preflight|smoke|f8|f8all|text|textboth|det|sd|sd12|sdboth|trace|traceboth|tracefull|q4|q4both|b27|b27both|b1|b1both) ;;
    *) echo "usage: $0 attest | preflight | smoke <arm> | f8 <arm> <1..8> | f8all | text <arm> | textboth | det <arm> | sd <arm> | sdboth | trace <arm> | traceboth | q4 <arm> <1|2> | q4both | b27 <arm> <1|2> | b27both | b1 <arm> <1|2> | b1both" >&2; exit 2 ;;
esac

TREE="${H1456_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1456: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1456_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1456"
mkdir -p "$OUT" || exit 1

MODEL_A="$TREE/../models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf"
[ -f "$MODEL_A" ] || MODEL_A=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
MODEL_Q4="$TREE/../models/Qwen4-35B-A3B-q4.gguf"
[ -f "$MODEL_Q4" ] || MODEL_Q4=/mnt/models/Qwen4-35B-A3B-q4.gguf
MODEL_27B="$TREE/../models/Qwen3.8-27B-q4.gguf"
[ -f "$MODEL_27B" ] || MODEL_27B=/mnt/models/Qwen3.8-27B-q4.gguf
MODEL_1B="$TREE/../models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
[ -f "$MODEL_1B" ] || MODEL_1B=/mnt/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1456_TIMEOUT:-7200}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin kernels/moe_f8_slot_gemv_kc_gaudi2.o kernels/moe_f8_slot_gemv_kc_wide_gaudi2.o libscal.so libhl_logger.so build_rev.txt; do
    [ -f "$f" ] || { echo "h1456: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done
[ -x ./llama-bench ] || { echo "h1456: missing ./llama-bench in $TREE" >&2; exit 1; }
[ -x ./llama-cli ] || { echo "h1456: missing ./llama-cli in $TREE" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
perf_n="${perf_n:-0}"
if [ "$perf_n" -ne 0 ]; then
    echo "h1456: $TREE is a profiling tree (libggml-gaudi.so has PERF_LOGGER); gate needs the release tree" >&2
    exit 1
fi
knob_n=$(grep -ao 'GGML_GAUDI_MOE_SLOT_WIDE' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
knob_n="${knob_n:-0}"
if [ "$knob_n" -le 0 ]; then
    echo "h1456: $TREE libggml-gaudi.so lacks the GGML_GAUDI_MOE_SLOT_WIDE knob -- wrong binary" >&2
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
    "GGML_GAUDI_LAUNCH_TIMING=1"
)

arm_ok() { case "$1" in on|off) return 0 ;; *) return 1 ;; esac; }
arm_knob_env() { # fills KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        on)  KNOB_ENV+=("GGML_GAUDI_MOE_SLOT_WIDE=1") ;;
        off) ;;
        *) echo "h1456: bad arm '$1'" >&2; exit 2 ;;
    esac
}
expect_wide() { # <arm>: expected GGML_GAUDI_MOE_SLOT_WIDE in [gaudi-knobs]
    case "$1" in
        on)  echo "1" ;;
        off) echo "(unset)" ;;
    esac
}
knob_off_or_unset() { # true when the knob is OFF: unset, empty or "0"
    case "$1" in "(unset)"|"(empty)"|""|"0") return 0 ;; *) return 1 ;; esac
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
normval() { # strip a stray single-letter INFO marker a concurrent stderr thread can interleave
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
    K_WIDE=$(val_or_unset GGML_GAUDI_MOE_SLOT_WIDE)
    K_TPC=$(val_or_unset GGML_GAUDI_MOE_SLOT_TPC)
    K_CUT=$(val_or_unset GGML_GAUDI_BATCH_CUT_OPS)
    K_PC=$(val_or_unset GGML_GAUDI_PASS_CACHE)
    K_TL=$(val_or_unset GGML_GAUDI_LAUNCH_TIMING)
    K_CT=$(val_or_unset GGML_GAUDI_CLAIM_TRACE)
    K_OT=$(val_or_unset GGML_GAUDI_OP_TRACE)
    K_BT=$(val_or_unset GGML_GAUDI_BATCH_TRACE)
    K_ST=$(val_or_unset GGML_GAUDI_SCAL_PASS_TRACE)
    WIDE_LOAD=$(grep -ac 'ggml-gaudi: kernel ggml_moe_f8_slot_gemv_kc_wide:' "$log" 2>/dev/null || true)
    WIDE_LOAD=${WIDE_LOAD:-0}
    BASE_LOAD=$(grep -ac 'ggml-gaudi: kernel ggml_moe_f8_slot_gemv_kc:' "$log" 2>/dev/null || true)
    BASE_LOAD=${BASE_LOAD:-0}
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
    TIMING_SUM=$(grep -a '^\[gaudi-timing\]' "$log" 2>/dev/null | grep -aE 'build |stage |compute |submit |wait |host_map|unmap |copy bytes:|copy sites:' | tr '\n' '|' | cut -c1-900)
}

knob_line() {
    echo "knobs: MOE_SLOT_WIDE=$K_WIDE MOE_SLOT_TPC=$K_TPC BATCH_CUT_OPS=$K_CUT PASS_CACHE=$K_PC LAUNCH_TIMING=$K_TL CLAIM_TRACE=$K_CT OP_TRACE=$K_OT BATCH_TRACE=$K_BT SCAL_PASS_TRACE=$K_ST"
}
traces_off() {
    [ "$K_CT" = "(unset)" ] && [ "$K_OT" = "(unset)" ] && [ "$K_BT" = "(unset)" ] && [ "$K_ST" = "(unset)" ]
}

write_header() { # <log> <label> <model> <cmdstr> <aenv...>
    local log=$1 label=$2 model=$3 cmdstr=$4; shift 4
    {
        echo "=== h1456 MOE_SLOT_WIDE $label @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "kernels_md5: $(md5sum kernels/moe_f8_slot_gemv_kc_gaudi2.o kernels/moe_f8_slot_gemv_kc_wide_gaudi2.o 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "lib_wide_knob_strings: $knob_n"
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
        echo "  kernels_loaded: wide=${WIDE_LOAD} base=${BASE_LOAD}"
        echo "  L10: ${L10_LINE:-(missing)} (hits=$HITS)"
        echo "  L10CEN: ${CENSUS:-(none)}"
        echo "  L10MULTI: ${MULTI:-(none)}"
        echo "  closer: ${CLOSER:-(none)}"
        echo "  timing: ${TIMING_SUM:-(none)}"
        local x
        for x in "$@"; do echo "  $x" | cut -c1-700; done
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
    case "$1" in
        on)  [ "$K_WIDE" = "1" ] || pass=0 ;;
        off) knob_off_or_unset "$K_WIDE" || pass=0 ;;
        *)   pass=0 ;;
    esac
    [ "$K_CUT" = "(unset)" ] || pass=0
    [ "$K_PC" = "1" ] || pass=0
    [ "$K_TL" = "1" ] || pass=0
    traces_off || pass=0
}
kernel_load_pass() { # <arm> <expect_wide_loaded:0|1> <expect_base_loaded:0|1>
    local arm=$1 ew=$2 eb=$3
    if [ "$arm" = on ]; then
        [ "$K_WIDE" = "1" ] || pass=0
    else
        knob_off_or_unset "$K_WIDE" || pass=0
    fi
    if [ "$ew" = 1 ]; then [ "$WIDE_LOAD" -ge 1 ] || pass=0; else [ "$WIDE_LOAD" -eq 0 ] || pass=0; fi
    if [ "$eb" = 1 ]; then [ "$BASE_LOAD" -ge 1 ] || pass=0; else [ "$BASE_LOAD" -eq 0 ] || pass=0; fi
}

numval() { # <row>: numeric value of the last non-empty bench cell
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
mem_summary() {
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
    [ -f "$model" ] || { echo "h1456: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1456: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    if [ "$arm" = on ]; then kernel_load_pass on 1 1; else kernel_load_pass off 0 1; fi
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
    [ -f "$model" ] || { echo "h1456: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1456: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    if [ "$model" = "$MODEL_A" ]; then
        if [ "$arm" = on ]; then kernel_load_pass on 1 1; else kernel_load_pass off 0 1; fi
    else
        kernel_load_pass "$arm" 0 0
    fi
    print_verdict "$log" "$label" "$RUN_RC" "$pass" \
        "perf_line: ${perf_line:-(none)}" \
        "next_token_ids: n=$n_ids sha=$ids_sha ids=$ids" \
        "stdout_response: bytes=$resp_bytes sha=$resp_sha" \
        "stdout_text: bytes=$text_bytes sha=$text_sha file=$stdoutf" \
        ${memline:+"$memline"}
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

compare_text() { # <log_on> <log_off>; on vs off ids and stdout response sha
    local lon=$1 loff=$2
    local ion ioff sha_ion sha_ioff ron roff bon_sha boff_sha verdict=MISMATCH
    ion=$(grep -a 'next_token_ids:' "$lon" 2>/dev/null | tail -1)
    ioff=$(grep -a 'next_token_ids:' "$loff" 2>/dev/null | tail -1)
    sha_ion=$(printf '%s\n' "$ion" | sed -nE 's/.*sha=([^ ]+).*/\1/p')
    sha_ioff=$(printf '%s\n' "$ioff" | sed -nE 's/.*sha=([^ ]+).*/\1/p')
    ron=$(grep -a 'stdout_response:' "$lon" 2>/dev/null | tail -1)
    roff=$(grep -a 'stdout_response:' "$loff" 2>/dev/null | tail -1)
    bon_sha=$(printf '%s\n' "$ron" | sed -nE 's/.*sha=([^ ]+).*/\1/p')
    boff_sha=$(printf '%s\n' "$roff" | sed -nE 's/.*sha=([^ ]+).*/\1/p')
    if [ -n "$sha_ion" ] && [ "$sha_ion" = "$sha_ioff" ] && [ -n "$bon_sha" ] && [ "$bon_sha" != "-" ] && [ "$bon_sha" = "$boff_sha" ]; then
        verdict=MATCH
    fi
    echo "  text_cmp: ids_sha on=$sha_ion off=$sha_ioff | resp_sha on=$bon_sha off=$boff_sha verdict=$verdict"
    echo "  text_cmp_ids: on=[$ion] off=[$ioff]"
    [ "$verdict" = MATCH ]
}

# ---------------------------------------------------------------- scheduler dump
run_sd() { # <arm> <logpath> [ntok: 4|12]
    local arm=$1 log=$2 ntok="${3:-4}" model="$MODEL_A" lm=mmap
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"} "GGML_SCHED_DEBUG=2")
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1456: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n $ntok -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2, arm=$arm)"
    write_header "$log" "sd_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n "$ntok" -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local sd blocks splits cpu gaudi seqsha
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
    print('blocks=0 splits=0 cpu=0 gaudi=0 sha=-')
else:
    last = graphs[-1]; c = collections.Counter(b for b, _ in last)
    seq = ';'.join(f'{b}:{n}' for b, n in last)
    sha = hashlib.sha256(seq.encode()).hexdigest()[:16]
    print(f'blocks={len(graphs)} splits={len(last)} cpu={c.get("CPU",0)} gaudi={c.get("GAUDI",0)} sha={sha}')
PY
)
    blocks=$(printf '%s\n' "$sd" | sed -nE 's/.*blocks=([0-9]+).*/\1/p')
    splits=$(printf '%s\n' "$sd" | sed -nE 's/.*splits=([0-9]+).*/\1/p')
    cpu=$(printf '%s\n' "$sd" | sed -nE 's/.*cpu=([0-9]+).*/\1/p')
    gaudi=$(printf '%s\n' "$sd" | sed -nE 's/.*gaudi=([0-9]+).*/\1/p')
    seqsha=$(printf '%s\n' "$sd" | sed -nE 's/.*sha=([^ ]+).*/\1/p')
    [ -n "$blocks" ] || blocks=0; [ -n "$splits" ] || splits=0; [ -n "$cpu" ] || cpu=0; [ -n "$gaudi" ] || gaudi=0
    [ -n "$seqsha" ] || seqsha=-
    local pmatch=MISS
    if [ "$blocks" -gt 0 ] && [ "$splits" = 974 ] && [ "$cpu" = 487 ] && [ "$gaudi" = 487 ]; then pmatch=MATCH; fi
    local flush flush_ok=MISS
    flush=$(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')
    if [ "$ntok" = 4 ] && [ "$flush" != "NA" ]; then
        # 5-token warm-up average: 591.00 (the h1452 record's 591.0); the
        # steady-state 579 is derived from the n=12 minus n=4 flush difference.
        flush_ok=$(awk -v f="$flush" 'BEGIN{print (f>=590.5 && f<=591.5)?"MATCH":"MISS"}')
    else
        flush_ok=NA
    fi
    common_pass "$arm"
    if [ "$arm" = on ]; then kernel_load_pass on 1 1; else kernel_load_pass off 0 1; fi
    [ "$pmatch" = MATCH ] || pass=0
    if [ "$ntok" = 4 ]; then [ "$flush_ok" = MATCH ] || pass=0; fi
    print_verdict "$log" "sd_${arm}" "$RUN_RC" "$pass" \
        "sched_debug: blocks=$blocks last_splits=$splits cpu=$cpu gaudi=$gaudi seq_sha=$seqsha prediction 974=487/487: $pmatch" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
        "per_token_flush_sd: $flush (ntok=$ntok, 5-token warm-up average prediction 591 for n=4: $flush_ok)"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- launch trace
run_trace() { # <arm> <logpath> [full: 0|1]
    local arm=$1 log=$2 full="${3:-0}" model="$MODEL_A" lm=mmap
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"} "GGML_GAUDI_Q8_TRACE=1")
    if [ "$full" = 1 ]; then
        GENV+=("GGML_GAUDI_PASS_CACHE=0")
    fi
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1456: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_GAUDI_Q8_TRACE=1 full=$full, arm=$arm)"
    write_header "$log" "tr_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local wide_n base_n tok per_tok base_per_tok
    wide_n=$(grep -ac 'launch trace: ggml_moe_f8_slot_gemv_kc_wide entry' "$log" 2>/dev/null || true); wide_n=${wide_n:-0}
    base_n=$(grep -ac 'launch trace: ggml_moe_f8_slot_gemv_kc entry' "$log" 2>/dev/null || true); base_n=${base_n:-0}
    tok=${C_EVAL:-0}
    per_tok=$(awk -v n="$wide_n" -v t="$tok" 'BEGIN{if(t>0)printf "%.1f", n/t; else print "NA"}')
    base_per_tok=$(awk -v n="$base_n" -v t="$tok" 'BEGIN{if(t>0)printf "%.1f", n/t; else print "NA"}')
    if [ "$full" = 1 ]; then
        # diagnostic full-graph launch census (pass cache off): the cache-off
        # arm is not a timing arm, so only the device/fault/knob checks apply.
        pass=1
        [ "$RUN_RC" = 0 ] || pass=0
        [ "$ATT" -gt 0 ] || pass=0
        [ "$FAULT" -eq 0 ] || pass=0
        [ "$ERRH" -eq 0 ] || pass=0
        if [ "$arm" = on ]; then [ "$K_WIDE" = "1" ] || pass=0; [ "$WIDE_LOAD" -ge 1 ] || pass=0; else knob_off_or_unset "$K_WIDE" || pass=0; [ "$WIDE_LOAD" -eq 0 ] || pass=0; fi
    else
        common_pass "$arm"
        if [ "$arm" = on ]; then kernel_load_pass on 1 1; else kernel_load_pass off 0 1; fi
    fi
    if [ "$arm" = off ]; then [ "$wide_n" -eq 0 ] || pass=0; else [ "$wide_n" -gt 0 ] || pass=0; fi
    print_verdict "$log" "tr_${arm}" "$RUN_RC" "$pass" \
        "trace: full=$full wide_entries=$wide_n base_entries=$base_n eval_runs=$tok wide_per_token=$per_tok base_per_token=$base_per_tok" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- attest
run_attest() {
    local log="$OUT/h1456_attest.${REV}.log"
    [ ! -e "$log" ] || log="$OUT/h1456_attest.${REV}.$(date +%s).log"
    local out rc ok=0
    out=$(timeout 600 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ./gaudi-bringup smoke </dev/null 2>&1); rc=$?
    [ "$rc" = 0 ] || ok=1
    printf '%s\n' "$out" | grep -aq 'gaudi-bringup: smoke OK' || ok=1
    printf '%s\n' "$out" | grep -aq '\[RUNG 1 PASS\]' || ok=1
    {
        echo "=== h1456 MOE_SLOT_WIDE attest @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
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
    [ -f "$model" ] || { echo "h1456: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1456: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    kernel_load_pass "$arm" 0 0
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
    [ -f "$model" ] || { echo "h1456: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1456: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    kernel_load_pass "$arm" 0 0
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
        L="$OUT/h1456_smoke_${ARG2}.${REV}.log"
        [ ! -e "$L" ] || { echo "h1456: log exists, refusing to overwrite: $L" >&2; exit 1; }
        write_header "$L" "smoke_${ARG2}" "$MODEL_A" "./llama-bench -m $MODEL_A -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v" "${aenv[@]}"
        run_to_log "$L" "$TMO" ./llama-bench -m "$MODEL_A" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm mmap -v
        collect "$L"
        common_pass "$ARG2"
        print_verdict "$L" "smoke_${ARG2}" "$RUN_RC" "$pass" \
            "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL"
        [ "$pass" = 1 ] || exit 1
        echo "smoke $ARG2: PASS"
        ;;
    preflight)
        PFAIL=0
        run_attest || { echo "preflight: ATTEST FAIL -- stopping"; exit 1; }
        for A in off on; do
            L="$OUT/h1456_sd_${A}.${REV}.log"
            rm -f "$L"
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L" 4; then echo "preflight sd $A FAIL"; PFAIL=1; fi
        done
        for A in off on; do
            L="$OUT/h1456_tr_${A}.${REV}.log"
            rm -f "$L"
            echo "--- trace arm $A $(date -u +%FT%TZ) ---"
            if ! run_trace "$A" "$L" 0; then echo "preflight trace $A FAIL"; PFAIL=1; fi
        done
        if [ "$PFAIL" = 0 ]; then echo "preflight: PASS"; else echo "preflight: FAIL"; exit 1; fi
        ;;
    f8)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2|3|4|5|6|7|8) ;; *) echo "usage: $0 f8 <on|off> <1..8>" >&2; exit 2 ;; esac
        run_f8 "$ARG2" "$ARG3" "$OUT/h1456_f8_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "f8 $ARG2 r$ARG3: PASS"
        ;;
    f8all)
        F8FAIL=0
        for R in 1 2 3 4 5 6 7 8; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== f8 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1456_f8_${A}r${R}.${REV}.log"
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
        run_cli_arm "$ARG2" "$OUT/h1456_text_${ARG2}.${REV}.log" 64 "text_${ARG2}" "$MODEL_A" mmap || exit 1
        echo "text $ARG2: PASS"
        ;;
    textboth)
        TFAIL=0
        for A in on off; do
            L="$OUT/h1456_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            echo "--- text arm $A $(date -u +%FT%TZ) ---"
            if ! run_cli_arm "$A" "$L" 64 "text_${A}" "$MODEL_A" mmap; then echo "text $A FAIL"; TFAIL=1; fi
        done
        if [ "$TFAIL" = 0 ]; then
            cmpout=$(compare_text "$OUT/h1456_text_on.${REV}.log" "$OUT/h1456_text_off.${REV}.log"); cmprc=$?
            printf '%s\n' "$cmpout" | tee -a "$OUT/h1456_textboth.${REV}.console.txt"
            [ "$cmprc" = 0 ] || TFAIL=1
        fi
        [ "$TFAIL" = 0 ] && echo "textboth: PASS" || { echo "textboth: FAIL"; exit 1; }
        ;;
    det)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        DFAIL=0
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1456_det_${ARG2}r${r}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP det $ARG2 r$r (already PASS)"; continue; fi
            echo "--- det $ARG2 r$r $(date -u +%FT%TZ) ---"
            if ! run_cli_arm "$ARG2" "$L" 16 "det_${ARG2}r${r}" "$MODEL_A" mmap; then echo "det $ARG2 r$r FAIL"; DFAIL=1; break; fi
        done
        [ "$DFAIL" = 0 ] || { echo "det $ARG2: FAIL"; exit 1; }
        ids_s=""; resp_s=""
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1456_det_${ARG2}r${r}.${REV}.log"
            ids_s="$ids_s $(grep -a 'next_token_ids:' "$L" | tail -1 | sed -nE 's/.*sha=([^ ]+).*/\1/p')"
            resp_s="$resp_s $(grep -a 'stdout_response:' "$L" | tail -1 | sed -nE 's/.*sha=([^ ]+).*/\1/p')"
        done
        ids_u=$(printf '%s\n' $ids_s | sort -u | wc -l | tr -d ' ')
        resp_u=$(printf '%s\n' $resp_s | sort -u | wc -l | tr -d ' ')
        echo "det $ARG2: ids_shas=[$ids_s ] unique=$ids_u resp_shas=[$resp_s ] unique=$resp_u"
        if [ "$ids_u" = 1 ] && [ "$resp_u" = 1 ]; then echo "det $ARG2: PASS"; else echo "det $ARG2: FAIL"; exit 1; fi
        ;;
    sd)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_sd "$ARG2" "$OUT/h1456_sd_${ARG2}.${REV}.log" 4 || exit 1
        echo "sd $ARG2: PASS"
        ;;
    sd12)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_sd "$ARG2" "$OUT/h1456_sd12_${ARG2}.${REV}.log" 12 || exit 1
        echo "sd12 $ARG2: PASS"
        ;;
    sdboth)
        SFAIL=0
        for A in off on; do
            for ntok in 4 12; do
                if [ "$ntok" = 4 ]; then L="$OUT/h1456_sd_${A}.${REV}.log"; else L="$OUT/h1456_sd12_${A}.${REV}.log"; fi
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd$ntok $A (already PASS)"; continue; fi
                echo "--- sd$ntok arm $A $(date -u +%FT%TZ) ---"
                if ! run_sd "$A" "$L" "$ntok"; then echo "sd$ntok $A FAIL"; SFAIL=1; fi
            done
        done
        if [ "$SFAIL" = 0 ]; then
            stats() { # <arm>: prints seq_sha warm_avg steady
                local a=$1 l4="$OUT/h1456_sd_${1}.${REV}.log" l12="$OUT/h1456_sd12_${1}.${REV}.log"
                local sh f4 e4 f12 e12
                sh=$(grep -a 'sched_debug:' "$l4" | tail -1 | sed -nE 's/.*seq_sha=([^ ]+).*/\1/p')
                f4=$(grep -a 'L10 census:' "$l4" | tail -1 | sed -nE 's/.*ops over ([0-9]+) flushes.*/\1/p')
                e4=$(grep -a 'eval time =' "$l4" | tail -1 | sed -nE 's/.*\/ *([0-9]+) runs.*/\1/p')
                f12=$(grep -a 'L10 census:' "$l12" | tail -1 | sed -nE 's/.*ops over ([0-9]+) flushes.*/\1/p')
                e12=$(grep -a 'eval time =' "$l12" | tail -1 | sed -nE 's/.*\/ *([0-9]+) runs.*/\1/p')
                local warm steady
                warm=$(awk -v f="$f4" -v e="$e4" 'BEGIN{if(e>0)printf "%.2f", f/e; else print "NA"}')
                steady=$(awk -v a="$f12" -v b="$f4" -v c="$e12" -v d="$e4" 'BEGIN{if(c>d)printf "%.2f", (a-b)/(c-d); else print "NA"}')
                echo "$sh $warm $steady"
            }
            s_off=$(stats off); s_on=$(stats on)
            echo "sdboth: off[seq_sha warm_avg steady]=[$s_off] on=[$s_on]" | tee -a "$OUT/h1456_sdboth.${REV}.console.txt"
            ok=MATCH
            set -- $s_off; sh_off=$1; warm_off=$2; steady_off=$3
            set -- $s_on;  sh_on=$1;  warm_on=$2;  steady_on=$3
            [ -n "$sh_off" ] && [ "$sh_off" = "$sh_on" ] || ok=MISMATCH
            [ "$warm_off" = "$warm_on" ] || ok=MISMATCH
            [ "$steady_off" = "$steady_on" ] || ok=MISMATCH
            steady_ok=$(awk -v a="$steady_off" -v b="$steady_on" 'BEGIN{print (a>=578.5 && a<=579.5 && b>=578.5 && b<=579.5)?"MATCH":"MISS"}')
            echo "sdboth: seq_sha $([ "$sh_off" = "$sh_on" ] && echo MATCH || echo MISMATCH), warm_avg off=$warm_off on=$warm_on, steady off=$steady_off on=$steady_on prediction 579: $steady_ok verdict=$ok" | tee -a "$OUT/h1456_sdboth.${REV}.console.txt"
            [ "$ok" = MATCH ] && [ "$steady_ok" = MATCH ] || SFAIL=1
        fi
        [ "$SFAIL" = 0 ] && echo "sdboth: PASS" || { echo "sdboth: FAIL"; exit 1; }
        ;;
    trace)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_trace "$ARG2" "$OUT/h1456_tr_${ARG2}.${REV}.log" 0 || exit 1
        echo "trace $ARG2: PASS"
        ;;
    tracefull)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_trace "$ARG2" "$OUT/h1456_trfull_${ARG2}.${REV}.log" 1 || exit 1
        echo "tracefull $ARG2: PASS"
        ;;
    traceboth)
        TFAIL=0
        for A in off on; do
            L="$OUT/h1456_tr_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP trace $A (already PASS)"; continue; fi
            echo "--- trace arm $A $(date -u +%FT%TZ) ---"
            if ! run_trace "$A" "$L"; then echo "trace $A FAIL"; TFAIL=1; fi
        done
        [ "$TFAIL" = 0 ] && echo "traceboth: PASS" || { echo "traceboth: FAIL"; exit 1; }
        ;;
    det_on_note)
        exit 0
        ;;
    q4)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 q4 <on|off> <1|2>" >&2; exit 2 ;; esac
        run_guard_bench q4 "$ARG2" "$ARG3" "$OUT/h1456_q4_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "q4 $ARG2 r$ARG3: PASS"
        ;;
    q4both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== q4 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1456_q4_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP q4 $A r$R (already PASS)"; continue; fi
                echo "--- q4 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_guard_bench q4 "$A" "$R" "$L"; then echo "q4 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "q4both: PASS" || { echo "q4both: FAIL"; exit 1; }
        ;;
    b1)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 b1 <on|off> <1|2>" >&2; exit 2 ;; esac
        run_guard_bench b1 "$ARG2" "$ARG3" "$OUT/h1456_b1_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b1 $ARG2 r$ARG3: PASS"
        ;;
    b1both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== b1 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1456_b1_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b1 $A r$R (already PASS)"; continue; fi
                echo "--- b1 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_guard_bench b1 "$A" "$R" "$L"; then echo "b1 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "b1both: PASS" || { echo "b1both: FAIL"; exit 1; }
        ;;
    b27)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 b27 <on|off> <1|2>" >&2; exit 2 ;; esac
        run_b27 "$ARG2" "$ARG3" "$OUT/h1456_b27_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b27 $ARG2 r$ARG3: PASS"
        ;;
    b27both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== b27 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1456_b27_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b27 $A r$R (already PASS)"; continue; fi
                echo "--- b27 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_b27 "$A" "$R" "$L"; then echo "b27 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "b27both: PASS" || { echo "b27both: FAIL"; exit 1; }
        ;;
esac
