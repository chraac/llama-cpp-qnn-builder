#!/bin/bash
# h1453 L9 card driver -- strict-opt-in gate for GGML_GAUDI_MME_SEAM_MERGE
# (the >= 48 MiB dense-MAT seam claim joins the open pass instead of forcing a
# flush before/after; the builder splits an over-window K=1 MME pass into
# consecutive <=256-B programs). One arm per invocation, one process at a time.
#
# ARMS (GGML_GAUDI_MME_SEAM_MERGE, default OFF):
#   on    =1   -> skip the claim's two flush_pass() calls; K=1 MME split allowed
#   off   unset -> today's behaviour (pre/post flush + single-window refusal)
#
# MODES:
#   attest               gaudi-bringup smoke (preflight attestation)
#   preflight            attest, then sd on, then sd off
#   smoke <arm>          one short F8 bench (-p 0 -n 4 -r 1)
#   f8 <arm> <round>     F8 bench: -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
#   f8all                8 interleaved rounds, alternating (odd: on off; even: off on)
#   text <arm>           F8 greedy 64-token llama-cli text (stdout captured)
#   textboth             text on, text off, compare stdout response only
#   textdet              textboth, then det on (8 x 16-token determinism)
#   sd <arm>             F8 scheduler dump + census: -p 0 -n 4 -r 1, GGML_SCHED_DEBUG=2
#   sdboth               sd on, sd off
#   det <arm>            8 consecutive 16-token greedy llama-cli runs (r1..r8)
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
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1453/ (h1453_l9_* prefix).
set -u

MODE="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
case "$MODE" in
    attest|preflight|smoke|f8|f8all|text|textboth|textdet|sd|sdboth|det|q4|q4both|b27|b27both|b1|b1both) ;;
    *) echo "usage: $0 attest | preflight | smoke <arm> | f8 <arm> <1..8> | f8all | text <arm> | textboth | textdet | sd <arm> | sdboth | det <arm> | q4 <arm> <1|2> | q4both | b27 <arm> <1|2> | b27both | b1 <arm> <1|2> | b1both" >&2; exit 2 ;;
esac

TREE="${H1453_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1453_l9: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="3a1746125c_l9"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1453"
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
TMO="${H1453_TIMEOUT:-5400}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so build_rev.txt; do
    [ -f "$f" ] || { echo "h1453_l9: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done
[ -x ./llama-bench ] || { echo "h1453_l9: missing ./llama-bench in $TREE" >&2; exit 1; }
[ -x ./llama-cli ] || { echo "h1453_l9: missing ./llama-cli in $TREE" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
perf_n="${perf_n:-0}"
if [ "$perf_n" -ne 0 ]; then
    echo "h1453_l9: $TREE is a profiling tree (libggml-gaudi.so has PERF_LOGGER); gate needs the release tree" >&2
    exit 1
fi
knob_n=$(grep -ao 'GGML_GAUDI_MME_SEAM_MERGE' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
knob_n="${knob_n:-0}"
if [ "$knob_n" -le 0 ]; then
    echo "h1453_l9: $TREE libggml-gaudi.so lacks the GGML_GAUDI_MME_SEAM_MERGE knob -- wrong binary" >&2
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

arm_ok() { case "$1" in on|off) return 0 ;; *) return 1 ;; esac; }
arm_knob_env() { # fills KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        on)  KNOB_ENV+=("GGML_GAUDI_MME_SEAM_MERGE=1") ;;
        off) ;;
        *) echo "h1453_l9: bad arm '$1'" >&2; exit 2 ;;
    esac
}
expect_merge() { # <arm>: the expected value of GGML_GAUDI_MME_SEAM_MERGE in [gaudi-knobs]
    case "$1" in
        on)  echo "1" ;;
        off) echo "(unset)" ;;
    esac
}
knob_off_or_unset() { # true when the knob is OFF: unset or empty (compose ${VAR:-})
    case "$1" in "(unset)"|"(empty)"|"") return 0 ;; *) return 1 ;; esac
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
    K_MSM=$(val_or_unset GGML_GAUDI_MME_SEAM_MERGE)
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
    echo "knobs: MME_SEAM_MERGE=$K_MSM MOE_SLOT_TPC=$K_TPC BATCH_CUT_OPS=$K_CUT ROUTER_NORM_EXACT=$K_RN PASS_CACHE=$K_PC CLAIM_TRACE=$K_CT OP_TRACE=$K_OT BATCH_TRACE=$K_BT SCAL_PASS_TRACE=$K_ST"
}
traces_off() {
    [ "$K_CT" = "(unset)" ] && [ "$K_OT" = "(unset)" ] && [ "$K_BT" = "(unset)" ] && [ "$K_ST" = "(unset)" ]
}

write_header() { # <log> <label> <model> <cmdstr> <aenv...>
    local log=$1 label=$2 model=$3 cmdstr=$4; shift 4
    {
        echo "=== h1453 L9 $label @ rev=$REV lane=3a1746125c_l9 $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "lib_merge_knob_strings: $knob_n"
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
    case "$1" in
        on)  [ "$K_MSM" = "1" ] || pass=0 ;;
        off) knob_off_or_unset "$K_MSM" || pass=0 ;;
        *)   pass=0 ;;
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
    [ -f "$model" ] || { echo "h1453_l9: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_l9: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    [ -f "$model" ] || { echo "h1453_l9: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_l9: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    [ ! -e "$log" ] || { echo "h1453_l9: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2, arm=$arm)"
    write_header "$log" "sd_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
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
    if [ "$arm" = off ] && [ "$flush" != "NA" ]; then
        flush_ok=$(awk -v f="$flush" 'BEGIN{print (f>=590.5 && f<=591.5)?"MATCH":"MISS"}')
    elif [ "$arm" = on ] && [ "$flush" != "NA" ]; then
        flush_ok=$(awk -v f="$flush" 'BEGIN{print (f>=559.5 && f<=560.5)?"MATCH":"MISS"}')
    fi
    local other other_log diff line
    if [ "$arm" = off ]; then other=on; else other=off; fi
    other_log="$OUT/h1453_l9_sd_${other}.${REV}.log"
    diff=NA
    if [ -f "$other_log" ]; then
        other=$(grep -a 'per_token_flush_sd:' "$other_log" 2>/dev/null | tail -1 | sed -nE 's/.*sd: ([0-9.]+) .*/\1/p')
        if [ -n "$other" ] && [ "$flush" != "NA" ]; then
            diff=$(awk -v a="$flush" -v b="$other" 'BEGIN{d=a-b; printf "%+.2f", d}')
        fi
    fi
    common_pass "$arm"
    [ "$pmatch" = MATCH ] || pass=0
    [ "$flush_ok" = MATCH ] || pass=0
    line="per_token_flush_sd: $flush (prediction $([ "$arm" = off ] && echo 591 || echo 560): $flush_ok)"
    [ "$diff" != "NA" ] && line="$line on_minus_off=$diff (prediction -31)"
    print_verdict "$log" "sd_${arm}" "$RUN_RC" "$pass" \
        "sched_debug: blocks=$blocks last_splits=$splits cpu=$cpu gaudi=$gaudi seq_sha=$seqsha prediction 974=487/487: $pmatch" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
        "$line"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- attest
run_attest() {
    local log="$OUT/h1453_l9_attest.${REV}.log"
    [ ! -e "$log" ] || log="$OUT/h1453_l9_attest.${REV}.$(date +%s).log"
    local out rc ok=0
    out=$(timeout 600 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ./gaudi-bringup smoke </dev/null 2>&1); rc=$?
    [ "$rc" = 0 ] || ok=1
    printf '%s\n' "$out" | grep -aq 'gaudi-bringup: smoke OK' || ok=1
    printf '%s\n' "$out" | grep -aq '\[RUNG 1 PASS\]' || ok=1
    {
        echo "=== h1453 L9 attest @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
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
    [ -f "$model" ] || { echo "h1453_l9: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_l9: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    [ -f "$model" ] || { echo "h1453_l9: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1453_l9: log exists, refusing to overwrite: $log" >&2; exit 1; }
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

compare_text() { # <log_on> <log_off>; compares stdout response only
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
    echo "  text_cmp: on(bytes=$bon sha=$bon_sha) off(bytes=$boff sha=$boff_sha) verdict=$verdict"
    echo "  text_cmp_ids: on=[$ion] off=[$ioff]"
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
        L="$OUT/h1453_l9_smoke_${ARG2}.${REV}.log"
        [ ! -e "$L" ] || { echo "h1453_l9: log exists, refusing to overwrite: $L" >&2; exit 1; }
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
        for A in on off; do
            L="$OUT/h1453_l9_sd_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd $A (already PASS)"; continue; fi
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L"; then echo "preflight sd $A FAIL"; PFAIL=1; fi
        done
        if [ "$PFAIL" = 0 ]; then echo "preflight: PASS"; else echo "preflight: FAIL"; exit 1; fi
        ;;
    f8)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2|3|4|5|6|7|8) ;; *) echo "usage: $0 f8 <on|off> <1..8>" >&2; exit 2 ;; esac
        run_f8 "$ARG2" "$ARG3" "$OUT/h1453_l9_f8_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "f8 $ARG2 r$ARG3: PASS"
        ;;
    f8all)
        F8FAIL=0
        for R in 1 2 3 4 5 6 7 8; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== f8 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1453_l9_f8_${A}r${R}.${REV}.log"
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
        run_cli_arm "$ARG2" "$OUT/h1453_l9_text_${ARG2}.${REV}.log" 64 "text_${ARG2}" "$MODEL_A" mmap || exit 1
        echo "text $ARG2: PASS"
        ;;
    textboth)
        TFAIL=0
        for A in on off; do
            L="$OUT/h1453_l9_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            echo "--- text arm $A $(date -u +%FT%TZ) ---"
            if ! run_cli_arm "$A" "$L" 64 "text_${A}" "$MODEL_A" mmap; then echo "text $A FAIL"; TFAIL=1; fi
        done
        if [ "$TFAIL" = 0 ]; then
            cmpout=$(compare_text "$OUT/h1453_l9_text_on.${REV}.log" "$OUT/h1453_l9_text_off.${REV}.log"); cmprc=$?
            printf '%s\n' "$cmpout" | tee -a "$OUT/h1453_l9_textboth.${REV}.console.txt"
            [ "$cmprc" = 0 ] || TFAIL=1
        fi
        [ "$TFAIL" = 0 ] && echo "textboth: PASS" || { echo "textboth: FAIL"; exit 1; }
        ;;
    textdet)
        TFAIL=0
        for A in on off; do
            L="$OUT/h1453_l9_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            if ! run_cli_arm "$A" "$L" 64 "text_${A}" "$MODEL_A" mmap; then echo "text $A FAIL"; TFAIL=1; fi
        done
        if [ "$TFAIL" = 0 ]; then
            cmpout=$(compare_text "$OUT/h1453_l9_text_on.${REV}.log" "$OUT/h1453_l9_text_off.${REV}.log"); cmprc=$?
            printf '%s\n' "$cmpout" | tee -a "$OUT/h1453_l9_textboth.${REV}.console.txt"
            [ "$cmprc" = 0 ] || TFAIL=1
        fi
        [ "$TFAIL" = 0 ] || { echo "textdet: text FAIL"; exit 1; }
        DFAIL=0
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1453_l9_det_onr${r}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP det on r$r (already PASS)"; continue; fi
            echo "--- det on r$r $(date -u +%FT%TZ) ---"
            if ! run_cli_arm on "$L" 16 "det_onr${r}" "$MODEL_A" mmap; then echo "det r$r FAIL"; DFAIL=1; break; fi
        done
        if [ "$DFAIL" = 0 ]; then
            ids_s=""; resp_s=""
            for r in 1 2 3 4 5 6 7 8; do
                L="$OUT/h1453_l9_det_onr${r}.${REV}.log"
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
        run_sd "$ARG2" "$OUT/h1453_l9_sd_${ARG2}.${REV}.log" || exit 1
        echo "sd $ARG2: PASS"
        ;;
    sdboth)
        SFAIL=0
        for A in on off; do
            L="$OUT/h1453_l9_sd_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd $A (already PASS)"; continue; fi
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L"; then echo "sd $A FAIL"; SFAIL=1; fi
        done
        [ "$SFAIL" = 0 ] && echo "sdboth: PASS" || { echo "sdboth: FAIL"; exit 1; }
        ;;
    det)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        for r in 1 2 3 4 5 6 7 8; do
            L="$OUT/h1453_l9_det_${ARG2}r${r}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP det $ARG2 r$r"; continue; fi
            run_cli_arm "$ARG2" "$L" 16 "det_${ARG2}r${r}" "$MODEL_A" mmap || exit 1
        done
        echo "det $ARG2: PASS"
        ;;
    q4)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2) ;; *) echo "usage: $0 q4 <on|off> <1|2>" >&2; exit 2 ;; esac
        run_guard_bench q4 "$ARG2" "$ARG3" "$OUT/h1453_l9_q4_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "q4 $ARG2 r$ARG3: PASS"
        ;;
    q4both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== q4 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1453_l9_q4_${A}r${R}.${REV}.log"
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
        run_guard_bench b1 "$ARG2" "$ARG3" "$OUT/h1453_l9_b1_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b1 $ARG2 r$ARG3: PASS"
        ;;
    b1both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== b1 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1453_l9_b1_${A}r${R}.${REV}.log"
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
        run_b27 "$ARG2" "$ARG3" "$OUT/h1453_l9_b27_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "b27 $ARG2 r$ARG3: PASS"
        ;;
    b27both)
        QFAIL=0
        for R in 1 2; do
            if [ $((R % 2)) = 1 ]; then ARMS=(on off); else ARMS=(off on); fi
            echo "=== b27 round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1453_l9_b27_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP b27 $A r$R (already PASS)"; continue; fi
                echo "--- b27 arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_b27 "$A" "$R" "$L"; then echo "b27 round $R arm $A FAIL"; QFAIL=1; fi
            done
        done
        [ "$QFAIL" = 0 ] && echo "b27both: PASS" || { echo "b27both: FAIL"; exit 1; }
        ;;
esac
