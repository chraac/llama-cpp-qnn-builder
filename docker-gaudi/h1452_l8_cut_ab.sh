#!/bin/bash
# h1452 L8 cut A/B card driver -- combines GGML_GAUDI_MOE_SLOT_MERGE with
# higher GGML_GAUDI_BATCH_CUT_OPS values on the aligned full-F8 fixture.
# One arm per invocation, one process at a time.
#
# ARMS (MOE_SLOT_MERGE, BATCH_CUT_OPS):
#   off   unset, unset   -> flagless baseline (cut default 7, merge off)
#   on14  =1,    14      -> merge on, cut 14
#   on10  =1,    10      -> merge on, cut 10
#   on0   =1,    0       -> merge on, cutless
#
# MODES:
#   attest               gaudi-bringup smoke (preflight attestation)
#   f8 <arm> <round>     F8 bench: -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm mmap -v
#   f8all                8 interleaved rounds; odd: off on14 on10 on0
#                                                even: on0 on10 on14 off
#   sd <arm>             F8 scheduler dump + census: -p 0 -n 4 -r 1, GGML_SCHED_DEBUG=2
#   sdall                sd for all four arms (off on14 on10 on0)
#   text <arm>           F8 greedy 64-token llama-cli text (stdout captured)
#   textall              text for all four arms; compare stdout response vs off
#
# Timing arms never set CLAIM_TRACE, OP_TRACE, BATCH_TRACE or SCAL_PASS_TRACE;
# inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG are unset first.
# Regime: hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1,
# PASS_CACHE=1, SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1452/ (h1452_l8cut_* prefix).
set -u

MODE="${1:-}"
ARG2="${2:-}"
ARG3="${3:-}"
case "$MODE" in
    attest|f8|f8all|sd|sdall|text|textall) ;;
    *) echo "usage: $0 attest | f8 <off|on14|on10|on0> <1..8> | f8all | sd <arm> | sdall | text <arm> | textall" >&2; exit 2 ;;
esac

TREE="${H1452_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1452_l8cut: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="3f306716a9_l8"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1452"
mkdir -p "$OUT" || exit 1

MODEL_A="${H1452_F8_MODEL:-/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf}"
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"
ALL_ARMS=(off on14 on10 on0)

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1452_TIMEOUT:-5400}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so build_rev.txt; do
    [ -f "$f" ] || { echo "h1452_l8cut: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done
[ -x ./llama-bench ] || { echo "h1452_l8cut: missing ./llama-bench in $TREE" >&2; exit 1; }
[ -x ./llama-cli ] || { echo "h1452_l8cut: missing ./llama-cli in $TREE" >&2; exit 1; }
perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
perf_n="${perf_n:-0}"
if [ "$perf_n" -ne 0 ]; then
    echo "h1452_l8cut: $TREE is a profiling tree (libggml-gaudi.so has PERF_LOGGER); this campaign needs the release tree" >&2
    exit 1
fi
knob_n=$(grep -ao 'GGML_GAUDI_MOE_SLOT_MERGE' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
knob_n="${knob_n:-0}"
if [ "$knob_n" -le 0 ]; then
    echo "h1452_l8cut: $TREE libggml-gaudi.so lacks the GGML_GAUDI_MOE_SLOT_MERGE knob -- wrong binary" >&2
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

arm_ok() { case "$1" in off|on14|on10|on0) return 0 ;; *) return 1 ;; esac; }
arm_knob_env() { # fills KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        off)  ;;
        on14) KNOB_ENV+=("GGML_GAUDI_MOE_SLOT_MERGE=1" "GGML_GAUDI_BATCH_CUT_OPS=14") ;;
        on10) KNOB_ENV+=("GGML_GAUDI_MOE_SLOT_MERGE=1" "GGML_GAUDI_BATCH_CUT_OPS=10") ;;
        on0)  KNOB_ENV+=("GGML_GAUDI_MOE_SLOT_MERGE=1" "GGML_GAUDI_BATCH_CUT_OPS=0") ;;
        *) echo "h1452_l8cut: bad arm '$1'" >&2; exit 2 ;;
    esac
}
expect_merge() { # <arm>: expected value of GGML_GAUDI_MOE_SLOT_MERGE in [gaudi-knobs]
    case "$1" in
        off) echo "(unset)" ;;
        *)   echo "1" ;;
    esac
}
expect_cut() { # <arm>: expected value of GGML_GAUDI_BATCH_CUT_OPS in [gaudi-knobs]
    case "$1" in
        off)  echo "(unset)" ;;
        on14) echo "14" ;;
        on10) echo "10" ;;
        on0)  echo "0" ;;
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
            # interleave after the value inside the [gaudi-knobs] line.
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
    echo "knobs: MOE_SLOT_MERGE=$K_MSM MOE_SLOT_TPC=$K_TPC BATCH_CUT_OPS=$K_CUT ROUTER_NORM_EXACT=$K_RN PASS_CACHE=$K_PC CLAIM_TRACE=$K_CT OP_TRACE=$K_OT BATCH_TRACE=$K_BT SCAL_PASS_TRACE=$K_ST"
}
traces_off() {
    [ "$K_CT" = "(unset)" ] && [ "$K_OT" = "(unset)" ] && [ "$K_BT" = "(unset)" ] && [ "$K_ST" = "(unset)" ]
}

write_header() { # <log> <label> <model> <cmdstr> <aenv...>
    local log=$1 label=$2 model=$3 cmdstr=$4; shift 4
    {
        echo "=== h1452 L8cut $label @ rev=$REV lane=3f306716a9 $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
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
    [ "$K_MSM" = "$(expect_merge "$1")" ] || pass=0
    [ "$K_CUT" = "$(expect_cut "$1")" ] || pass=0
    [ "$K_TPC" = "(unset)" ] || pass=0
    [ "$K_PC" = "1" ] || pass=0
    traces_off || pass=0
}

record_summary() { # <line>
    printf '%s\n' "$1" >>"$OUT/h1452_l8cut_runs.${REV}.txt"
}

numval() { # <row>: numeric value of the last non-empty bench cell (t/s; handles the extra nkvo column)
    printf '%s\n' "$1" | awk -F'|' '{v=$(NF-1); gsub(/^[ \t]+/,"",v); if (match(v, /^[0-9.]+/)) print substr(v, RSTART, RLENGTH)}'
}
bench_row() { # <log> <test>
    sed -E 's/\x1b\[[0-9;]*m//g' "$1" 2>/dev/null | tr -d '\r' | grep -aE "^\|.*\| *$2 *\|" | tail -1 | cut -c1-200
}

# ---------------------------------------------------------------- F8 bench
run_f8() { # <arm> <round> <logpath>
    local arm=$1 rnd=$2 log=$3 model="$MODEL_A" lm=mmap
    [ -f "$model" ] || { echo "h1452_l8cut: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_l8cut: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    record_summary "F8 arm=$arm round=$rnd rc=$RUN_RC pass=$pass tg128=${tg:-(none)} pp512=${pp:-(none)} eval_runs=${C_EVAL} L10_hits=${HITS} flushes=${C_FLUSHES} MSM=$K_MSM CUT=$K_CUT TPC=$K_TPC PC=$K_PC CT=$K_CT OT=$K_OT BT=$K_BT ST=$K_ST faults=$FAULT"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- text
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
run_cli_arm() { # <arm> <logpath> <ntok> <label>
    local arm=$1 log=$2 ntok=$3 label=$4 model="$MODEL_A" lm=mmap
    [ -f "$model" ] || { echo "h1452_l8cut: model missing: $model" >&2; exit 1; }
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_l8cut: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local stdoutf="${log%.log}.stdout.txt" errf="${log%.log}.stderr.tmp"
    local cmdstr="./llama-cli -m $model -c 512 -p \"$PROMPT\" -n $ntok --temp 0 -ngl 99 -lm $lm -st -v  (arm=$arm)"
    write_header "$log" "$label" "$model" "$cmdstr" "${aenv[@]}"
    timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" ./llama-cli -m "$model" -c 512 -p "$PROMPT" -n "$ntok" --temp 0 -ngl 99 -lm "$lm" -st -v </dev/null >"$stdoutf" 2>"$errf"
    RUN_RC=$?
    cat "$errf" >>"$log" 2>/dev/null || true
    rm -f "$errf"
    collect "$log" "$stdoutf"
    local perf_line ids n_ids ids_sha text_bytes text_sha resp resp_bytes resp_sha
    perf_line=$(grep -aF "[ Prompt:" "$log" 2>/dev/null | tail -1 | cut -c1-160)
    [ -n "$perf_line" ] || perf_line=$(grep -aF "[ Prompt:" "$stdoutf" 2>/dev/null | tail -1 | cut -c1-160)
    [ -n "$perf_line" ] || perf_line=$(grep -a 'slot print_timing' "$log" 2>/dev/null | tail -1 | cut -c1-160)
    ids=$(ids_of "$log"); n_ids=$(printf '%s\n' "$ids" | wc -w | tr -d ' ')
    ids_sha=$(printf '%s\n' "$ids" | sha256sum | cut -c1-16)
    text_bytes=$(wc -c <"$stdoutf" 2>/dev/null | tr -d ' '); text_bytes=${text_bytes:-0}
    text_sha=$(sha256sum "$stdoutf" 2>/dev/null | cut -c1-16)
    resp=$(resp_of "$stdoutf"); resp_bytes=${resp%% *}; resp_sha=${resp##* }
    common_pass "$arm"
    [ -n "$perf_line" ] || pass=0
    [ "$n_ids" = "$ntok" ] || pass=0
    [ "$text_bytes" -gt 0 ] || pass=0
    [ "$resp_bytes" -gt 0 ] || pass=0
    print_verdict "$log" "$label" "$RUN_RC" "$pass" \
        "perf_line: ${perf_line:-(none)}" \
        "next_token_ids: n=$n_ids sha=$ids_sha ids=$ids" \
        "stdout_response: bytes=$resp_bytes sha=$resp_sha" \
        "stdout_text: bytes=$text_bytes sha=$text_sha file=$stdoutf"
    record_summary "TEXT arm=$arm rc=$RUN_RC pass=$pass n_ids=$n_ids ids_sha=$ids_sha stdout_bytes=$resp_bytes stdout_sha=$resp_sha file=$stdoutf MSM=$K_MSM CUT=$K_CUT"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

compare_text() { # <log_arm> <log_off>; compares stdout response only
    local la=$1 loff=$2
    local ra roff ba bsha boff bsha_off ia ioff
    ra=$(grep -a 'stdout_response:' "$la" 2>/dev/null | tail -1)
    roff=$(grep -a 'stdout_response:' "$loff" 2>/dev/null | tail -1)
    ba=$(printf '%s\n' "$ra" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\1/p')
    bsha=$(printf '%s\n' "$ra" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\2/p')
    boff=$(printf '%s\n' "$roff" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\1/p')
    bsha_off=$(printf '%s\n' "$roff" | sed -nE 's/.*bytes=([0-9]+) sha=([^ ]+).*/\2/p')
    ia=$(grep -a 'next_token_ids:' "$la" 2>/dev/null | tail -1 | cut -c1-120)
    ioff=$(grep -a 'next_token_ids:' "$loff" 2>/dev/null | tail -1 | cut -c1-120)
    local verdict=MISMATCH
    if [ -n "$ba" ] && [ -n "$boff" ] && [ "$ba" -gt 0 ] && [ "$boff" -gt 0 ] && [ "$bsha" = "$bsha_off" ]; then
        verdict=MATCH
    fi
    echo "  text_cmp: arm=$(basename "$la") bytes=$ba sha=$bsha | off bytes=$boff sha=$bsha_off | verdict=$verdict"
    echo "  text_cmp_ids: arm=[$ia] off=[$ioff]"
    [ "$verdict" = MATCH ]
}

# ---------------------------------------------------------------- scheduler dump
run_sd() { # <arm> <logpath>
    local arm=$1 log=$2 model="$MODEL_A" lm=mmap
    arm_knob_env "$arm"
    GENV=("${BASE_ENV[@]}" ${KNOB_ENV[@]+"${KNOB_ENV[@]}"} "GGML_SCHED_DEBUG=2")
    local -a aenv=("${GENV[@]}")
    [ ! -e "$log" ] || { echo "h1452_l8cut: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2, arm=$arm)"
    write_header "$log" "sd_${arm}" "$model" "$cmdstr" "${aenv[@]}"
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    collect "$log"
    local sd blocks splits cpu gaudi gsplit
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
    print('blocks=0 splits=0 cpu=0 gaudi=0 gsplit=')
else:
    last = graphs[-1]; c = collections.Counter(last)
    gs = ','.join(str(len(g)) for g in graphs)
    print(f'blocks={len(graphs)} splits={len(last)} cpu={c.get("CPU",0)} gaudi={c.get("GAUDI",0)} gsplit={gs}')
PY
)
    blocks=$(printf '%s\n' "$sd" | sed -nE 's/.*blocks=([0-9]+).*/\1/p')
    splits=$(printf '%s\n' "$sd" | sed -nE 's/.*splits=([0-9]+).*/\1/p')
    cpu=$(printf '%s\n' "$sd" | sed -nE 's/.*cpu=([0-9]+).*/\1/p')
    gaudi=$(printf '%s\n' "$sd" | sed -nE 's/.*gaudi=([0-9]+).*/\1/p')
    gsplit=$(printf '%s\n' "$sd" | sed -nE 's/.*gsplit=([0-9,]*).*/\1/p')
    [ -n "$blocks" ] || blocks=0; [ -n "$splits" ] || splits=0; [ -n "$cpu" ] || cpu=0; [ -n "$gaudi" ] || gaudi=0
    local pmatch=NA
    if [ "$blocks" -gt 0 ] && [ "$arm" = off ]; then
        if [ "$splits" = 1054 ] && [ "$cpu" = 527 ] && [ "$gaudi" = 527 ]; then pmatch=MATCH; else pmatch=MISS; fi
    elif [ "$blocks" -gt 0 ] && [ "$arm" = on10 ]; then
        if [ "$splits" = 1054 ] && [ "$cpu" = 527 ] && [ "$gaudi" = 527 ]; then pmatch=MATCH; else pmatch=MISS; fi
    fi
    local flush
    flush=$(awk -v f="$C_FLUSHES" -v n="$C_EVAL" 'BEGIN{if(n>0)printf "%.2f", f/n; else print "NA"}')
    local f850=NA
    if [ "$arm" = off ] && [ "$flush" != "NA" ]; then
        f850=$(awk -v f="$flush" 'BEGIN{print (f>=849.5 && f<=850.5)?"MATCH":"MISS"}')
    fi
    common_pass "$arm"
    if [ "$arm" = off ] && { [ "$flush" = "NA" ] || [ "$f850" != MATCH ]; }; then pass=0; fi
    print_verdict "$log" "sd_${arm}" "$RUN_RC" "$pass" \
        "sched_debug: blocks=$blocks last_splits=$splits cpu=$cpu gaudi=$gaudi graph_splits=$gsplit off_expected_1054=527/527: $pmatch" \
        "census: graphs=$C_GRAPHS chunks=$C_CHUNKS ops=$C_OPS flushes=$C_FLUSHES host_fills=$C_FILLS eval_runs=$C_EVAL" \
        "per_token_flush_sd: $flush off_expected_850: $f850"
    record_summary "SD arm=$arm rc=$RUN_RC pass=$pass blocks=$blocks splits=$splits cpu=$cpu gaudi=$gaudi graph_splits=$gsplit flushes=$C_FLUSHES eval_runs=$C_EVAL flushes_per_eval=$flush L10_hits=$HITS MSM=$K_MSM CUT=$K_CUT faults=$FAULT"
    return $([ "$pass" = 1 ] && echo 0 || echo 1)
}

# ---------------------------------------------------------------- attest
run_attest() {
    local log="$OUT/h1452_l8cut_attest.${REV}.log"
    [ ! -e "$log" ] || log="$OUT/h1452_l8cut_attest.${REV}.$(date +%s).log"
    local out rc ok=0
    out=$(timeout 600 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ./gaudi-bringup smoke </dev/null 2>&1); rc=$?
    [ "$rc" = 0 ] || ok=1
    printf '%s\n' "$out" | grep -aq 'gaudi-bringup: smoke OK' || ok=1
    printf '%s\n' "$out" | grep -aq '\[RUNG 1 PASS\]' || ok=1
    {
        echo "=== h1452 L8cut attest @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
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

# ---------------------------------------------------------------- dispatch
case "$MODE" in
    attest)
        run_attest || exit 1
        ;;
    f8)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        case "$ARG3" in 1|2|3|4|5|6|7|8) ;; *) echo "usage: $0 f8 <off|on14|on10|on0> <1..8>" >&2; exit 2 ;; esac
        run_f8 "$ARG2" "$ARG3" "$OUT/h1452_l8cut_f8_${ARG2}r${ARG3}.${REV}.log" || exit 1
        echo "f8 $ARG2 r$ARG3: PASS"
        ;;
    f8all)
        F8FAIL=0
        for R in 1 2 3 4 5 6 7 8; do
            if [ $((R % 2)) = 1 ]; then ARMS=(off on14 on10 on0); else ARMS=(on0 on10 on14 off); fi
            echo "=== f8cut round $R: ${ARMS[*]} $(date -u +%FT%TZ) ==="
            for A in "${ARMS[@]}"; do
                L="$OUT/h1452_l8cut_f8_${A}r${R}.${REV}.log"
                if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP f8 $A r$R (already PASS)"; continue; fi
                echo "--- f8cut arm $A round $R $(date -u +%FT%TZ) ---"
                if ! run_f8 "$A" "$R" "$L"; then echo "F8 round $R arm $A FAIL"; F8FAIL=1; break; fi
            done
            [ "$F8FAIL" = 0 ] || break
        done
        [ "$F8FAIL" = 0 ] && echo "f8all: PASS" || { echo "f8all: FAIL"; exit 1; }
        ;;
    sd)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_sd "$ARG2" "$OUT/h1452_l8cut_sd_${ARG2}.${REV}.log" || exit 1
        echo "sd $ARG2: PASS"
        ;;
    sdall)
        SFAIL=0
        for A in "${ALL_ARMS[@]}"; do
            L="$OUT/h1452_l8cut_sd_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP sd $A (already PASS)"; continue; fi
            echo "--- sd arm $A $(date -u +%FT%TZ) ---"
            if ! run_sd "$A" "$L"; then echo "sd $A FAIL"; SFAIL=1; fi
        done
        [ "$SFAIL" = 0 ] && echo "sdall: PASS" || { echo "sdall: FAIL"; exit 1; }
        ;;
    text)
        arm_ok "$ARG2" || { echo "bad arm $ARG2" >&2; exit 2; }
        run_cli_arm "$ARG2" "$OUT/h1452_l8cut_text_${ARG2}.${REV}.log" 64 "text_${ARG2}" || exit 1
        echo "text $ARG2: PASS"
        ;;
    textall)
        TFAIL=0
        for A in "${ALL_ARMS[@]}"; do
            L="$OUT/h1452_l8cut_text_${A}.${REV}.log"
            if [ -f "$L" ] && grep -aq 'gate: PASS' "$L"; then echo "SKIP text $A (already PASS)"; continue; fi
            echo "--- text arm $A $(date -u +%FT%TZ) ---"
            if ! run_cli_arm "$A" "$L" 64 "text_${A}"; then echo "text $A FAIL"; TFAIL=1; fi
        done
        CMP="$OUT/h1452_l8cut_textcmp.${REV}.txt"
        : >"$CMP"
        LOFF="$OUT/h1452_l8cut_text_off.${REV}.log"
        for A in on14 on10 on0; do
            LA="$OUT/h1452_l8cut_text_${A}.${REV}.log"
            if [ -f "$LA" ] && [ -f "$LOFF" ]; then
                cmpout=$(compare_text "$LA" "$LOFF"); cmprc=$?
                printf '%s\n' "$cmpout" | tee -a "$CMP"
                [ "$cmprc" = 0 ] || TFAIL=1
            else
                echo "  text_cmp: arm=$A missing log" | tee -a "$CMP"
                TFAIL=1
            fi
        done
        echo "  text_cmp_ref: off=$(grep -a 'stdout_response:' "$LOFF" 2>/dev/null | tail -1 | sed 's/^ *//')" | tee -a "$CMP"
        [ "$TFAIL" = 0 ] && echo "textall: PASS" || { echo "textall: FAIL"; exit 1; }
        ;;
esac
