#!/bin/bash
# h1428 card driver -- phase-5 item-2 MoE-hoist A/B on the RELEASE tree
# (dev a1a569470e). One arm per invocation, ONE process/arm, one model load.
#
# Runs INSIDE the device container, from /mnt/build_gaudi (the release tree
# synced with --build-dir ../build_gaudi):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- env H1428_R=1 ./h1428_hoist_ab.sh r_f8_off
# (copy this driver into the release build tree first: run_device.sh ships the
# build tree, not docker-gaudi/.) The driver refuses a profiling tree
# (libggml-gaudi.so must contain ZERO PERF_LOGGER strings).
#
# ARMS
#   r_f8_off  r_f8_on    full-F8 llama-bench -p 512 -n 128 -r 3, hoist UNSET / =1
#   r_q4_off  r_q4_on    Qwen4 Q4_0 llama-bench, hoist UNSET / =1 (guard)
#   text_f8_off text_f8_on  full-F8 greedy llama-cli, hoist UNSET / =1
# A repeat number from H1428_R=<n> (set via the container env, e.g.
# `env H1428_R=1 ./h1428_hoist_ab.sh r_f8_off`) names the log
# h1428_<arm>r<N>.<rev>.log so no run overwrites another; unset uses
# h1428_<arm>.<rev>.log.
#
# Regime: inherited GGML_GAUDI_* / GAUDI_* unset first; base env LAUNCH=hlthunk,
# KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1, PASS_CACHE=1,
# SET_ROWS_STRIDED=1. Full-F8: -lm mmap + WEIGHT_ON_DEVICE=1. Q4: -lm dio.
# GGML_GAUDI_CLAIM_TRACE is NEVER set; GGML_GAUDI_BATCH=0 is never set.
# llama-cli's -nkvo is a BOOLEAN flag in this tree (common/arg.cpp handler_bool,
# does not consume a value): the template's `-nkvo 0` would leave "0" as a
# positional arg and abort argument parsing, so device KV (llama-bench
# -nkvo 0) is expressed on llama-cli by OMITTING -nkvo (KV offload defaults ON);
# -c 512 bounds the context (the skill trap); -st runs one turn and exits.
set -u
TREE="${H1428_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1428: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1428"; mkdir -p "$OUT" || exit 1
R="${H1428_R:-}"

MODEL_F8=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_Q4=models/Qwen4-35B-A3B-q4.gguf
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1428_TIMEOUT:-5400}"

# Unset every inherited GGML_GAUDI_* / GAUDI_* first; each arm sets its own.
UNSET_ARGS=()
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
)

# tool exit code is the tool's own (out=$(cmd); rc=$? -- never a pipeline's)
RUN_RC=0
run_to_log() { # <log> <timeout> <cmd...>
    local log=$1 tmo=$2; shift 2
    local out rc
    out=$(timeout "$tmo" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "$@" </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    unset out
    RUN_RC=$rc
}

perf_logger_count() { # count the PERF_LOGGER string occurrences in the tree's lib
    grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n'
}

log_path() { # <arm>
    local arm=$1
    if [ -n "$R" ]; then
        echo "$OUT/h1428_${arm}r${R}.${REV}.log"
    else
        echo "$OUT/h1428_${arm}.${REV}.log"
    fi
}

collect_counts() { # <log>; sets ATT MOCK FAULT STOP ERRH L10_LINE HITS CENSUS_LINE
    local log=$1
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true)
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true)
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    HITS=$(printf '%s\n' "$L10_LINE" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p')
    [ -n "$HITS" ] || HITS=0
    CENSUS_LINE=$(grep -a 'L10 census:' "$log" 2>/dev/null | tail -1 | cut -c1-260)
}

common_gate() { # sets pass=0 on any common gate failure
    [ "$RUN_RC" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ -n "$L10_LINE" ] || pass=0
}

print_verdict() { # <arm> <log> <rc> <pass> [extra lines...]
    local arm=$1 log=$2 rc=$3 pass=$4; shift 4
    local at_ln fa_ln st_ln er_ln
    at_ln=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)
    fa_ln=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)
    st_ln=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)
    er_ln=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT"
        echo "  attest: count=$ATT first=${at_ln:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=${fa_ln:-(none)}"
        echo "  stop: count=$STOP first=${st_ln:-(none)}"
        echo "  errors: count=$ERRH first=${er_ln:-(none)}"
        local x
        for x in "$@"; do echo "  $x" | cut -c1-260; done
        echo "  L10: ${L10_LINE:-(missing)}"
        echo "  engagement: ${CENSUS_LINE:-(missing)}"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

write_header() { # <log> <arm> <model> <cmd-str> <aenv...>
    local log=$1 arm=$2 model=$3 cmdstr=$4; shift 4
    local perf_n drv_md5 bin_md5
    perf_n=$(perf_logger_count)
    drv_md5=$(md5sum "$0" 2>/dev/null | awk '{print $1}')
    bin_md5=$(md5sum ./llama-bench ./llama-cli ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')
    {
        echo "=== h1428 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE repext=${R:-(none)} ==="
        echo "driver: ${drv_md5:-(missing)}  $0"
        echo "binary: $bin_md5"
        echo "lib_perf_logger_strings: $perf_n"
        echo "model: $model"
        echo "cmd: $cmdstr"
        local f
        for f in "$@"; do echo "  env $f"; done
        echo "--- BEGIN $arm ---"
    } >"$log" 2>&1
}

# ---------------------------------------------------------------- bench arms
run_bench() { # <arm> <f8|q4> <off|on>
    local arm=$1 kind=$2 hoist=$3
    local model lm pass=1
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1)
    case "$kind" in
        f8) model="$MODEL_F8"; lm=mmap; aenv+=(GGML_GAUDI_WEIGHT_ON_DEVICE=1) ;;
        q4) model="$MODEL_Q4"; lm=dio ;;
        *) echo "h1428: bad model kind '$kind'" >&2; exit 2 ;;
    esac
    case "$hoist" in
        off) ;; # shipped default: GGML_GAUDI_FP8_MOE_HOIST stays unset
        on)  aenv+=(GGML_GAUDI_FP8_MOE_HOIST=1) ;;
        *)   echo "h1428: bad hoist '$hoist'" >&2; exit 2 ;;
    esac
    local log; log=$(log_path "$arm")
    [ -f "$model" ] || { echo "h1428: model missing: $model" >&2; exit 1; }
    local f
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1428: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    [ -f ./llama-bench ] || { echo "h1428: missing ./llama-bench in $TREE" >&2; exit 1; }
    local perf_n; perf_n=$(perf_logger_count)
    if [ "$perf_n" -ne 0 ]; then
        echo "h1428: $arm needs the release tree (libggml-gaudi.so has the PERF_LOGGER string)" >&2
        exit 1
    fi
    local cmdstr="./llama-bench -m $model -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm $lm -v"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm "$lm" -v
    local rc=$RUN_RC
    collect_counts "$log"

    local pp tg
    pp=$(grep -aE '^\|.*\| *pp512 *\|' "$log" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | cut -c1-200)
    tg=$(grep -aE '^\|.*\| *tg128 *\|' "$log" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | cut -c1-200)
    [ -n "$pp" ] || pass=0
    [ -n "$tg" ] || pass=0
    common_gate

    print_verdict "$arm" "$log" "$rc" "$pass" \
        "bench pp512: ${pp:-(none)}" \
        "bench tg128: ${tg:-(none)}" \
        "hoist_env: $(printf '%s\n' "${aenv[@]}" | grep -c '^GGML_GAUDI_FP8_MOE_HOIST=') set"
    exit $?
}

# ---------------------------------------------------------------- text arms
text_nonempty() { # <log> <prompt>: non-chatter text between the prompt echo and the perf line
    python3 -I - "$1" "$2" <<'PY'
import re, sys
path, prompt = sys.argv[1], sys.argv[2]
t = open(path, encoding="utf-8", errors="replace").read()
t = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", t)
t = re.sub(r"\[(?:gaudi-|h\d+)[^\n]*\n?", "", t)
lines = [re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", l) for l in t.splitlines()]
start = next((i for i, l in enumerate(lines) if l.strip() == "> " + prompt), None)
if start is None:
    sys.exit(2)
end = next((i for i, l in enumerate(lines) if i > start and l.lstrip().startswith("[ Prompt:")), None)
if end is None:
    sys.exit(3)
body = [l.strip() for l in lines[start + 1:end]]
body = [l for l in body if l and not l.startswith("ggml-gaudi:")]
sys.exit(0 if body else 4)
PY
}

run_text() { # <arm> <off|on>
    local arm=$1 hoist=$2
    local model="$MODEL_F8" lm=mmap pass=1
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1)
    case "$hoist" in
        off) ;;
        on)  aenv+=(GGML_GAUDI_FP8_MOE_HOIST=1) ;;
        *)   echo "h1428: bad hoist '$hoist'" >&2; exit 2 ;;
    esac
    local log; log=$(log_path "$arm")
    [ -f "$model" ] || { echo "h1428: model missing: $model" >&2; exit 1; }
    local f
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1428: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    [ -f ./llama-cli ] || { echo "h1428: missing ./llama-cli in $TREE" >&2; exit 1; }
    local perf_n; perf_n=$(perf_logger_count)
    if [ "$perf_n" -ne 0 ]; then
        echo "h1428: $arm needs the release tree (libggml-gaudi.so has the PERF_LOGGER string)" >&2
        exit 1
    fi
    local cmdstr="./llama-cli -m $model -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm $lm -st -v"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO" ./llama-cli -m "$model" -c 512 -p "$PROMPT" -n 64 --temp 0 -ngl 99 -lm "$lm" -st -v
    local rc=$RUN_RC
    collect_counts "$log"

    local echo_line perf_line
    echo_line=$(grep -aF "> $PROMPT" "$log" 2>/dev/null | head -1 | cut -c1-200)
    perf_line=$(grep -aF "[ Prompt:" "$log" 2>/dev/null | tail -1 | cut -c1-200)
    text_nonempty "$log" "$PROMPT"; local tne=$?
    [ -n "$echo_line" ] || pass=0
    [ -n "$perf_line" ] || pass=0
    [ "$tne" = 0 ] || pass=0
    common_gate

    print_verdict "$arm" "$log" "$rc" "$pass" \
        "prompt_echo: ${echo_line:-(none)}" \
        "perf_line: ${perf_line:-(none)}" \
        "text_nonempty_rc: $tne" \
        "hoist_env: $(printf '%s\n' "${aenv[@]}" | grep -c '^GGML_GAUDI_FP8_MOE_HOIST=') set"
    exit $?
}

usage() {
    echo "usage: h1428_hoist_ab.sh r_f8_off | r_f8_on | r_q4_off | r_q4_on | text_f8_off | text_f8_on  (repeat via H1428_R=<n>)" >&2
    exit 2
}

ARM="${1:-}"
[ -n "$ARM" ] || usage
case "$ARM" in
    r_f8_off)     run_bench "$ARM" f8 off ;;
    r_f8_on)      run_bench "$ARM" f8 on ;;
    r_q4_off)     run_bench "$ARM" q4 off ;;
    r_q4_on)      run_bench "$ARM" q4 on ;;
    text_f8_off)  run_text "$ARM" off ;;
    text_f8_on)   run_text "$ARM" on ;;
    *)            usage ;;
esac
echo "[h1428 $ARM done @ rev=$REV]"
exit 0
