#!/bin/bash
# h1435 card driver -- aligned full-F8 Qwen4 fixture on the RELEASE tree
# (dev a1a569470e). One arm per invocation, ONE process/arm, one model load.
# Derived from h1428_hoist_ab.sh / h1429_knob_ab.sh (same release tree, same
# base env/regime).
#
# Runs INSIDE the device container, from /mnt/build_gaudi:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- env H1435_R=1 ./h1435_aligned.sh r_aligned
# (copy this driver into the release build tree first: run_device.sh ships the
# build tree, not docker-gaudi/.) The driver refuses a profiling tree
# (libggml-gaudi.so must contain ZERO PERF_LOGGER strings).
#
# ARMS
#   r_aligned    aligned fixture, llama-bench -p 512 -n 128 -r 3 (flagless)
#   r_unaligned  unaligned fixture, same bench command
#   sd_aligned   aligned fixture, sched-split dump: GGML_SCHED_DEBUG=2,
#                ./llama-bench -p 0 -n 4 -r 1
#   text_aligned aligned fixture, greedy llama-cli (h1428 prompt/flags)
# A repeat number from H1435_R=<n> (set via the container env) names the log
# h1435_<arm>r<N>.<rev>.log so no run overwrites another; unset uses
# h1435_<arm>.<rev>.log.
#
# Regime: inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG unset first; base
# env LAUNCH=hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1,
# REQUIRE_LUTS=1, PASS_CACHE=1, SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1;
# full-F8 -lm mmap. GGML_GAUDI_FP8_MOE_HOIST is UNSET on every arm;
# GGML_GAUDI_CLAIM_TRACE is NEVER set; GGML_GAUDI_BATCH=0 is never set; no
# claim knob is set.
# llama-cli's -nkvo is a BOOLEAN flag in this tree (common/arg.cpp handler_bool):
# device KV is expressed by OMITTING -nkvo (KV offload defaults ON); -c 512 -st
# bound context and end after one turn (same deviation as h1428).
set -u
TREE="${H1435_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1435: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1435"; mkdir -p "$OUT" || exit 1
R="${H1435_R:-}"

MODEL_UNALIGNED=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_ALIGNED=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1435_TIMEOUT:-1800}"

# Unset every inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG first.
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
        echo "$OUT/h1435_${arm}r${R}.${REV}.log"
    else
        echo "$OUT/h1435_${arm}.${REV}.log"
    fi
}

collect_counts() { # <log>; sets ATT MOCK FAULT STOP ERRH L10_LINE HITS CENSUS_LINE KNOBS_LINE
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
    # llama-cli -v can timestamp-prefix the knobs line ("0.46... I [gaudi-knobs]")
    KNOBS_LINE=$(grep -a '\[gaudi-knobs\]' "$log" 2>/dev/null | tail -1)
}

knob_val() { # <name>: raw value from the [gaudi-knobs] header, or (no-knobs-line)
    local name=$1 v
    if [ -z "${KNOBS_LINE:-}" ]; then echo "(no-knobs-line)"; return; fi
    v=$(printf '%s\n' "$KNOBS_LINE" | grep -ao "${name}=[^ ]*" | head -1)
    echo "${v:-${name}=(not-listed)}"
}

knob_summary() {
    echo "knobs: $(knob_val GGML_GAUDI_CLAIM_SCALE) $(knob_val GGML_GAUDI_CONCAT_DECODE) $(knob_val GGML_GAUDI_FP8_MOE_HOIST) $(knob_val GGML_GAUDI_CLAIM_TRACE)"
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
    [ -n "$KNOBS_LINE" ] || pass=0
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
        echo "  $(knob_summary)"
        echo "  engagement: ${CENSUS_LINE:-(missing)}"
        echo "  L10: ${L10_LINE:-(missing)}"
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
        echo "=== h1435 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE repext=${R:-(none)} ==="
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

check_tree() { # <arm> <model>; refuses profiling tree / missing staged files
    local arm=$1 model=$2 f perf_n
    [ -f "$model" ] || { echo "h1435: model missing: $model" >&2; exit 1; }
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1435: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    perf_n=$(perf_logger_count)
    if [ "$perf_n" -ne 0 ]; then
        echo "h1435: $arm needs the release tree (libggml-gaudi.so has the PERF_LOGGER string)" >&2
        exit 1
    fi
}

# ---------------------------------------------------------------- bench arms
run_bench() { # <arm> <aligned|unaligned>
    local arm=$1 which=$2
    local model lm=mmap pass=1
    case "$which" in
        aligned)   model="$MODEL_ALIGNED" ;;
        unaligned) model="$MODEL_UNALIGNED" ;;
        *) echo "h1435: bad model kind '$which'" >&2; exit 2 ;;
    esac
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1)
    local log; log=$(log_path "$arm")
    check_tree "$arm" "$model"
    [ -f ./llama-bench ] || { echo "h1435: missing ./llama-bench in $TREE" >&2; exit 1; }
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
        "bench tg128: ${tg:-(none)}"
    exit $?
}

# ---------------------------------------------------------------- sched dump
run_sd() { # <arm>
    local arm=$1
    local model="$MODEL_ALIGNED" lm=mmap pass=1
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1 GGML_SCHED_DEBUG=2)
    local log; log=$(log_path "$arm")
    check_tree "$arm" "$model"
    [ -f ./llama-bench ] || { echo "h1435: missing ./llama-bench in $TREE" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2)"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    local rc=$RUN_RC
    collect_counts "$log"
    local dumps
    dumps=$(grep -ac '^## SPLIT #0:' "$log" 2>/dev/null || true)
    [ "$dumps" -gt 0 ] || pass=0
    common_gate

    print_verdict "$arm" "$log" "$rc" "$pass" \
        "sched_debug: GGML_SCHED_DEBUG=2 split_graph_blocks=$dumps"
    exit $?
}

# ---------------------------------------------------------------- text arm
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

run_text() { # <arm>
    local arm=$1
    local model="$MODEL_ALIGNED" lm=mmap pass=1
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1)
    local log; log=$(log_path "$arm")
    check_tree "$arm" "$model"
    [ -f ./llama-cli ] || { echo "h1435: missing ./llama-cli in $TREE" >&2; exit 1; }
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
        "text_nonempty_rc: $tne"
    exit $?
}

usage() {
    echo "usage: h1435_aligned.sh r_aligned | r_unaligned | sd_aligned | text_aligned  (repeat via H1435_R=<n>)" >&2
    exit 2
}

ARM="${1:-}"
[ -n "$ARM" ] || usage
case "$ARM" in
    r_aligned)   run_bench "$ARM" aligned ;;
    r_unaligned) run_bench "$ARM" unaligned ;;
    sd_aligned)  run_sd "$ARM" ;;
    text_aligned) run_text "$ARM" ;;
    *)           usage ;;
esac
echo "[h1435 $ARM done @ rev=$REV]"
exit 0
