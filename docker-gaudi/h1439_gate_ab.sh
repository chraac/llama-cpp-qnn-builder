#!/bin/bash
# h1439 card driver -- the three switches that already exist in the shipped
# binary, measured on the RELEASE tree at dev 643eaeae1a (the MoE-hoist flip):
#   hoist0  GGML_GAUDI_FP8_MOE_HOIST=0    the flagless ship gate of the flip
#                                       (flagless = the new default, hoist ON)
#   cache   GGML_GAUDI_BF16_CAST_CACHE=1  opt-in, never run on the device
#   unroll  GGML_GAUDI_CAST_BODY=unroll   opt-in, cells only, no model A/B
# One arm per invocation, ONE process/arm, one model load.
# Derived from h1428_hoist_ab.sh / h1429_knob_ab.sh (same base env/regime).
#
# Runs INSIDE the device container, from /mnt/build_gaudi:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- env H1439_R=1 ./h1439_gate_ab.sh r_a_off
# (copy this driver into the release build tree first: run_device.sh ships the
# build tree, not docker-gaudi/.) The driver refuses a profiling tree
# (libggml-gaudi.so must contain ZERO PERF_LOGGER strings) and any tree whose
# build_rev.txt is not 643eaeae1a.
#
# ARMS   <knob> ::= off | hoist0 | cache | unroll | cache0 | flagless
#   cache0    GGML_GAUDI_BF16_CAST_CACHE=0   the flagless gate of the h1442 cast-cache default
#   flagless  no knob, for the text arms of that gate (the tree at 53f99a0da6)
#   r_a_<knob>    aligned full-F8 (the F8 subject), llama-bench -p 512 -n 128 -r 3
#   r_u_<knob>    unaligned full-F8 (the h1428/h1429 baseline file)
#   r_q4_<knob>   Qwen4 Q4_0 (guard; the hoist does not claim it)
#   t_a_<knob> t_u_<knob>   greedy llama-cli text, 64 tokens
# A repeat number from H1439_R=<n> names the log h1439_<arm>r<N>.<rev>.log.
#
# PRE-REGISTERED BARS (fixed before the run):
#   hoist0 gate: flagless vs hoist0 on ONE binary -- tg128 >= +2.0 % on the
#     aligned fixture, pp512 no worse than -1.0 %, greedy text identical on
#     both full-F8 fixtures, Q4 chunk/op census identical; the unaligned pair
#     must reproduce the h1428 direction (flagless above hoist0).
#   cache, unroll: tg128 >= +2.0 % against flagless on the aligned fixture,
#     pp512 no worse than -1.0 %, greedy text identical, zero faults.
#   Anything else is NOT flipped.
#
# Regime: inherited GGML_GAUDI_* / GAUDI_* / GGML_SCHED_DEBUG unset first; base
# env LAUNCH=hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1,
# REQUIRE_LUTS=1, PASS_CACHE=1, SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1;
# full-F8 -lm mmap, Q4 -lm dio. GGML_GAUDI_CLAIM_TRACE is NEVER set;
# GGML_GAUDI_BATCH=0 is never set.
# llama-cli's -nkvo is a BOOLEAN flag in this tree: device KV is expressed by
# OMITTING -nkvo; -c 512 -st bound context and end after one turn.
set -u
TREE="${H1439_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1439: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1439"; mkdir -p "$OUT" || exit 1
R="${H1439_R:-}"

MODEL_F8=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_A=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
MODEL_Q4=models/Qwen4-35B-A3B-q4.gguf
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1439_TIMEOUT:-5400}"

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
        echo "$OUT/h1439_${arm}r${R}.${REV}.log"
    else
        echo "$OUT/h1439_${arm}.${REV}.log"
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
    echo "knobs: $(knob_val GGML_GAUDI_FP8_MOE_HOIST) $(knob_val GGML_GAUDI_BF16_CAST_CACHE) $(knob_val GGML_GAUDI_CAST_BODY) $(knob_val GGML_GAUDI_CLAIM_TRACE)"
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
        echo "=== h1439 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE repext=${R:-(none)} ==="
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

check_tree() { # <arm>; refuses profiling tree / missing staged files / missing model / wrong rev
    local arm=$1 f perf_n m
    for m in "$MODEL_A" "$MODEL_F8" "$MODEL_Q4"; do
        [ -f "$m" ] || { echo "h1439: model missing: $m" >&2; exit 1; }
    done
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so \
             kernels/cast_f32_to_bf16_u2_gaudi2.o kernels/cast_f16_to_f32_u4_gaudi2.o; do
        [ -f "$f" ] || { echo "h1439: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    perf_n=$(perf_logger_count)
    if [ "$perf_n" -ne 0 ]; then
        echo "h1439: $arm needs the release tree (libggml-gaudi.so has the PERF_LOGGER string)" >&2
        exit 1
    fi
    case "$REV" in
        643eaeae1a|53f99a0da6) ;;
        *) echo "h1439: $arm needs the release tree at 643eaeae1a or 53f99a0da6, found '$REV' -- refusing to run" >&2; exit 1 ;;
    esac
    case "$arm" in
        *cache0*|*flagless*)   # only meaningful on the tree where the cast cache is the default
            [ "$REV" = 53f99a0da6 ] || {
                echo "h1439: $arm needs the release tree at 53f99a0da6 (cast cache default), found '$REV'" >&2; exit 1; } ;;
    esac
}

apply_knob() { # <off|hoist0|cache|unroll>; fills global KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        off)    ;;
        hoist0) KNOB_ENV+=(GGML_GAUDI_FP8_MOE_HOIST=0) ;;
        cache)  KNOB_ENV+=(GGML_GAUDI_BF16_CAST_CACHE=1) ;;
        unroll) KNOB_ENV+=(GGML_GAUDI_CAST_BODY=unroll) ;;
        # h1442: the cast cache is the default in dev 53f99a0da6; its flagless gate is the
        # new default (flagless) against this arm. Refused on the older tree (see check_tree).
        cache0) KNOB_ENV+=(GGML_GAUDI_BF16_CAST_CACHE=0) ;;
        *)      echo "h1439: bad knob '$1'" >&2; exit 2 ;;
    esac
}

pick_model() { # <a|f8|q4>; sets MODEL LM
    LM=mmap
    case "$1" in
        a)  MODEL="$MODEL_A" ;;
        f8) MODEL="$MODEL_F8" ;;
        q4) MODEL="$MODEL_Q4"; LM=dio ;;
        *)  echo "h1439: bad fixture '$1'" >&2; exit 2 ;;
    esac
}

arm_env() { # <knob>; sets GENV
    apply_knob "$1"
    GENV=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1 ${KNOB_ENV[@]+"${KNOB_ENV[@]}"})
}

# ---------------------------------------------------------------- bench arms
run_bench() { # <arm> <a|f8|q4> <knob>
    local arm=$1 fx=$2 knob=$3
    local model lm pass=1
    pick_model "$fx"; model="$MODEL"; lm="$LM"
    arm_env "$knob"
    local -a aenv=("${GENV[@]}")
    local log; log=$(log_path "$arm")
    check_tree "$arm"
    [ -f ./llama-bench ] || { echo "h1439: missing ./llama-bench in $TREE" >&2; exit 1; }
    [ ! -e "$log" ] || { echo "h1439: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 512 -n 128 -r 3 -ngl 99 -nkvo 0 -lm $lm -v"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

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

run_text() { # <arm> <a|f8> <knob>
    local arm=$1 fx=$2 knob=$3
    local model lm pass=1
    pick_model "$fx"; model="$MODEL"; lm="$LM"
    arm_env "$knob"
    local -a aenv=("${GENV[@]}")
    local log; log=$(log_path "$arm")
    check_tree "$arm"
    [ -f ./llama-cli ] || { echo "h1439: missing ./llama-cli in $TREE" >&2; exit 1; }
    [ ! -e "$log" ] || { echo "h1439: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-cli -m $model -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm $lm -st -v"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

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
    echo "usage: h1439_gate_ab.sh r_{a,u,q4}_{off,hoist0,cache,unroll,cache0,flagless} | t_{a,u}_{off,hoist0,cache,unroll,cache0,flagless}  (repeat via H1439_R=<n>)" >&2
    exit 2
}

ARM="${1:-}"
[ -n "$ARM" ] || usage
case "$ARM" in
    r_a_*)     run_bench "$ARM" a  "${ARM#r_a_}" ;;
    r_u_*)     run_bench "$ARM" f8 "${ARM#r_u_}" ;;
    r_q4_*)    run_bench "$ARM" q4 "${ARM#r_q4_}" ;;
    t_a_*)     run_text  "$ARM" a  "${ARM#t_a_}" ;;
    t_u_*)     run_text  "$ARM" f8 "${ARM#t_u_}" ;;
    *)         usage ;;
esac
