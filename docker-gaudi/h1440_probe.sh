#!/bin/bash
# h1440 PROBE card driver -- the CPU sigmoid moved to the device with what the
# shipped binary already has: the existing claim knob and the existing body.
# No build. RELEASE tree at dev 643eaeae1a (MoE hoist the default).
#
#   sig   GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SOFTPLUS=0
#         -> every SIGMOID node is claimed with kernels/unary_f32_gaudi2.c
#            (UNARY_SIGMOID, v_sigmoid_f32); SILU and SOFTPLUS stay on the CPU.
#
# This is NOT the h1440 plan's design (an exact body that rides the producer's
# pass). It answers two questions the plan needs, on the real model:
#   (1) perf: does the claim as the pass builder treats it today regress?
#   (2) shape: does a claimed SIGMOID join its neighbours' GAUDI split, and
#       what happens to the compound islands (sd_a_sig dump)?
# The existing body is not bit-exact with the CPU (27B: h1190/h1196), so the
# text pair is EXPECTED to differ; it is recorded, not gated on identity.
#
# ARMS
#   r_a_off r_a_sig r_a_pure    aligned full-F8 llama-bench -p 512 -n 128 -r 3
#   t_a_off t_a_sig t_a_pure    aligned full-F8 greedy llama-cli text, 64 tokens
#   sd_a_sig sd_a_pure          aligned full-F8 scheduler dump, -p 0 -n 4 -r 1
# The `sig` arm is NOT sigmoid-only: CLAIM_EXTRA also claims SCALE, SSM_CONV and the
# indexer CONCAT islands (measured: 284 SCALE islands leave the CPU, see the sd_a_sig
# dump). The `pure` arm adds GGML_GAUDI_CLAIM_OFF=SCALE,SSM_CONV,CONCAT so that only
# SIGMOID is claimed. Pre-registered prediction for the sd_a_pure dump: 1680 splits
# = 840 CPU / 840 GAUDI (flagless 1742 = 871 / 871, minus the 141 standalone SIGMOID
# islands, plus one extra CPU island per hyper-connection combine that the claimed
# SIGMOID splits in two: 79).
# A repeat number from H1440_R=<n> names the log h1440_<arm>r<N>.<rev>.log.
#
# Regime as h1439: inherited GGML_GAUDI_* unset first; base env LAUNCH=hlthunk,
# KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1, PASS_CACHE=1,
# SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1, -lm mmap. GGML_GAUDI_CLAIM_TRACE is
# NEVER set.
set -u
TREE="${H1440_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1440: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1440"; mkdir -p "$OUT" || exit 1
R="${H1440_R:-}"

MODEL_F8=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_A=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
MODEL_Q4=models/Qwen4-35B-A3B-q4.gguf
PROMPT="The industrial revolution began in Great Britain during the eighteenth century with several important textile inventions"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1440_TIMEOUT:-5400}"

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
        echo "$OUT/h1440_${arm}r${R}.${REV}.log"
    else
        echo "$OUT/h1440_${arm}.${REV}.log"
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
    echo "knobs: $(knob_val GGML_GAUDI_CLAIM_EXTRA) $(knob_val GGML_GAUDI_CLAIM_SILU) $(knob_val GGML_GAUDI_CLAIM_SOFTPLUS) $(knob_val GGML_GAUDI_CLAIM_OFF) $(knob_val GGML_GAUDI_CLAIM_TRACE)"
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
        echo "=== h1440 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE repext=${R:-(none)} ==="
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
        [ -f "$m" ] || { echo "h1440: model missing: $m" >&2; exit 1; }
    done
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so \
             kernels/cast_f32_to_bf16_u2_gaudi2.o kernels/cast_f16_to_f32_u4_gaudi2.o; do
        [ -f "$f" ] || { echo "h1440: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    perf_n=$(perf_logger_count)
    if [ "$perf_n" -ne 0 ]; then
        echo "h1440: $arm needs the release tree (libggml-gaudi.so has the PERF_LOGGER string)" >&2
        exit 1
    fi
    [ "$REV" = 643eaeae1a ] || {
        echo "h1440: $arm needs the release tree at 643eaeae1a, found '$REV' -- refusing to run" >&2; exit 1; }
}

apply_knob() { # <off|sig>; fills global KNOB_ENV
    KNOB_ENV=()
    case "$1" in
        off) ;;
        sig) KNOB_ENV+=(GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SOFTPLUS=0) ;;
        # CLAIM_EXTRA also claims SCALE, SSM_CONV and the indexer CONCAT islands (the h1429
        # set among them), and only the three unaries have per-op off knobs. CLAIM_OFF is the
        # reject-only seam that keeps them on the CPU, so `pure` claims SIGMOID and nothing else.
        pure) KNOB_ENV+=(GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_SILU=0 GGML_GAUDI_CLAIM_SOFTPLUS=0 GGML_GAUDI_CLAIM_OFF=SCALE,SSM_CONV,CONCAT) ;;
        *)   echo "h1440: bad knob '$1'" >&2; exit 2 ;;
    esac
}

pick_model() { # <a|f8|q4>; sets MODEL LM
    LM=mmap
    case "$1" in
        a)  MODEL="$MODEL_A" ;;
        f8) MODEL="$MODEL_F8" ;;
        q4) MODEL="$MODEL_Q4"; LM=dio ;;
        *)  echo "h1440: bad fixture '$1'" >&2; exit 2 ;;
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
    [ -f ./llama-bench ] || { echo "h1440: missing ./llama-bench in $TREE" >&2; exit 1; }
    [ ! -e "$log" ] || { echo "h1440: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    [ -f ./llama-cli ] || { echo "h1440: missing ./llama-cli in $TREE" >&2; exit 1; }
    [ ! -e "$log" ] || { echo "h1440: log exists, refusing to overwrite: $log" >&2; exit 1; }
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
    echo "usage: h1440_probe.sh r_a_{off,sig,pure} | t_a_{off,sig,pure} | sd_a_{sig,pure}  (repeat via H1440_R=<n>)" >&2
    exit 2
}

# ---------------------------------------------------------------- sched dump
run_sd() { # <arm> <knob>
    local arm=$1 knob=$2 pass=1 model="$MODEL_A" lm=mmap
    arm_env "$knob"
    local -a aenv=("${GENV[@]}" GGML_SCHED_DEBUG=2)
    GENV=("${aenv[@]}")     # run_to_log passes GENV to the tool; the dump needs the debug level
    local log; log=$(log_path "$arm")
    check_tree "$arm"
    [ ! -e "$log" ] || { echo "h1440: log exists, refusing to overwrite: $log" >&2; exit 1; }
    local cmdstr="./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm $lm -v  (env GGML_SCHED_DEBUG=2, $knob)"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

    run_to_log "$log" "$TMO" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v
    local rc=$RUN_RC
    collect_counts "$log"
    local dumps first0
    dumps=$(grep -ac '^## SPLIT #0:' "$log" 2>/dev/null || true)
    first0=$(grep -am1 '^## SPLIT #0:' "$log" 2>/dev/null | cut -c1-120)
    [ "$dumps" -gt 0 ] || pass=0
    [ -n "$first0" ] || pass=0
    common_gate

    print_verdict "$arm" "$log" "$rc" "$pass" \
        "sched_debug: GGML_SCHED_DEBUG=2 split_graph_dumps=$dumps first='${first0:-(none)}'"
    exit $?
}

ARM="${1:-}"
[ -n "$ARM" ] || usage
case "$ARM" in
    r_a_off|r_a_sig|r_a_pure) run_bench "$ARM" a "${ARM#r_a_}" ;;
    t_a_off|t_a_sig|t_a_pure) run_text  "$ARM" a "${ARM#t_a_}" ;;
    sd_a_sig)                run_sd    "$ARM" sig ;;
    sd_a_pure)               run_sd    "$ARM" pure ;;
    *)                usage ;;
esac
