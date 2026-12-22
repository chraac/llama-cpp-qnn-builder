#!/bin/bash
# h1436b card driver -- decode-path numerics follow-up to h1436: batch-1
# perplexity and greedy decode text on the aligned vs unaligned full-F8 Qwen4
# fixture (release tree at dev a1a569470e). One arm per invocation, ONE
# process/arm, one model load.
#
# Runs INSIDE the device container, from /mnt/build_gaudi:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- env H1436B_R=1 ./h1436b_decode.sh ppl_b1_aligned
# (copy this driver into the release build tree first: run_device.sh ships the
# build tree, not docker-gaudi/.) The driver refuses a profiling tree
# (libggml-gaudi.so must contain ZERO PERF_LOGGER strings).
#
# ARMS
#   ppl_b1_unaligned / ppl_b1_aligned / ppl_b1_q4
#       ./llama-perplexity -m <model> -f <corpus> -c 64 -b 1 --chunks 16 \
#           -ngl 99 -nkvo -lm <mmap|dio> -v
#   text_<unaligned|aligned>_p1|p2|p3
#       ./llama-cli -m <model> -c 512 -p "<16-word prompt>" -n 128 --temp 0 \
#           -ngl 99 -lm mmap -st -v        (h1435 text arm; -nkvo omitted = device KV)
# A repeat number from H1436B_R=<n> names the log h1436b_<arm>r<N>.<rev>.log.
#
# Regime: identical to h1436 / h1435 rate arms: inherited GGML_GAUDI_* /
# GAUDI_* / GGML_SCHED_DEBUG unset first; base env LAUNCH=hlthunk,
# KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1, PASS_CACHE=1,
# SET_ROWS_STRIDED=1, WEIGHT_ON_DEVICE=1; no claim knob; no hoist knob;
# GGML_GAUDI_CLAIM_TRACE is NEVER set.
set -u
TREE="${H1436B_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1436b: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1436"; mkdir -p "$OUT" || exit 1
R="${H1436B_R:-}"

MODEL_UNALIGNED=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_ALIGNED=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
MODEL_Q4=models/Qwen4-35B-A3B-q4.gguf
CORPUS="$TREE/h1363_ppl_corpus.txt"
CORPUS_SHA256=e06513a4d5384ba24b131297501d55308a289a18ebfd6e443bf40b2f4b86afad

P1="The history of modern computing began with mechanical calculators built in the nineteenth century for railways"
P2="Coffee cultivation spread across the tropical highlands of South America and became an important export commodity"
P3="The lighthouse stood on the rocky headland and guided ships through the narrow channel in winter"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-perplexity: error|llama-cli: error|prepared pass submission failed'
TMO="${H1436B_TIMEOUT:-2400}"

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

RUN_RC=0
run_to_log() { # <log> <timeout> <cmd...>
    local log=$1 tmo=$2; shift 2
    local out rc
    out=$(timeout "$tmo" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "$@" </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    unset out
    RUN_RC=$rc
}

perf_logger_count() {
    grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n'
}

log_path() {
    local arm=$1
    if [ -n "$R" ]; then
        echo "$OUT/h1436b_${arm}r${R}.${REV}.log"
    else
        echo "$OUT/h1436b_${arm}.${REV}.log"
    fi
}

collect_counts() { # <log>; sets ATT MOCK FAULT STOP ERRH L10_LINE BUILD_LINE TENSORS_LINE KNOBS_LINE
    local log=$1
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true)
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true)
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    BUILD_LINE=$(grep -aE '^build: ' "$log" 2>/dev/null | tail -1)
    TENSORS_LINE=$(grep -a 'llama_model_loader: loaded meta data' "$log" 2>/dev/null | tail -1)
    KNOBS_LINE=$(grep -a '\[gaudi-knobs\]' "$log" 2>/dev/null | tail -1)
}

knob_val() {
    local name=$1 v
    if [ -z "${KNOBS_LINE:-}" ]; then echo "(no-knobs-line)"; return; fi
    v=$(printf '%s\n' "$KNOBS_LINE" | grep -ao "${name}=[^ ]*" | head -1)
    echo "${v:-${name}=(not-listed)}"
}

write_header() { # <log> <arm> <model> <cmd-str> <aenv...>
    local log=$1 arm=$2 model=$3 cmdstr=$4; shift 4
    local perf_n drv_md5 bin_md5 corpus_sha
    perf_n=$(perf_logger_count)
    drv_md5=$(md5sum "$0" 2>/dev/null | awk '{print $1}')
    bin_md5=$(md5sum ./llama-perplexity ./libllama-perplexity-impl.so ./llama-cli ./libllama-cli-impl.so ./libllama.so ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')
    corpus_sha=$(sha256sum "$CORPUS" 2>/dev/null | awk '{print $1}')
    {
        echo "=== h1436b $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE repext=${R:-(none)} ==="
        echo "driver: ${drv_md5:-(missing)}  $0"
        echo "binary: $bin_md5"
        echo "lib_perf_logger_strings: $perf_n"
        echo "corpus: $CORPUS sha256=${corpus_sha:-(missing)}"
        echo "model: $model"
        echo "cmd: $cmdstr"
        local f
        for f in "$@"; do echo "  env $f"; done
        echo "--- BEGIN $arm ---"
    } >"$log" 2>&1
}

check_tree() { # <arm> <model> <tool>
    local arm=$1 model=$2 tool=$3 f perf_n corpus_sha
    [ -f "$model" ] || { echo "h1436b: model missing: $model" >&2; exit 1; }
    [ -f "$CORPUS" ] || { echo "h1436b: corpus missing: $CORPUS" >&2; exit 1; }
    corpus_sha=$(sha256sum "$CORPUS" 2>/dev/null | awk '{print $1}')
    if [ "$corpus_sha" != "$CORPUS_SHA256" ]; then
        echo "h1436b: corpus sha256 mismatch: $corpus_sha != $CORPUS_SHA256" >&2
        exit 1
    fi
    [ -x "./$tool" ] || { echo "h1436b: missing ./$tool in $TREE" >&2; exit 1; }
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1436b: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    perf_n=$(perf_logger_count)
    if [ "$perf_n" -ne 0 ]; then
        echo "h1436b: $arm needs the release tree (libggml-gaudi.so has the PERF_LOGGER string)" >&2
        exit 1
    fi
}

common_gate() {
    [ "$RUN_RC" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
}

# ---------------------------------------------------------------- ppl batch 1
run_ppl_b1() { # <arm> <unaligned|aligned|q4>
    local arm=$1 which=$2
    local model lm pass=1
    case "$which" in
        unaligned) model="$MODEL_UNALIGNED"; lm=mmap ;;
        aligned)   model="$MODEL_ALIGNED";   lm=mmap ;;
        q4)        model="$MODEL_Q4";        lm=dio  ;;
        *) echo "h1436b: bad model kind '$which'" >&2; exit 2 ;;
    esac
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1)
    local log; log=$(log_path "$arm")
    check_tree "$arm" "$model" llama-perplexity
    local cmdstr="./llama-perplexity -m $model -f $CORPUS -c 64 -b 1 --chunks 16 -ngl 99 -nkvo -lm $lm -v"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO" ./llama-perplexity -m "$model" -f "$CORPUS" -c 64 -b 1 --chunks 16 -ngl 99 -nkvo -lm "$lm" -v
    local rc=$RUN_RC
    collect_counts "$log"
    local clean PPL_LINE CHUNKS_LINE PROMPT_EVAL_LINE
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    PPL_LINE=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
    CHUNKS_LINE=$(printf '%s\n' "$clean" | grep -aE '^\[[0-9]+\][0-9]' | tail -1)
    PROMPT_EVAL_LINE=$(printf '%s\n' "$clean" | grep -a 'prompt eval time' | tail -1)

    [ -n "$PPL_LINE" ] || pass=0
    [ -n "$CHUNKS_LINE" ] || pass=0
    [ -n "$BUILD_LINE" ] || BUILD_LINE="build: (no line printed)"
    printf '%s\n' "$PPL_LINE" | grep -aqiE 'nan|inf' && pass=0
    common_gate

    local at_ln fa_ln st_ln er_ln
    at_ln=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)
    fa_ln=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)
    st_ln=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)
    er_ln=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TMO}s"
        echo "  attest: count=$ATT first=${at_ln:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=${fa_ln:-(none)}"
        echo "  stop: count=$STOP first=${st_ln:-(none)}"
        echo "  errors: count=$ERRH first=${er_ln:-(none)}"
        echo "  build: ${BUILD_LINE}"
        echo "  tensors: ${TENSORS_LINE}"
        echo "  ppl: ${PPL_LINE:-(missing)}"
        echo "  chunks: ${CHUNKS_LINE:-(missing)}"
        echo "  prompt_eval: ${PROMPT_EVAL_LINE:-(missing)}"
        echo "  knobs: $(knob_val GGML_GAUDI_CLAIM_SCALE) $(knob_val GGML_GAUDI_CONCAT_DECODE) $(knob_val GGML_GAUDI_FP8_MOE_HOIST) $(knob_val GGML_GAUDI_CLAIM_TRACE)"
        echo "  L10: ${L10_LINE:-(missing)}"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

# ---------------------------------------------------------------- greedy text
run_text() { # <arm> <unaligned|aligned> <p1|p2|p3>
    local arm=$1 which=$2 pk=$3
    local model pass=1 prompt
    case "$which" in
        unaligned) model="$MODEL_UNALIGNED" ;;
        aligned)   model="$MODEL_ALIGNED" ;;
        *) echo "h1436b: bad model kind '$which'" >&2; exit 2 ;;
    esac
    case "$pk" in
        p1) prompt="$P1" ;;
        p2) prompt="$P2" ;;
        p3) prompt="$P3" ;;
        *) echo "h1436b: bad prompt '$pk'" >&2; exit 2 ;;
    esac
    local wc; wc=$(printf '%s\n' "$prompt" | wc -w | tr -d ' ')
    [ "$wc" = 16 ] || { echo "h1436b: prompt $pk has $wc words, expected 16" >&2; exit 1; }
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1)
    local log; log=$(log_path "$arm")
    check_tree "$arm" "$model" llama-cli
    local cmdstr="./llama-cli -m $model -c 512 -p \"$prompt\" -n 128 --temp 0 -ngl 99 -lm mmap -st -v"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO" ./llama-cli -m "$model" -c 512 -p "$prompt" -n 128 --temp 0 -ngl 99 -lm mmap -st -v
    local rc=$RUN_RC
    collect_counts "$log"
    local clean PERF_LINE IDS N_IDS
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    PERF_LINE=$(printf '%s\n' "$clean" | grep -aF '[ Prompt:' | tail -1)
    IDS=$(printf '%s\n' "$clean" | grep -aoE 'slot decode token, id=[0-9]+' | sed 's/.*id=//' | tr '\n' ' ' | sed 's/ $//')
    N_IDS=$(printf '%s\n' "$IDS" | wc -w | tr -d ' ')

    [ -n "$IDS" ] || pass=0
    [ -n "$BUILD_LINE" ] || BUILD_LINE="build: (no line printed)"
    common_gate

    local at_ln fa_ln st_ln er_ln
    at_ln=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)
    fa_ln=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)
    st_ln=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)
    er_ln=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TMO}s"
        echo "  attest: count=$ATT first=${at_ln:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=${fa_ln:-(none)}"
        echo "  stop: count=$STOP first=${st_ln:-(none)}"
        echo "  errors: count=$ERRH first=${er_ln:-(none)}"
        echo "  build: ${BUILD_LINE}"
        echo "  tensors: ${TENSORS_LINE}"
        echo "  prompt: $pk ($wc words) $prompt"
        echo "  perf_line: ${PERF_LINE:-(none)}"
        echo "  n_ids: $N_IDS"
        echo "  ids: $IDS"
        echo "  knobs: $(knob_val GGML_GAUDI_CLAIM_SCALE) $(knob_val GGML_GAUDI_CONCAT_DECODE) $(knob_val GGML_GAUDI_FP8_MOE_HOIST) $(knob_val GGML_GAUDI_CLAIM_TRACE)"
        echo "  L10: ${L10_LINE:-(missing)}"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

# ------------------------------------------------- per-token log-prob dump
run_dlog() { # <arm> <unaligned|aligned>
    local arm=$1 which=$2
    local model pass=1
    case "$which" in
        unaligned) model="$MODEL_UNALIGNED" ;;
        aligned)   model="$MODEL_ALIGNED" ;;
        *) echo "h1436b: bad model kind '$which'" >&2; exit 2 ;;
    esac
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1)
    local log; log=$(log_path "$arm")
    local lf="$OUT/h1436b_dlog_${which}.logits"
    rm -f "$lf"
    check_tree "$arm" "$model" llama-perplexity
    local cmdstr="./llama-perplexity -m $model -f $CORPUS -c 64 -b 1 --chunks 4 -ngl 99 -nkvo -lm mmap --save-all-logits $lf -v"
    write_header "$log" "$arm" "$model" "$cmdstr" "${aenv[@]}"

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO" ./llama-perplexity -m "$model" -f "$CORPUS" -c 64 -b 1 --chunks 4 -ngl 99 -nkvo -lm mmap --save-all-logits "$lf" -v
    local rc=$RUN_RC
    collect_counts "$log"
    local clean PPL_LINE CHUNKS_LINE lsize lsha
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    PPL_LINE=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
    CHUNKS_LINE=$(printf '%s\n' "$clean" | grep -aE '^\[[0-9]+\][0-9]' | tail -1)
    lsize=$(stat -c %s "$lf" 2>/dev/null || echo 0)
    lsha=$(sha256sum "$lf" 2>/dev/null | awk '{print $1}')

    [ -n "$PPL_LINE" ] || pass=0
    [ "$lsize" -gt 0 ] || pass=0
    [ -n "$BUILD_LINE" ] || BUILD_LINE="build: (no line printed)"
    common_gate

    local at_ln fa_ln st_ln er_ln
    at_ln=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)
    fa_ln=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)
    st_ln=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)
    er_ln=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TMO}s"
        echo "  attest: count=$ATT first=${at_ln:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=${fa_ln:-(none)}"
        echo "  stop: count=$STOP first=${st_ln:-(none)}"
        echo "  errors: count=$ERRH first=${er_ln:-(none)}"
        echo "  build: ${BUILD_LINE}"
        echo "  tensors: ${TENSORS_LINE}"
        echo "  ppl: ${PPL_LINE:-(missing)}"
        echo "  chunks: ${CHUNKS_LINE:-(missing)}"
        echo "  logits_file: $lf size=$lsize sha256=${lsha:-(none)}"
        echo "  knobs: $(knob_val GGML_GAUDI_CLAIM_SCALE) $(knob_val GGML_GAUDI_CONCAT_DECODE) $(knob_val GGML_GAUDI_FP8_MOE_HOIST) $(knob_val GGML_GAUDI_CLAIM_TRACE)"
        echo "  L10: ${L10_LINE:-(missing)}"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

usage() {
    echo "usage: h1436b_decode.sh ppl_b1_unaligned | ppl_b1_aligned | ppl_b1_q4 | dlog_unaligned | dlog_aligned | text_<unaligned|aligned>_<p1|p2|p3>  (repeat via H1436B_R=<n>)" >&2
    exit 2
}

ARM="${1:-}"
[ -n "$ARM" ] || usage
case "$ARM" in
    ppl_b1_unaligned) run_ppl_b1 "$ARM" unaligned ;;
    ppl_b1_aligned)   run_ppl_b1 "$ARM" aligned ;;
    ppl_b1_q4)        run_ppl_b1 "$ARM" q4 ;;
    dlog_unaligned)   run_dlog "$ARM" unaligned ;;
    dlog_aligned)     run_dlog "$ARM" aligned ;;
    text_unaligned_p1) run_text "$ARM" unaligned p1 ;;
    text_unaligned_p2) run_text "$ARM" unaligned p2 ;;
    text_unaligned_p3) run_text "$ARM" unaligned p3 ;;
    text_aligned_p1)   run_text "$ARM" aligned p1 ;;
    text_aligned_p2)   run_text "$ARM" aligned p2 ;;
    text_aligned_p3)   run_text "$ARM" aligned p3 ;;
    *) usage ;;
esac
echo "[h1436b $ARM done @ rev=$REV]"
exit 0
