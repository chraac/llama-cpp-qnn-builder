#!/bin/bash
# h1437 card driver -- aligned vs unaligned full-F8 Qwen4 decode divergence:
# step 1 CPU-backend identity, step 2 model-free GEMV cells. One arm per
# invocation, ONE process/arm, release tree at dev a1a569470e.
#
# Runs INSIDE the device container, from /mnt/build_gaudi:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi -- env H1437_R=1 ./h1437_diag.sh cpu_unaligned
# (copy this driver into the release build tree first.) No PERF_LOGGER string
# in libggml-gaudi.so (release tree).
#
# ARMS
#   cpu_unaligned | cpu_aligned
#       ./llama-cli -m <model> -c 128 -p "<P1>" -n 16 --temp 0 -ngl 0 \
#           -lm mmap -nr -v          (CPU backend; -nr avoids CPU repack)
#   bf16_auto | bf16_r2 | bf16_r6
#       ./test-gaudi-bf16-gemv-bodies --gtest_filter=GaudiBf16GemvBodies.*
#       with GGML_GAUDI_BF16_GEMV_BODY unset / bf16a_r2 / bf16a_r6
#   q4_smoke
#       ./test-backend-ops test -b GAUDI0 -o MUL_MAT -p 'type_a=q4_0.*n=1'
#   q4_backend_ops_bf16
#       ./test-backend-ops test -b GAUDI0 -o MUL_MAT -p 'type_a=bf16.*n=1,k=256'
set -u
TREE="${H1437_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1437: tree missing: $TREE" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1437"; mkdir -p "$OUT" || exit 1
R="${H1437_R:-}"

MODEL_UNALIGNED=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_ALIGNED=/mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf
P1="The history of modern computing began with mechanical calculators built in the nineteenth century for railways"

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-cli: error'
TMO="${H1437_TIMEOUT:-1800}"
CTMO="${H1437_CELL_TIMEOUT:-600}"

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
CEL_ENV=(
    "${BASE_ENV[@]}"
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_WEIGHT_ON_DEVICE=1"
)

perf_logger_count() {
    grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n'
}

log_path() {
    local arm=$1
    if [ -n "$R" ]; then echo "$OUT/h1437_${arm}r${R}.${REV}.log"; else echo "$OUT/h1437_${arm}.${REV}.log"; fi
}

check_tree() {
    local tool=$1 f perf_n
    [ -x "./$tool" ] || { echo "h1437: missing ./$tool in $TREE" >&2; exit 1; }
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1437: missing $f in $TREE" >&2; exit 1; }
    done
    perf_n=$(perf_logger_count)
    if [ "$perf_n" -ne 0 ]; then
        echo "h1437: needs the release tree (libggml-gaudi.so has PERF_LOGGER)" >&2
        exit 1
    fi
}

write_header() { # <log> <arm> <cmdstr> <env...>
    local log=$1 arm=$2 cmdstr=$3; shift 3
    local drv_md5 bin_md5
    drv_md5=$(md5sum "$0" 2>/dev/null | awk '{print $1}')
    bin_md5=$(md5sum ./llama-cli ./libllama-cli-impl.so ./libllama.so ./libggml-gaudi.so \
                      ./test-gaudi-bf16-gemv-bodies ./test-backend-ops 2>/dev/null | tr -d '\r' | tr '\n' ' ')
    {
        echo "=== h1437 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE repext=${R:-(none)} ==="
        echo "driver: ${drv_md5:-(missing)}  $0"
        echo "binary: $bin_md5"
        echo "lib_perf_logger_strings: $(perf_logger_count)"
        echo "cmd: $cmdstr"
        local f
        for f in "$@"; do echo "  env $f"; done
        echo "--- BEGIN $arm ---"
    } >"$log" 2>&1
}

run_cpu() { # <arm> <unaligned|aligned>
    local arm=$1 which=$2 model pass=1 log
    case "$which" in
        unaligned) model="$MODEL_UNALIGNED" ;;
        aligned)   model="$MODEL_ALIGNED" ;;
        *) echo "h1437: bad kind $which" >&2; exit 2 ;;
    esac
    log=$(log_path "$arm")
    check_tree llama-cli
    [ -f "$model" ] || { echo "h1437: model missing: $model" >&2; exit 1; }
    local cmdstr="./llama-cli -m $model -c 128 -p \"$P1\" -n 16 --temp 0 -ngl 0 -dev none -lm mmap -nr -v"
    write_header "$log" "$arm" "$cmdstr" "${BASE_ENV[@]}"
    local out rc
    out=$(timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${BASE_ENV[@]}" \
          ./llama-cli -m "$model" -c 128 -p "$P1" -n 16 --temp 0 -ngl 0 -dev none -lm mmap -nr -v </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    local clean IDS PIECES N_IDS ATT MOCK FAULT STOP ERRH
    clean=$(printf '%s\n' "$out" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    IDS=$(printf '%s\n' "$clean" | grep -aoE 'next token: +[0-9]+' | sed -E 's/.*: +//' | head -16 | tr '\n' ' ' | sed 's/ $//')
    PIECES=$(printf '%s\n' "$clean" | grep -aoE "next token: +[0-9]+ '[^']*'" | head -16 | tr '\n' '|' | sed 's/ $//')
    N_IDS=$(printf '%s\n' "$IDS" | wc -w | tr -d ' ')
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true)
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true)
    [ "$rc" = 0 ] || pass=0
    [ "$N_IDS" = 16 ] || pass=0
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TMO}s"
        echo "  attest: count=$ATT  mock: count=$MOCK  faults: count=$FAULT  stop: count=$STOP  errors: count=$ERRH"
        echo "  n_ids: $N_IDS"
        echo "  ids: $IDS"
        echo "  pieces: $PIECES"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

run_cpu_ppl() { # <arm> <unaligned|aligned>
    local arm=$1 which=$2 model pass=1 log lf
    case "$which" in
        unaligned) model="$MODEL_UNALIGNED" ;;
        aligned)   model="$MODEL_ALIGNED" ;;
        *) echo "h1437: bad kind $which" >&2; exit 2 ;;
    esac
    log=$(log_path "$arm")
    lf="$OUT/h1437_${which}_cpu.logits"
    rm -f "$lf"
    check_tree llama-perplexity
    [ -f "$model" ] || { echo "h1437: model missing: $model" >&2; exit 1; }
    [ -f "$TREE/h1363_ppl_corpus.txt" ] || { echo "h1437: corpus missing" >&2; exit 1; }
    local cmdstr="./llama-perplexity -m $model -f h1363_ppl_corpus.txt -c 64 -b 1 --chunks 4 -ngl 0 -dev none -nkvo -lm mmap -nr --save-all-logits $lf -v"
    write_header "$log" "$arm" "$cmdstr" "${BASE_ENV[@]}"
    local out rc
    out=$(timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${BASE_ENV[@]}" \
          ./llama-perplexity -m "$model" -f "$TREE/h1363_ppl_corpus.txt" -c 64 -b 1 --chunks 4 \
          -ngl 0 -dev none -nkvo -lm mmap -nr --save-all-logits "$lf" -v </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    local clean PPL_LINE lsize lsha ATT FAULT STOP
    clean=$(printf '%s\n' "$out" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    PPL_LINE=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
    lsize=$(stat -c %s "$lf" 2>/dev/null || echo 0)
    lsha=$(sha256sum "$lf" 2>/dev/null | awk '{print $1}')
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    [ "$rc" = 0 ] || pass=0
    [ -n "$PPL_LINE" ] || pass=0
    [ "$lsize" -gt 0 ] || pass=0
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TMO}s"
        echo "  attest: count=$ATT  faults: count=$FAULT  stop: count=$STOP"
        echo "  ppl: ${PPL_LINE:-(missing)}"
        echo "  logits_file: $lf size=$lsize sha256=${lsha:-(none)}"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

run_bf16() { # <arm> <auto|r2|r6>
    local arm=$1 body=$2 log pass=1 extra=()
    log=$(log_path "$arm")
    check_tree test-gaudi-bf16-gemv-bodies
    case "$body" in
        auto) extra=() ;;
        r2)   extra=(GGML_GAUDI_BF16_GEMV_BODY=bf16a_r2) ;;
        r6)   extra=(GGML_GAUDI_BF16_GEMV_BODY=bf16a_r6) ;;
    esac
    local cmdstr="./test-gaudi-bf16-gemv-bodies --gtest_filter=GaudiBf16GemvBodies.{Cells,ExtraCells} ${extra[*]:-} (one process per test)"
    write_header "$log" "$arm" "$cmdstr" "${CEL_ENV[@]}" ${extra[@]+"${extra[@]}"}
    local out="" rc=0 t o orc
    for t in Cells ExtraCells; do
        o=$(timeout "$CTMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${CEL_ENV[@]}" ${extra[@]+"${extra[@]}"} \
            ./test-gaudi-bf16-gemv-bodies --gtest_filter="GaudiBf16GemvBodies.$t" </dev/null 2>&1); orc=$?
        printf '%s\n' "$o" >>"$log"
        out="${out}${o}
"
        [ "$orc" = 0 ] || rc=$orc
    done
    local CELLS LOADS FAULT STOP
    CELLS=$(printf '%s\n' "$out" | grep -a '\[H1422 CELL\]')
    LOADS=$(printf '%s\n' "$out" | grep -a '\[H1422 LOAD\]' | head -4)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    [ "$rc" = 0 ] || pass=0
    {
        echo "--- END $arm rc=$rc ---"
        echo "  faults: count=$FAULT  stop: count=$STOP"
        echo "  cells:"
        printf '%s\n' "$CELLS"
        echo "  loads:"
        printf '%s\n' "$LOADS"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

run_tbo() { # <arm> <params-regex>
    local arm=$1 pregex=$2 log pass=1
    log=$(log_path "$arm")
    check_tree test-backend-ops
    local cmdstr="./test-backend-ops test -b GAUDI0 -o MUL_MAT -p '$pregex'"
    write_header "$log" "$arm" "$cmdstr" "${CEL_ENV[@]}"
    local out rc
    out=$(timeout "$CTMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${CEL_ENV[@]}" \
          ./test-backend-ops test -b GAUDI0 -o MUL_MAT -p "$pregex" </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    local FAULT STOP
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    {
        echo "--- END $arm rc=$rc ---"
        echo "  faults: count=$FAULT  stop: count=$STOP"
        echo "  lines:"
        printf '%s\n' "$out" | grep -aE 'MUL_MAT|OK|FAIL|not supported|tests passed|tests failed|Backend' | tail -20
        echo "  log: $log"
    } | tee -a "$log"
}

run_dev_dlog() { # <arm> <unaligned|aligned> [extra env...]
    local arm=$1 which=$2; shift 2
    local model pass=1 log lf
    case "$which" in
        unaligned) model="$MODEL_UNALIGNED" ;;
        aligned)   model="$MODEL_ALIGNED" ;;
        *) echo "h1437: bad kind $which" >&2; exit 2 ;;
    esac
    log=$(log_path "$arm")
    lf="$OUT/h1437_dlog_${arm}.logits"
    rm -f "$lf"
    check_tree llama-perplexity
    [ -f "$model" ] || { echo "h1437: model missing: $model" >&2; exit 1; }
    local -a aenv=("${CEL_ENV[@]}" "$@")
    local cmdstr="./llama-perplexity -m $model -f $TREE/h1363_ppl_corpus.txt -c 64 -b 1 --chunks 4 -ngl 99 -nkvo -lm mmap --save-all-logits $lf -v [$*]"
    write_header "$log" "$arm" "$cmdstr" "${aenv[@]}"
    local out rc
    out=$(timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${aenv[@]}" \
          ./llama-perplexity -m "$model" -f "$TREE/h1363_ppl_corpus.txt" -c 64 -b 1 --chunks 4 \
          -ngl 99 -nkvo -lm mmap --save-all-logits "$lf" -v </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    local clean PPL_LINE lsize lsha ATT FAULT STOP
    clean=$(printf '%s\n' "$out" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    PPL_LINE=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
    lsize=$(stat -c %s "$lf" 2>/dev/null || echo 0)
    lsha=$(sha256sum "$lf" 2>/dev/null | awk '{print $1}')
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    [ "$rc" = 0 ] || pass=0
    [ -n "$PPL_LINE" ] || pass=0
    [ "$lsize" -gt 0 ] || pass=0
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TMO}s"
        echo "  attest: count=$ATT  faults: count=$FAULT  stop: count=$STOP"
        echo "  ppl: ${PPL_LINE:-(missing)}"
        echo "  logits_file: $lf size=$lsize sha256=${lsha:-(none)}"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

run_dev_text() { # <arm> <unaligned|aligned> <extra env...>
    local arm=$1 which=$2; shift 2
    local model pass=1 log
    case "$which" in
        unaligned) model="$MODEL_UNALIGNED" ;;
        aligned)   model="$MODEL_ALIGNED" ;;
        *) echo "h1437: bad kind $which" >&2; exit 2 ;;
    esac
    log=$(log_path "$arm")
    check_tree llama-cli
    [ -f "$model" ] || { echo "h1437: model missing: $model" >&2; exit 1; }
    local -a aenv=("${CEL_ENV[@]}" "$@")
    local cmdstr="./llama-cli -m $model -c 128 -p \"$P1\" -n 16 --temp 0 -ngl 99 -lm mmap -v   [$*]"
    write_header "$log" "$arm" "$cmdstr" "${aenv[@]}"
    local out rc
    out=$(timeout "${H1437_TEXT_TIMEOUT:-300}" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${aenv[@]}" \
          ./llama-cli -m "$model" -c 128 -p "$P1" -n 16 --temp 0 -ngl 99 -lm mmap -v </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    local clean IDS N_IDS ATT MOCK FAULT STOP ERRH
    clean=$(printf '%s\n' "$out" | sed 's/\x1b\[[0-9;]*m//g' | tr -d '\r')
    IDS=$(printf '%s\n' "$clean" | grep -aoE 'next token: +[0-9]+' | sed -E 's/.*: +//' | head -16 | tr '\n' ' ' | sed 's/ $//')
    N_IDS=$(printf '%s\n' "$IDS" | wc -w | tr -d ' ')
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true)
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true)
    [ "$rc" = 0 ] || pass=0
    [ "$N_IDS" = 16 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${TMO}s"
        echo "  attest: count=$ATT  mock: count=$MOCK  faults: count=$FAULT  stop: count=$STOP  errors: count=$ERRH"
        echo "  n_ids: $N_IDS"
        echo "  ids: $IDS"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

ARM="${1:-}"
[ -n "$ARM" ] || { echo "usage: h1437_diag.sh cpu_unaligned|cpu_aligned|cpu_ppl_unaligned|cpu_ppl_aligned|bf16_auto|bf16_r2|bf16_r6|q4_smoke|q4_bf16|dev_text_*" >&2; exit 2; }
case "$ARM" in
    cpu_unaligned) run_cpu "$ARM" unaligned ;;
    cpu_aligned)   run_cpu "$ARM" aligned ;;
    cpu_ppl_unaligned) run_cpu_ppl "$ARM" unaligned ;;
    cpu_ppl_aligned)   run_cpu_ppl "$ARM" aligned ;;
    bf16_auto)     run_bf16 "$ARM" auto ;;
    bf16_r2)       run_bf16 "$ARM" r2 ;;
    bf16_r6)       run_bf16 "$ARM" r6 ;;
    q4_smoke)      run_tbo "$ARM" 'type_a=q4_0,type_b=f32,m=16,n=1,k=256' ;;
    q4_bf16)       run_tbo "$ARM" 'type_a=bf16,type_b=f32,m=256,n=1,k=1024' ;;
    dev_text_unaligned)      run_dev_text "$ARM" unaligned ;;
    dev_text_aligned)        run_dev_text "$ARM" aligned ;;
    dev_text_r2_unaligned)   run_dev_text "$ARM" unaligned GGML_GAUDI_BF16_GEMV_BODY=bf16a_r2 ;;
    dev_text_r2_aligned)     run_dev_text "$ARM" aligned   GGML_GAUDI_BF16_GEMV_BODY=bf16a_r2 ;;
    dev_text_r6_unaligned)   run_dev_text "$ARM" unaligned GGML_GAUDI_BF16_GEMV_BODY=bf16a_r6 ;;
    dev_text_r6_aligned)     run_dev_text "$ARM" aligned   GGML_GAUDI_BF16_GEMV_BODY=bf16a_r6 ;;
    dev_text_nopc_unaligned) run_dev_text "$ARM" unaligned GGML_GAUDI_PASS_CACHE=0 ;;
    dev_text_nopc_aligned)   run_dev_text "$ARM" aligned   GGML_GAUDI_PASS_CACHE=0 ;;
    dev_text_nobatch_unaligned) run_dev_text "$ARM" unaligned GGML_GAUDI_BATCH=0 ;;
    dev_text_nobatch_aligned)   run_dev_text "$ARM" aligned   GGML_GAUDI_BATCH=0 ;;
    dev_text_parts1_unaligned)  run_dev_text "$ARM" unaligned GGML_GAUDI_DECODE_PARTS=1 ;;
    dev_text_parts1_aligned)    run_dev_text "$ARM" aligned   GGML_GAUDI_DECODE_PARTS=1 ;;
    dev_text_parts8_unaligned)  run_dev_text "$ARM" unaligned GGML_GAUDI_DECODE_PARTS=8 ;;
    dev_text_parts8_aligned)    run_dev_text "$ARM" aligned   GGML_GAUDI_DECODE_PARTS=8 ;;
    dev_text_cut0_unaligned)    run_dev_text "$ARM" unaligned GGML_GAUDI_BATCH_CUT_OPS=0 ;;
    dev_text_cut0_aligned)      run_dev_text "$ARM" aligned   GGML_GAUDI_BATCH_CUT_OPS=0 ;;
    dev_text_cextra_unaligned)  run_dev_text "$ARM" unaligned GGML_GAUDI_CLAIM_EXTRA=1 ;;
    dev_text_cextra_aligned)    run_dev_text "$ARM" aligned   GGML_GAUDI_CLAIM_EXTRA=1 ;;
    dev_text_mme0_unaligned)    run_dev_text "$ARM" unaligned GGML_GAUDI_MME_MUL_MAT=0 ;;
    dev_text_mme0_aligned)      run_dev_text "$ARM" aligned   GGML_GAUDI_MME_MUL_MAT=0 ;;
    dlog_r2_unaligned)          run_dev_dlog "$ARM" unaligned GGML_GAUDI_BF16_GEMV_BODY=bf16a_r2 ;;
    dlog_r2_aligned)            run_dev_dlog "$ARM" aligned   GGML_GAUDI_BF16_GEMV_BODY=bf16a_r2 ;;
    dlog_r6_unaligned)          run_dev_dlog "$ARM" unaligned GGML_GAUDI_BF16_GEMV_BODY=bf16a_r6 ;;
    dlog_r6_aligned)            run_dev_dlog "$ARM" aligned   GGML_GAUDI_BF16_GEMV_BODY=bf16a_r6 ;;
    *) echo "h1437: unknown arm $ARM" >&2; exit 2 ;;
esac
echo "[h1437 $ARM done @ rev=$REV]"
exit 0
