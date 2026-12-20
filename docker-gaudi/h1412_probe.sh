#!/bin/bash
# h1412 -- F8 MoE grouped-pass defect fix: single-case loops (the flaky F8
# MUL_MAT_ID cases), the no-env batteries, model bench/PPL on the full-F8 and
# Q4 fixtures, and the 1B dense regressions.
#
# Plan: agent-plans/llama.cpp/gaudi/plans/h1412-*.md (worker h1412)
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1412_probe.sh <arm> [...]
#
# ARMS
#   smoke
#   flaky_case <0|1|2|3|4> <iters> [tag] [envs ..]
#   battery_mmid [tag]                 no env: MUL_MAT_ID.* (1114/1114)
#   battery_mmid_explicit [tag]        GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1
#   battery_addid [tag]                no env: ADD_ID.* (73/73)
#   battery_dense_flagless [tag]       no env: MUL_MAT (808/808)
#   battery_dense_f8 [tag]             no env: MUL_MAT -p type_a=f8_e4m3 (36/36)
#   bench_q4ref [tag]                  llama-bench Qwen4 Q4, no knob env (-lm dio)
#   bench_fullf8 [tag]                 llama-bench full-F8, WEIGHT_ON_DEVICE=1, no
#                                      FP8/MUL_MAT_ID env (-lm mmap)
#   ppl_fullf8 [chunks ctx tag]        llama-perplexity full-F8 8x64, no FP8/
#                                      MUL_MAT_ID env (WEIGHT_ON_DEVICE=1, -lm mmap)
#   bench_small [tag]                  1B Q8_0 + Q4_K_M pp32/tg16, no env
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1412: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1412"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
ERR_RE='Compute error|op not supported|host map failed'
MD5_FILES="./test-backend-ops ./libggml-gaudi.so ./llama-cli ./llama-bench ./llama-perplexity"
BAT_TIMEOUT="${H1412_BAT_TIMEOUT:-3600}"
MODEL_TIMEOUT="${H1412_MODEL_TIMEOUT:-5400}"
F_FULLF8="${H1412_FULLF8:-/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf}"
F_MIXED="${H1412_MIXED:-/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf}"
CPU_LOGITS_MIXED="${H1412_CPU_LOGITS_MIXED:-/mnt/run_logs/gaudi/h1405/h1405_ppl_q4f8_cpu.logits}"
M_Q4="${H1412_Q4:-models/Qwen4-35B-A3B-q4.gguf}"
M_1B_Q8="${H1412_1B_Q8:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf}"
M_1B_Q4KM="${H1412_1B_Q4KM:-models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf}"
CORPUS="${H1412_CORPUS:-/mnt/build_gaudi/h1363_ppl_corpus.txt}"
CPU_LOGITS="${H1412_CPU_LOGITS:-/mnt/run_logs/gaudi/h1409/h1409_ppl_fullf8_cpu.logits}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1412: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for b in ./test-backend-ops ./llama-cli ./llama-bench ./llama-perplexity; do
    [ -x "$b" ] || { echo "h1412: missing executable $b in /mnt/build_gaudi" >&2; exit 1; }
done

scan_log() {
    local log=$1
    FAULT=0; grep -aqE "$FAULT_RE" "$log" && FAULT=1
    MOCK=0;  grep -aq 'MOCK launcher' "$log" && MOCK=1
    ERRHIT=0; grep -aqE "$ERR_RE" "$log" && ERRHIT=1
}

hdr() {
    local log=$1 tag=$2
    {
        echo "=== h1412 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
}

run_battery() {
    local name=$1 tag=$2 envs=$3 flt=$4 pflt=${5:-}
    local log="$OUT/h1412_${name}_${tag}.${REV}.log"
    local cmd="./test-backend-ops test -b GAUDI0 -o '$flt'"
    [ -n "$pflt" ] && cmd="$cmd -p '$pflt'"
    {
        echo "=== h1412 $name $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "cmd: $cmd"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs"
        echo "--- BEGIN $name $tag ---"
    } >"$log" 2>&1
    local p_args=()
    [ -n "$pflt" ] && p_args=(-p "$pflt")
    timeout "$BAT_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./test-backend-ops test -b GAUDI0 -o "$flt" "${p_args[@]}" </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean summary_line ok_n fail_n notsup_n pair t1 t2
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    summary_line=$(printf '%s\n' "$clean" | grep -aE '[0-9]+/[0-9]+ tests passed' | tail -1)
    ok_n=$(printf '%s\n' "$clean" | grep -acE '\): OK$' || true)
    fail_n=$(printf '%s\n' "$clean" | grep -acE '\): .*FAIL$' || true)
    notsup_n=$(printf '%s\n' "$clean" | grep -ac 'not supported' || true)
    local ns_txt="$OUT/h1412_notsup_${name}_${tag}.${REV}.txt" fl_txt="$OUT/h1412_fail_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a 'not supported' >"$ns_txt" 2>/dev/null || true
    printf '%s\n' "$clean" | grep -aE '\): .*FAIL$' >"$fl_txt" 2>/dev/null || true
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fail_n" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRHIT" = 0 ] || pass=0
    pair=$(printf '%s\n' "$summary_line" | grep -aoE '[0-9]+/[0-9]+ tests passed' | tail -1)
    t1="${pair%%/*}"; t2="${pair#*/}"; t2="${t2%% *}"
    if [ -z "$t1" ] || [ "$t1" != "$t2" ] || [ "${t1:-0}" -le 0 ] 2>/dev/null; then pass=0; fi
    {
        echo "--- END $name $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${BAT_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$MOCK" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  summary: ${summary_line:-(none)} (ok_lines=$ok_n fail_lines=$fail_n not_supported=$notsup_n)"
        echo "  fp8 lines: $(grep -ac 'fp8 claim ENGAGED\|fp8 ENGAGED\|fp8 GEMV ENGAGED\|fp8 MOE' "$log" || true) planes=$(grep -ac 'fp8 plane' "$log" || true) moe_engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true)"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        [ "$ERRHIT" = 1 ] && echo "  !! error regex hit (Compute error|op not supported|host map failed)"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BAT_PASS=$pass
    return 0
}

bench_model() {
    local model=$1 ftag=$2 p=$3 n=$4 lm=$5 tag=${6:-}
    if [ "$#" -ge 6 ]; then shift 6; else shift 5; fi
    local envs="$*"
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    [ -n "$tag" ] && tag="_$tag"
    local log="$OUT/h1412_bench_${ftag}${tag}.${REV}.log"
    hdr "$log" "bench $ftag pp$p tg$n lm=$lm"
    echo "cmd: ./llama-bench -m $model -p $p -n $n -r 3 -ngl 99 -nkvo 1 -lm $lm -v" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-bench -m "$model" -p "$p" -n "$n" -r 3 -ngl 99 -nkvo 1 -lm "$lm" -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean rows pass=1
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    rows=$(printf '%s\n' "$clean" | grep -aE "pp$p|tg$n" | tail -6)
    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRHIT" = 0 ] || pass=0
    grep -aq "pp$p" <<<"$rows" || pass=0
    grep -aq "tg$n" <<<"$rows" || pass=0
    grep -aqE 'error loading model|failed to load model' "$log" && pass=0
    {
        echo "--- END bench $ftag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${MODEL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        printf '%s\n' "$rows" | sed 's/^/  /'
        echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_planes=$(grep -ac 'fp8 plane' "$log" || true) fp8_moe_mme=$(grep -ac 'fp8 MOE ENGAGED' "$log" || true) fp8_moe_gemv=$(grep -ac 'fp8 MOE GEMV ENGAGED' "$log" || true)"
        printf '%s\n' "$clean" | grep -aE 'model buffer size|L10 pass cache FINAL|L10 census|L10 multicache' | tail -6 | sed 's/^/  /'
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        [ "$ERRHIT" = 1 ] && echo "  !! error regex hit (Compute error|op not supported|host map failed)"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    MODEL_PASS=$pass
    return 0
}

summarize_ppl() {
    local log=$1 clean
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    echo "  ppl: $(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL|^ *Final estimate' | tail -1)"
    printf '%s\n' "$clean" | grep -aE '^Mean PPL\(Q\)|^Mean PPL\(base\)|^Mean    KLD|^Mean PPL\(Q\)/PPL\(base\)|^Same top p|^RMS .p|^Median|\[[0-9]+\][0-9]' | sed 's/^/  /'
}

arm_ppl_fullf8() {
    local chunks=${1:-8} ctx=${2:-64} tag=${3:-}
    if [ "$#" -ge 3 ]; then shift 3; else shift $#; fi
    local extra="$*"
    local model=$F_FULLF8
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    [ -s "$CORPUS" ] || { echo "missing corpus $CORPUS"; exit 2; }
    [ -s "$CPU_LOGITS" ] || { echo "missing CPU logits $CPU_LOGITS"; exit 2; }
    [ -n "$tag" ] && tag="_$tag"
    local log="$OUT/h1412_ppl_fullf8_default${tag}.${REV}.log"
    local envs="GGML_GAUDI_WEIGHT_ON_DEVICE=1 $extra"
    hdr "$log" "ppl_fullf8 default $chunks $ctx mmap"
    echo "cmd: ./llama-perplexity -m $model -f $CORPUS -c $ctx -b $ctx --chunks $chunks -ngl 99 -nkvo -lm mmap --kl-divergence --kl-divergence-base $CPU_LOGITS -v" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-perplexity -m "$model" -f "$CORPUS" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 99 -nkvo -lm mmap \
        --kl-divergence --kl-divergence-base "$CPU_LOGITS" -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ppl pass=1
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ppl=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL|^ *Final estimate' | tail -1)
    [ -n "$ppl" ] || ppl=$(printf '%s\n' "$clean" | grep -aE '^ *Mean PPL\(Q\)' | tail -1)
    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRHIT" = 0 ] || pass=0
    [ -n "$ppl" ] || pass=0
    grep -aq 'Mean PPL(Q)/PPL(base)' "$log" || pass=0
    grep -aqE 'error loading model|failed to load model' "$log" && pass=0
    printf '%s\n' "$clean" | grep -aE '^Mean PPL|^Mean    KLD|Final estimate' | grep -aqiE 'nan|inf' && pass=0
    {
        echo "--- END ppl_fullf8 default rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${MODEL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        summarize_ppl "$log"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        [ "$ERRHIT" = 1 ] && echo "  !! error regex hit (Compute error|op not supported|host map failed)"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    MODEL_PASS=$pass
    return 0
}

arm_ppl_mixed() {
    local chunks=${1:-8} ctx=${2:-64} tag=${3:-}
    local model=$F_MIXED
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    [ -s "$CORPUS" ] || { echo "missing corpus $CORPUS"; exit 2; }
    [ -s "$CPU_LOGITS_MIXED" ] || { echo "missing CPU logits $CPU_LOGITS_MIXED"; exit 2; }
    [ -n "$tag" ] && tag="_$tag"
    local log="$OUT/h1412_ppl_qwen4_mixed_default${tag}.${REV}.log"
    local envs="GGML_GAUDI_WEIGHT_ON_DEVICE=1"
    hdr "$log" "ppl_qwen4_mixed default $chunks $ctx mmap"
    echo "cmd: ./llama-perplexity -m $model -f $CORPUS -c $ctx -b $ctx --chunks $chunks -ngl 99 -nkvo -lm mmap --kl-divergence --kl-divergence-base $CPU_LOGITS_MIXED -v" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-perplexity -m "$model" -f "$CORPUS" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 99 -nkvo -lm mmap \
        --kl-divergence --kl-divergence-base "$CPU_LOGITS_MIXED" -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ppl pass=1
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ppl=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL|^ *Final estimate' | tail -1)
    [ -n "$ppl" ] || ppl=$(printf '%s\n' "$clean" | grep -aE '^ *Mean PPL\(Q\)' | tail -1)
    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRHIT" = 0 ] || pass=0
    [ -n "$ppl" ] || pass=0
    grep -aq 'Mean PPL(Q)/PPL(base)' "$log" || pass=0
    grep -aqE 'error loading model|failed to load model' "$log" && pass=0
    printf '%s\n' "$clean" | grep -aE '^Mean PPL|^Mean    KLD|Final estimate' | grep -aqiE 'nan|inf' && pass=0
    {
        echo "--- END ppl_qwen4_mixed default rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${MODEL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        summarize_ppl "$log"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        [ "$ERRHIT" = 1 ] && echo "  !! error regex hit (Compute error|op not supported|host map failed)"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    MODEL_PASS=$pass
    return 0
}

arm_flaky_case() {
    local which=$1 iters=$2
    shift 2
    local tag=""
    if [ "$#" -gt 0 ] && [[ "$1" != *=* ]]; then tag="_$1"; shift; fi
    local envs="$*"
    local case_s
    case "$which" in
        0) case_s='MUL_MAT_ID(type_a=f8_e4m3,type_b=f32,n_mats=4,n_used=4,b=0,m=72,n=16,k=2304,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)' ;;
        1) case_s='MUL_MAT_ID(type_a=f8_e4m3,type_b=f32,n_mats=4,n_used=4,b=0,m=72,n=16,k=2304,m_v=80,ids_offset=0,skip=0,scale_gran=2,scale_view=0)' ;;
        2) case_s='MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=4,n_used=4,b=0,m=512,n=17,k=256,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)' ;;
        3) case_s='MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=4,n_used=4,b=0,m=512,n=17,k=256,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)' ;;
        4) case_s='MUL_MAT_ID(type_a=f32,type_b=f32,n_mats=4,n_used=4,b=0,m=512,n=17,k=256,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)' ;;
        5) case_s='MUL_MAT_ID(type_a=f8_e4m3,type_b=f32,n_mats=4,n_used=1,b=0,m=512,n=17,k=256,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)' ;;
        *) echo "flaky_case: bad case $which (want 0..5)" >&2; return 1 ;;
    esac
    local log="$OUT/h1412_flaky_case${which}${tag}_${iters}iters.${REV}.log"
    local nok=0 nfail=0
    {
        echo "=== h1412 flaky_case $which envs='$envs' iters=$iters @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs"
        echo "case: $case_s"
    } >"$log"
    local i
    local attest="" faults=0 mocks=0
    for i in $(seq 1 "$iters"); do
        local outf="$OUT/h1412_flaky_case${which}_iter${i}.${REV}.txt"
        timeout 300 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./test-backend-ops test -b GAUDI0 -o "$case_s" </dev/null >"$outf" 2>&1
        local rc=$?
        local clean
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$outf" | tr -d '\r')
        [ -n "$attest" ] || attest=$(printf '%s\n' "$clean" | grep -am1 'hlthunk launcher: card' || true)
        printf '%s\n' "$clean" | grep -aqE "$FAULT_RE" && faults=$((faults+1))
        printf '%s\n' "$clean" | grep -aq 'MOCK launcher' && mocks=$((mocks+1))
        if [ "$rc" = 0 ] && ! printf '%s\n' "$clean" | grep -aqE 'ERR =|NaN at| FAIL$|: FAIL'; then
            nok=$((nok+1))
            echo "  iter $i: PASS" >>"$log"
            [ "${H1412_KEEP_ITER:-0}" = 1 ] || rm -f "$outf"
        else
            nfail=$((nfail+1))
            echo "  iter $i: FAIL rc=$rc :: $(printf '%s\n' "$clean" | grep -aE 'ERR =|NaN at| FAIL$|: FAIL|not supported|no test case ran' | tail -2 | tr '\n' ' ')" >>"$log"
        fi
    done
    [ -n "$attest" ] || attest="NO ATTESTATION LINE in any iteration"
    echo "  attest: $attest" >>"$log"
    echo "  faults=$faults mock=$mocks" >>"$log"
    echo "flaky_case $which: iters=$iters pass=$nok fail=$nfail faults=$faults mock=$mocks" | tee -a "$log"
    [ "$nfail" = 0 ] && [ "$faults" = 0 ] && [ "$mocks" = 0 ]
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke)
        log="$OUT/h1412_smoke.${REV}.log"
        hdr "$log" "smoke"
        {
            for f in kernels/get_rows_f32_gaudi2.o kernels/set_rows_f32_gaudi2.o kernels/fp8_amax_f32_gaudi2.o \
                     kernels/fp8_quant_f32_gaudi2.o kernels/fp8_quant_dyn_f32_gaudi2.o kernels/fp8_epilogue_f32_gaudi2.o \
                     kernels/gemv_f8_e4m3_lanes_gaudi2.o kernels/gemv_q4_0_lanes_tok_zw4_gaudi2.o \
                     kernels/gemv_f16a_gaudi2.o; do
                [ -f "$f" ] && echo "  ELF $(basename $f) $(stat -c %s $f) B" || echo "  !! ELF MISSING $f"
            done
            ls -l "$F_FULLF8" "$M_Q4" "$M_1B_Q8" "$M_1B_Q4KM" "$CORPUS" "$CPU_LOGITS" 2>&1 | sed 's/^/  /'
            echo "--- END smoke ---"
        } | tee -a "$log" ;;
    flaky_case)
        arm_flaky_case "$@" || exit 1 ;;
    battery_mmid)
        tag=${1:-default}
        run_battery mmid "$tag" "" 'MUL_MAT_ID.*'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_mmid_explicit)
        tag=${1:-explicit}
        run_battery mmid "$tag" "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1" 'MUL_MAT_ID.*'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_addid)
        tag=${1:-default}
        run_battery addid "$tag" "" 'ADD_ID.*'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_dense_flagless)
        tag=${1:-default}
        run_battery dense_flagless "$tag" "" 'MUL_MAT'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_dense_f8)
        tag=${1:-default}
        run_battery dense_f8 "$tag" "" 'MUL_MAT' 'type_a=f8_e4m3'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    bench_q4ref)
        tag=${1:-}
        bench_model "$M_Q4" qwen4_q4ref 512 128 dio "$tag" ;;
    bench_fullf8)
        tag=${1:-}
        bench_model "$F_FULLF8" qwen4_fullf8 512 128 mmap "$tag" GGML_GAUDI_WEIGHT_ON_DEVICE=1 ;;
    bench_qwen4_mixed)
        tag=${1:-}
        bench_model "$F_MIXED" qwen4_mixed 512 128 mmap "$tag" GGML_GAUDI_WEIGHT_ON_DEVICE=1 ;;
    ppl_qwen4_mixed)
        chunks=${1:-8}; ctx=${2:-64}; tag=${3:-}
        arm_ppl_mixed "$chunks" "$ctx" "$tag" ;;
    ppl_fullf8)
        chunks=${1:-8}; ctx=${2:-64}; tag=${3:-}
        if [ "$#" -ge 3 ]; then shift 3; else shift $#; fi
        arm_ppl_fullf8 "$chunks" "$ctx" "$tag" "$@" ;;
    bench_small)
        tag=${1:-}
        if [ "$#" -ge 1 ]; then shift; fi
        extra="$*"
        bench_model "$M_1B_Q8" 1b_q8_0 32 16 dio "$tag" $extra
        p1=$MODEL_PASS
        bench_model "$M_1B_Q4KM" 1b_q4_k_m 32 16 dio "$tag" $extra
        p2=$MODEL_PASS
        {
            echo "=== h1412 bench_small summary @ rev=$REV tag=$tag envs=$extra ==="
            echo "q8_0_gate=$([ "$p1" = 1 ] && echo PASS || echo FAIL) q4_k_m_gate=$([ "$p2" = 1 ] && echo PASS || echo FAIL)"
        } | tee -a "$OUT/h1412_bench_small.${REV}.txt"
        [ "$p1" = 1 ] && [ "$p2" = 1 ] || exit 1 ;;
    *)
        echo "usage: h1412_probe.sh smoke | flaky_case <0..5> <iters> [tag] [K=V..] | battery_mmid [tag] | battery_mmid_explicit [tag] | battery_addid [tag] | battery_dense_flagless [tag] | battery_dense_f8 [tag] | bench_q4ref [tag] | bench_fullf8 [tag] | ppl_fullf8 [chunks ctx tag] | bench_small [tag]" >&2
        exit 2 ;;
esac
exit 0
