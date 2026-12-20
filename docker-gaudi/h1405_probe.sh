#!/bin/bash
# h1405 -- FP8 E4M3 end-to-end on a model: F8 fixture gates (load/memory,
# PPL, llama-bench), 1B dense F8 gate, regressions.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1405-gaudi2-fp8-model-level-handover.md
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1405_probe.sh <arm> [...]
#
# Fixtures live outside build_gaudi/ on the card host:
#   ~/gaudi-device/fixtures_h1405/  -> mounted /mnt/fixtures_h1405:rx
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1405: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1405"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./test-backend-ops ./libggml-gaudi.so ./llama-cli ./llama-bench ./llama-perplexity"
CX_TIMEOUT="${H1405_CELL_TIMEOUT:-900}"
BAT_TIMEOUT="${H1405_BAT_TIMEOUT:-3600}"
MODEL_TIMEOUT="${H1405_MODEL_TIMEOUT:-3600}"
FIX_DIR=/mnt/fixtures_h1405
F_1B_F8="${H1405_1B_F8:-$FIX_DIR/h1405_1b_q8_f8_dense_pc.gguf}"
F_Q4_F8="${H1405_Q4_F8:-$FIX_DIR/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf}"
M_Q4=models/Qwen4-35B-A3B-q4.gguf
M_1B_Q8=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
M_1B_Q4KM=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M_1B_Q40=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_0.gguf
CORPUS=/mnt/build_gaudi/h1363_ppl_corpus.txt

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1405: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for b in ./test-backend-ops ./llama-cli ./llama-bench ./llama-perplexity; do
    [ -x "$b" ] || { echo "h1405: missing executable $b in /mnt/build_gaudi" >&2; exit 1; }
done

scan_log() {
    local log=$1
    FAULT=0; grep -aqE "$FAULT_RE" "$log" && FAULT=1
    MOCK=0; grep -aq 'MOCK launcher' "$log" && MOCK=1
}

hdr() {
    local log=$1 tag=$2
    {
        echo "=== h1405 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
}

# run_battery <name> <tag> <envs> <opfilter> [paramfilter]
run_battery() {
    local name=$1 tag=$2 envs=$3 flt=$4 pflt=${5:-}
    local log="$OUT/h1405_${name}_${tag}.${REV}.log"
    local cmd="./test-backend-ops test -b GAUDI0 -o '$flt'"
    [ -n "$pflt" ] && cmd="$cmd -p '$pflt'"
    {
        echo "=== h1405 $name $tag @ rev=$REV $(date -u +%FT%TZ) ==="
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
    local ns_txt="$OUT/h1405_notsup_${name}_${tag}.${REV}.txt" fl_txt="$OUT/h1405_fail_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a 'not supported' >"$ns_txt" 2>/dev/null || true
    printf '%s\n' "$clean" | grep -aE '\): .*FAIL$' >"$fl_txt" 2>/dev/null || true
    local errs_txt="$OUT/h1405_errdbg_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a '^\[ERRDBG\]' >"$errs_txt" 2>/dev/null || true
    local n_err max_err n_over_5e3
    n_err=$(wc -l <"$errs_txt" | tr -d ' ')
    max_err=$(awk '{if ($2+0 > m) m=$2+0} END {if (m == "") print "NA"; else printf "%.3e", m}' "$errs_txt")
    n_over_5e3=$(awk '{if ($2+0 > 5e-3) n++} END {print n+0}' "$errs_txt")
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fail_n" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    pair=$(printf '%s\n' "$summary_line" | grep -aoE '[0-9]+/[0-9]+ tests passed' | tail -1)
    t1="${pair%%/*}"; t2="${pair#*/}"; t2="${t2%% *}"
    if [ -z "$t1" ] || [ "$t1" != "$t2" ] || [ "${t1:-0}" -le 0 ] 2>/dev/null; then pass=0; fi
    {
        echo "--- END $name $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${BAT_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$MOCK" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  summary: ${summary_line:-(none)} (ok_lines=$ok_n fail_lines=$fail_n not_supported=$notsup_n)"
        echo "  ERRDBG lines=$n_err max_nmse=$max_err over_5e-3=$n_over_5e3 (file $errs_txt)"
        echo "  fp8 lines: $(grep -ac 'fp8 claim ENGAGED\|fp8 ENGAGED\|fp8 GEMV ENGAGED\|fp8 MOE' "$log" || true) planes=$(grep -ac 'fp8 plane' "$log" || true)"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BAT_PASS=$pass
    return 0
}

# summarize_ppl <log> : prints the PPL/KLD/L10/memory summary block
summarize_ppl() {
    local log=$1 clean
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    echo "  ppl: $(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)"
    printf '%s\n' "$clean" | grep -aE '^Mean PPL\(Q\)|^Mean PPL\(base\)|^Mean    KLD|^Mean PPL\(Q\)/PPL\(base\)|^Same top p|^RMS .p|^Median|\[[0-9]+\][0-9]' | sed 's/^/  /'
    echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_planes=$(grep -ac 'fp8 plane' "$log" || true) fp8_gemv=$(grep -ac 'fp8 .*GEMV ENGAGED\|fp8 MOE GEMV ENGAGED' "$log" || true) fp8_mme=$(grep -ac 'fp8 .*ENGAGED' "$log" || true) f16_copies=$(grep -ac 'f16 copy .* built for' "$log" || true)"
    printf '%s\n' "$clean" | grep -aE 'load_tensors:.*model buffer size|memory breakdown|GAUDI0 \(HL225\)|load time =|prompt eval time|eval time =' | tail -10 | sed 's/^/  /'
    printf '%s\n' "$clean" | grep -aE 'L10 census|L10 pass cache FINAL|L10 multicache|scal list cache FINAL' | tail -6 | sed 's/^/  /'
    printf '%s\n' "$clean" | grep -aiE 'error|failed|abort|nan|inf ' | grep -av 'error_msg\|no errors\|set_abort_callback\|tokens per second' | head -6 | sed 's/^/  ! /'
}

# ppl_cpu <model> <fixture_tag> <chunks> <ctx> <lm> [tag]
ppl_cpu() {
    local model=$1 ftag=$2 chunks=$3 ctx=$4 lm=$5 tag=${6:-}
    [ -n "$tag" ] && tag="_$tag"
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    local log="$OUT/h1405_ppl_${ftag}_cpu${tag}.${REV}.log"
    local lp="$OUT/h1405_ppl_${ftag}_cpu${tag}.logits"
    hdr "$log" "ppl_cpu $ftag $chunks $ctx $lm"
    echo "cmd: ./llama-perplexity -m $model -f $CORPUS -c $ctx -b $ctx --chunks $chunks -ngl 0 -dev none -lm $lm --save-all-logits $lp -v" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_LAUNCH=hlthunk \
        ./llama-perplexity -m "$model" -f "$CORPUS" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 0 -dev none -lm "$lm" \
        --save-all-logits "$lp" -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ppl pass=1
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ppl=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
    [ "$rc" = 0 ] || pass=0; [ -n "$ppl" ] || pass=0; [ -s "$lp" ] || pass=0
    [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
    printf '%s\n' "$ppl" | grep -aqiE 'nan|inf' && pass=0
    {
        echo "--- END ppl_cpu $ftag rc=$rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        summarize_ppl "$log"
        echo "  logits: $lp ($(stat -c %s "$lp" 2>/dev/null || echo 0) B)"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    GATE_PASS=$pass
    return 0
}

# ppl_gaudi <model> <fixture_tag> <on|off|cpuonly> <chunks> <ctx> <lm> <kvopt> [tag] [K=V..]
ppl_gaudi() {
    local model=$1 ftag=$2 arm=$3 chunks=$4 ctx=$5 lm=$6 kvopt=$7 tag=${8:-}
    if [ "$#" -ge 8 ]; then shift 8; else shift 7; fi
    local extra="$*" envs="GGML_GAUDI_CLAIM_TRACE=1"
    case "$arm" in
        on)  envs="GGML_GAUDI_FP8=1 $envs" ;;
        off) envs="GGML_GAUDI_FP8=0 $envs" ;;
        flagless) ;;
    esac
    case "$ftag" in q4f8*) envs="$envs GGML_GAUDI_MUL_MAT_ID=1" ;; esac
    envs="$envs $extra"
    [ -n "$tag" ] && tag="_$tag"
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    local log="$OUT/h1405_ppl_${ftag}_gaudi_${arm}${tag}.${REV}.log"
    local lp="$OUT/h1405_ppl_${ftag}_cpu${tag}.logits"
    [ -s "$lp" ] || lp="$OUT/h1405_ppl_${ftag}_cpu.logits"
    local kld_args=""
    [ -s "$lp" ] && kld_args="--kl-divergence --kl-divergence-base $lp"
    local kv=""
    [ "$kvopt" = nkvo ] && kv="-nkvo"
    hdr "$log" "ppl_gaudi $ftag $arm $chunks $ctx $lm $kv"
    echo "cmd: ./llama-perplexity -m $model -f $CORPUS -c $ctx -b $ctx --chunks $chunks -ngl 99 $kv -lm $lm $kld_args -v" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-perplexity -m "$model" -f "$CORPUS" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 99 $kv -lm "$lm" \
        $kld_args -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ppl pass=1
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ppl=$(printf '%s\n' "$clean" | grep -aE '^ *Final estimate: PPL' | tail -1)
    [ -z "$ppl" ] && ppl=$(printf '%s\n' "$clean" | grep -aE '^Mean PPL\(Q\) ' | tail -1)
    [ "$rc" = 0 ] || pass=0; [ -n "$ppl" ] || pass=0
    [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
    grep -aqE 'Compute error|op not supported|error loading model|failed to load model' "$log" && pass=0
    printf '%s\n' "$clean" | grep -aE '^Mean PPL|^Mean    KLD|^Final estimate' | grep -aqiE 'nan|inf' && pass=0
    {
        echo "--- END ppl_gaudi $ftag $arm rc=$rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        summarize_ppl "$log"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    GATE_PASS=$pass
    return 0
}

# bench_model <model> <ftag> <arm> <p> <n> <kvopt> <ngl_override> [tag] [K=V..]
bench_model() {
    local model=$1 ftag=$2 arm=$3 p=$4 n=$5 kvopt=$6 ngl=$7 tag=${8:-}
    if [ "$#" -ge 8 ]; then shift 8; else shift 7; fi
    local extra="$*" envs="GGML_GAUDI_CLAIM_TRACE=1" devopt="" lm="dio"
    case "$arm" in
        on)  envs="GGML_GAUDI_FP8=1 GGML_GAUDI_MUL_MAT_ID=1 $envs" ;;
        off) envs="GGML_GAUDI_FP8=0 GGML_GAUDI_MUL_MAT_ID=1 $envs" ;;
        cpu) envs=""; devopt="-dev none"; lm="mmap" ;;
        flagless) envs="" ;;
    esac
    envs="$envs $extra"
    [ -n "$tag" ] && tag="_$tag"
    case "$tag" in *mmap*) lm="mmap" ;; esac
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    local log="$OUT/h1405_bench_${ftag}_${arm}${tag}.${REV}.log"
    local kv=""
    [ "$kvopt" = nkvo ] && kv="-nkvo 1"
    hdr "$log" "bench $ftag $arm pp$p tg$n $lm $kv"
    echo "cmd: ./llama-bench -m $model -p $p -n $n -r 3 -ngl $ngl $devopt $kv -lm $lm -v" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-bench -m "$model" -p "$p" -n "$n" -r 3 -ngl "$ngl" $devopt $kv -lm "$lm" -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean rows pass=1
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    rows=$(printf '%s\n' "$clean" | grep -aE "pp$p|tg$n" | tail -6)
    [ "$rc" = 0 ] || pass=0; [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
    grep -aq "pp$p" <<<"$rows" || pass=0
    grep -aqE 'Compute error|op not supported|error loading model|failed to load model' "$log" && pass=0
    {
        echo "--- END bench $ftag $arm rc=$rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        printf '%s\n' "$rows" | sed 's/^/  /'
        echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_planes=$(grep -ac 'fp8 plane' "$log" || true)"
        printf '%s\n' "$clean" | grep -aE 'model buffer size|L10 pass cache FINAL|L10 census' | tail -5 | sed 's/^/  /'
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    GATE_PASS=$pass
    return 0
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke)
        log="$OUT/h1405_smoke.${REV}.log"
        hdr "$log" "smoke"
        {
            for s in 'fp8 plane' 'NATIVE_FP8' 'moe-id: MUL_MAT_ID' 'fp8 MOE ENGAGED' 'fp8 GEMV ENGAGED'; do
                if grep -aq "$s" ./libggml-gaudi.so 2>/dev/null; then echo "  string present: $s"; else echo "  !! string MISSING: $s"; fi
            done
            echo "  fixtures:"
            ls -l "$F_1B_F8" "$F_Q4_F8" 2>&1 | sed 's/^/    /'
            echo "--- END smoke ---"
        } | tee -a "$log" ;;
    battery_dense_flagless)
        run_battery dense_flagless flagless "GGML_GAUDI_FP8=0" 'MUL_MAT'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_dense_f8)
        run_battery dense_f8 fp8_on "GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT' 'type_a=f8_e4m3'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_mmid)
        run_battery mmid fp8_on "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT_ID.*'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_addid)
        run_battery addid fp8_off "GGML_GAUDI_MUL_MAT_ID=1" 'ADD_ID'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    # ---- 1B dense F8 fixture ----------------------------------------------
    ppl_cpu_1b)
        chunks=${1:-4}; ctx=${2:-128}; lm=${3:-dio}; tag=${4:-}
        ppl_cpu "$F_1B_F8" 1b_f8 "$chunks" "$ctx" "$lm" "$tag" ;;
    ppl_gaudi_1b)
        arm=${1:-on}; chunks=${2:-4}; ctx=${3:-128}; lm=${4:-dio}; tag=${5:-}
        if [ "$#" -ge 5 ]; then shift 5; else shift 4; fi
        ppl_gaudi "$F_1B_F8" 1b_f8 "$arm" "$chunks" "$ctx" "$lm" kv "$tag" "$@" ;;
    bench_1b_f8)
        arm=${1:-on}; p=${2:-512}; n=${3:-128}; tag=${4:-}
        if [ "$#" -ge 4 ]; then shift 4; else shift 3; fi
        ngl=99; [ "$arm" = cpu ] && ngl=0
        bench_model "$F_1B_F8" 1b_f8 "$arm" "$p" "$n" kv "$ngl" "$tag" "$@" ;;
    ref_ppl_1b)
        which=${1:-Q8_0}; arm=${2:-gaudi}; chunks=${3:-4}; ctx=${4:-128}; tag=${5:-}
        if [ "$#" -ge 5 ]; then shift 5; else shift 4; fi
        m="$M_1B_Q8"; [ "$which" = Q4_K_M ] && m="$M_1B_Q4KM"; [ "$which" = Q4_0 ] && m="$M_1B_Q40"
        if [ "$arm" = cpu ]; then ppl_cpu "$m" "1b_${which}" "$chunks" "$ctx" dio "$tag"
        else ppl_gaudi "$m" "1b_${which}" flagless "$chunks" "$ctx" dio kv "$tag" "$@"; fi ;;
    ref_bench_1b)
        which=${1:-Q8_0}; arm=${2:-gaudi}; p=${3:-32}; n=${4:-16}; tag=${5:-}
        m="$M_1B_Q8"; [ "$which" = Q4_K_M ] && m="$M_1B_Q4KM"
        ngl=99; [ "$arm" = cpu ] && ngl=0
        bench_model "$m" "1b_${which}" "$( [ "$arm" = cpu ] && echo cpu || echo flagless )" "$p" "$n" nkvo "$ngl" "$tag" ;;
    # ---- Qwen4-35B-A3B partial-F8 MoE fixture -----------------------------
    load_q4f8)
        arm=${1:-on}; tag=${2:-}
        if [ "$#" -ge 2 ]; then shift 2; else shift 1; fi
        extra="$*"
        [ -n "$tag" ] && tag="_$tag"
        [ -f "$F_Q4_F8" ] || { echo "missing fixture $F_Q4_F8"; exit 2; }
        envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_GAUDI_FP8=1 $extra"
        [ "$arm" = off ] && envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_GAUDI_FP8=0 $extra"
        log="$OUT/h1405_qwen4_f8_load_${arm}${tag}.${REV}.log"
        hdr "$log" "qwen4_f8_load $arm"
        echo "cmd: ./llama-cli -m $F_Q4_F8 -c 128 -p 'Once upon a time' -n 2 --ignore-eos -ngl 99 -nkvo --temp 0 -lm mmap -v" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./llama-cli -m "$F_Q4_F8" -c 128 -p "Once upon a time" -n 2 --ignore-eos -ngl 99 -nkvo \
            --temp 0 -lm mmap -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        grep -aqE 'Compute error|op not supported|error loading model|failed to load model' "$log" && rc=99
        {
            echo "--- END qwen4_f8_load $arm rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            printf '%s\n' "$clean" | grep -aE 'load_tensors:.*model buffer size|load time =|memory breakdown|GAUDI0 \(HL225\)|using device GAUDI0|offloaded .* layers|error loading|failed' | sed 's/^/  /' | head -20
            echo "  fp8 planes=$(grep -ac 'fp8 plane' "$log" || true) fp8_plane_mib_total=$(grep -a 'fp8 plane' "$log" | sed -E 's/.*\(([0-9.]+) MiB.*tpc ([0-9.]+) MiB.*/\1 \2/' | awk '{s+=$1+$2} END {printf "%.2f", s}')"
            printf '%s\n' "$clean" | grep -a 'fp8 plane' | head -3 | cut -c1-220 | sed 's/^/  /'
            echo "  f16 copies built=$(grep -ac 'f16 copy .* built for' "$log" || true) f16-expert=$(grep -a 'f16 copy .* built for' "$log" | grep -ac 'exps' || true)"
            echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_moe_engaged=$(grep -ac 'fp8 MOE .*ENGAGED' "$log" || true)"
            printf '%s\n' "$clean" | grep -aE 'L10 census|L10 pass cache FINAL' | tail -3 | sed 's/^/  /'
            echo "  tokens: $(printf '%s\n' "$clean" | grep -aE 'Once upon a time' | tail -1 | cut -c1-140)"
            if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$rc" = 0 ] && [ "$FAULT" = 0 ] && [ "$MOCK" = 0 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log" ;;
    ppl_cpu_q4f8)
        chunks=${1:-8}; ctx=${2:-64}; lm=${3:-mmap}; tag=${4:-}
        ppl_cpu "$F_Q4_F8" q4f8 "$chunks" "$ctx" "$lm" "$tag" ;;
    ppl_gaudi_q4f8)
        arm=${1:-on}; chunks=${2:-8}; ctx=${3:-64}; lm=${4:-dio}; tag=${5:-}
        if [ "$#" -ge 5 ]; then shift 5; else shift 4; fi
        ppl_gaudi "$F_Q4_F8" q4f8 "$arm" "$chunks" "$ctx" "$lm" nkvo "$tag" "$@" ;;
    bench_q4f8)
        arm=${1:-on}; p=${2:-512}; n=${3:-128}; tag=${4:-}
        if [ "$#" -ge 4 ]; then shift 4; else shift 3; fi
        ngl=99; [ "$arm" = cpu ] && ngl=0
        bench_model "$F_Q4_F8" q4f8 "$arm" "$p" "$n" nkvo "$ngl" "$tag" "$@" ;;
    bench_q4ref)
        p=${1:-512}; n=${2:-128}; tag=${3:-}
        if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi
        bench_model "$M_Q4" qwen4_q4ref flagless "$p" "$n" nkvo 99 "$tag" GGML_GAUDI_MUL_MAT_ID=1 "$@" ;;
    *)
        echo "usage: h1405_probe.sh smoke | battery_dense_flagless | battery_dense_f8 | battery_mmid | battery_addid | ppl_cpu_1b [chunks ctx lm tag] | ppl_gaudi_1b <on|off> [chunks ctx lm tag] | bench_1b_f8 <on|off|cpu> [p n tag] | ref_ppl_1b <Q8_0|Q4_K_M> <cpu|gaudi> [chunks ctx tag] | ref_bench_1b <Q8_0|Q4_K_M> <cpu|gaudi> [p n tag] | load_q4f8 <on|off> [tag] [K=V..] | ppl_cpu_q4f8 [chunks ctx lm tag] | ppl_gaudi_q4f8 <on|off> [chunks ctx lm tag] | bench_q4f8 <on|off|cpu> [p n tag] [K=V..] | bench_q4ref [p n tag]" >&2
        exit 2 ;;
esac
exit 0
