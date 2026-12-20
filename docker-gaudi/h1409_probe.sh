#!/bin/bash
# h1409 -- FP8 weight plane at 1x (drop the second TPC image): full-F8 Qwen4
# load/memory, n=1 dense/MoE cells, PPL, batteries.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1409-gaudi2-fp8-plane-memory-handover.md
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1409_probe.sh <arm> [...]
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1409: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1409"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./test-backend-ops ./libggml-gaudi.so ./llama-cli ./llama-bench ./llama-perplexity"
CELL_TIMEOUT="${H1409_CELL_TIMEOUT:-900}"
BAT_TIMEOUT="${H1409_BAT_TIMEOUT:-3600}"
MODEL_TIMEOUT="${H1409_MODEL_TIMEOUT:-5400}"
CPU_PPL_TIMEOUT="${H1409_CPU_PPL_TIMEOUT:-10800}"
FIX_DIR=/mnt/fixtures_h1405
F_FULLF8="${H1409_FULLF8:-/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf}"
CORPUS=/mnt/build_gaudi/h1363_ppl_corpus.txt

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1409: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for b in ./test-backend-ops ./llama-cli ./llama-bench ./llama-perplexity; do
    [ -x "$b" ] || { echo "h1409: missing executable $b in /mnt/build_gaudi" >&2; exit 1; }
done

scan_log() {
    local log=$1
    FAULT=0; grep -aqE "$FAULT_RE" "$log" && FAULT=1
    MOCK=0; grep -aq 'MOCK launcher' "$log" && MOCK=1
}

hdr() {
    local log=$1 tag=$2
    {
        echo "=== h1409 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
}

# run_battery <name> <tag> <envs> <opfilter> [paramfilter]
run_battery() {
    local name=$1 tag=$2 envs=$3 flt=$4 pflt=${5:-}
    local log="$OUT/h1409_${name}_${tag}.${REV}.log"
    local cmd="./test-backend-ops test -b GAUDI0 -o '$flt'"
    [ -n "$pflt" ] && cmd="$cmd -p '$pflt'"
    {
        echo "=== h1409 $name $tag @ rev=$REV $(date -u +%FT%TZ) ==="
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
    local ns_txt="$OUT/h1409_notsup_${name}_${tag}.${REV}.txt" fl_txt="$OUT/h1409_fail_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a 'not supported' >"$ns_txt" 2>/dev/null || true
    printf '%s\n' "$clean" | grep -aE '\): .*FAIL$' >"$fl_txt" 2>/dev/null || true
    local errs_txt="$OUT/h1409_errdbg_${name}_${tag}.${REV}.txt"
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

# ---------------------------------------------------------------------------
# Dense F8 n=1 perf cells (h1404 case_line_f8 / run_pcell, h1409 naming)
# ---------------------------------------------------------------------------
# One --test-file line: op 28 MUL_MAT, out f32 [N, n], src0 f8_e4m3 [K, N]
# (K contiguous), src1 f32 [K, n], src2 f32 scale_a (scalar or [N]), optional
# src3 f32 scalar scale_b (input scale).
case_line_f8() {
    local rows=$1 k=$2 n=$3 mode=$4
    local nb0=1 nb1=$k nb2=$(( k * rows ))
    local a1=$(( 4 * k )) a2=$(( 4 * k * n ))
    local nsrc s3
    case "$mode" in
        dyn)    nsrc=3; s3="0 1 1 1 1 4 4 4 4" ;;
        in)     nsrc=4; s3="0 1 1 1 1 4 4 4 4 0 1 1 1 1 4 4 4 4" ;;
        vec)    nsrc=3; s3="0 $rows 1 1 1 4 $(( 4 * rows )) $(( 4 * rows )) $(( 4 * rows ))" ;;
        vecin)  nsrc=4; s3="0 $rows 1 1 1 4 $(( 4 * rows )) $(( 4 * rows )) $(( 4 * rows )) 0 1 1 1 1 4 4 4 4" ;;
        *) return 1 ;;
    esac
    echo "28 0 $rows $n 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 $nsrc 43 $k $rows 1 1 $nb0 $nb1 $nb2 $nb2 0 $k $n 1 1 4 $a1 $a2 $a2 $s3 -"
}

# run_pcell <N> <K> <n> <mode> [extra env] [tag suffix]
run_pcell() {
    local rows=$1 k=$2 n=$3 mode=$4 extra=${5:-} tag_sfx=${6:-}
    local tag="pcell_${rows}x${k}_n${n}_${mode}${tag_sfx}"
    local cf="$OUT/h1409_${tag}.cases" log="$OUT/h1409_${tag}.${REV}.log"
    local line; line=$(case_line_f8 "$rows" "$k" "$n" "$mode") || { PC_PASS=0; return 1; }
    echo "$line" >"$cf"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf" >>"$log"
    echo "case: $line" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_FP8=1 $extra" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        GGML_GAUDI_FP8=1 $extra ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    local clean pline
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    pline=$(printf '%s\n' "$clean" | grep -aE 'runs - .* us/run' | head -1)
    PC_US=$(printf '%s\n' "$pline" | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/')
    PC_GEMV=$(grep -ac 'kernel ggml_gemv_f8_e4m3_lanes' "$log" || true)
    PC_EPI=$(grep -ac 'kernel ggml_fp8_epilogue_f32' "$log" || true)
    PC_GENG=$(grep -ac 'fp8 GEMV ENGAGED' "$log" || true)
    PC_MME=$(grep -ac 'mme-mulmat seam: fp8 ENGAGED' "$log" || true)
    PC_TPC=$(grep -a 'fp8 plane' "$log" | head -1 | sed -E 's/.*tpc ([0-9.]+) MiB.*/\1/')
    PC_FAULT=0; grep -aqE "$FAULT_RE" "$log" && PC_FAULT=1
    local mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    PC_PASS=1
    [ "$rc" = 0 ] || PC_PASS=0
    [ -n "$PC_US" ] || PC_PASS=0
    [ "$PC_FAULT" = 0 ] || PC_PASS=0
    [ "$mock" = 0 ] || PC_PASS=0
    grep -aq 'not supported' "$log" && PC_PASS=0
    grep -aqE 'compare failed|FAILED|Failing tests' "$log" && PC_PASS=0
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  perf line: $pline"
        echo "  us/run: ${PC_US:-"(none)"}  plane_tpc_mib=${PC_TPC:-NA} gemv_kernel_lines=$PC_GEMV fp8_epilogue_kernel_lines=$PC_EPI fp8_GEMV_ENGAGED=$PC_GENG mme_fp8_ENGAGED=$PC_MME"
        if [ "$PC_FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$PC_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

# dense_n1 <tag> [extra env ..]: 17408x5120 and 5120x17408, n=1, modes dyn/in/vec/vecin
arm_dense_n1() {
    local tag="${1:-default}"; [ "$#" -ge 1 ] && shift || true
    local extra="$*"
    local SUM="$OUT/h1409_dense_n1_${tag}.${REV}.txt"
    printf 'shape\tn\tmode\ttpc_env\tus/run\tplane_tpc_mib\tgemv_kernel\tfp8_epilogue_kernel\tgate\tlog\n' >"$SUM"
    local allpass=1
    for pair in 17408:5120 5120:17408; do
        rows=${pair%%:*}; k=${pair##*:}
        for mode in dyn in vec vecin; do
            run_pcell "$rows" "$k" 1 "$mode" "$extra" "_$tag"
            printf '%s\t1\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${rows}x${k}" "$mode" "${extra:-default}" "${PC_US:-none}" \
                "${PC_TPC:-NA}" "${PC_GEMV:-none}" "${PC_EPI:-none}" "$([ "$PC_PASS" = 1 ] && echo PASS || echo FAIL)" \
                "$OUT/h1409_pcell_${rows}x${k}_n1_${mode}_${tag}.${REV}.log" | tee -a "$SUM"
            if [ "$PC_PASS" != 1 ]; then allpass=0; echo "h1409: dense_n1 failed at ${rows}x${k} $mode -- stopping"; break 2; fi
            if [ "$PC_FAULT" = 1 ]; then allpass=0; echo "h1409: device fault -- stopping"; break 2; fi
        done
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

# ---------------------------------------------------------------------------
# MoE F8 n=1 cells (h1408 mmid_line / run_perf_case, record-only baseline)
# ---------------------------------------------------------------------------
mmid_line() {
    local tc=$1 K=$2 N=$3 n_tok=$4 n_used=$5 n_expert=$6 b_rows=$7 gran=${8:-0}
    local nsrc=3 s3=""
    if [ "$tc" = 43 ] || [ "$gran" != 0 ]; then
        if [ "$gran" = 2 ]; then s3="0 $N $n_expert 1 1 0 0 0 0"
        elif [ "$gran" = 3 ]; then s3="0 1 1 1 1 0 0 0 0"
        else s3="0 $n_expert 1 1 1 0 0 0 0"; fi
        nsrc=4
    fi
    local z16="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    echo "29 0 $N $n_used $n_tok 1 16 $z16 $nsrc $tc $K $N $n_expert 1 0 0 0 0 0 $K $b_rows $n_tok 1 0 0 0 0 26 $n_used $n_tok 1 1 0 0 0 0 $s3 -"
}

# run_perf_case <tag> <casesfile> <envs> : sets PERF_US, PERF_PASS
run_perf_case() {
    local tag=$1 cf=$2 envs=$3
    local log="$OUT/h1409_${tag}.${REV}.log"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf" >>"$log"
    echo "case: $(head -1 "$cf")" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean pline
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    pline=$(printf '%s\n' "$clean" | grep -aE 'runs - .* us/run' | head -1)
    PERF_US=$(printf '%s\n' "$pline" | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/')
    PERF_PASS=1
    [ "$rc" = 0 ] || PERF_PASS=0
    [ -n "$PERF_US" ] || PERF_PASS=0
    grep -aq 'not supported' "$log" && PERF_PASS=0
    grep -aqE 'compare failed|FAILED|Failing tests|failed to allocate' "$log" && PERF_PASS=0
    [ "$FAULT" = 0 ] || PERF_PASS=0
    [ "$MOCK" = 0 ] || PERF_PASS=0
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  perf line: ${pline:-(none)}"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$PERF_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } >>"$log"
    return 0
}

# moe_n1 <tag> [extra env ..]: 17408x5120 nu2 ne8 and 2048x2048 nu2 ne8, n_tok=1,
# F8_E4M3 weights with the per-expert [n_as] scale (h1407/h1408 cell form).
arm_moe_n1() {
    local tag="${1:-default}"; [ "$#" -ge 1 ] && shift || true
    local extra="$*"
    local SUM="$OUT/h1409_moe_n1_${tag}.${REV}.txt"
    printf 'shape\tN\tK\tn_tok\tnu\tne\tus/run\tplane_tpc_mib\tgate\tlog\n' >"$SUM"
    local allpass=1
    for spec in "17408 5120" "2048 2048"; do
        set -- $spec; N=$1; K=$2
        local base_id="moeid_f8_${N}x${K}_nt1_nu2_ne8_${tag}"
        local cf="$OUT/h1409_${base_id}.cases"
        mmid_line 43 "$K" "$N" 1 2 8 2 0 >"$cf"
        local envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 $extra"
        run_perf_case "$base_id" "$cf" "$envs"
        local utpc; utpc=$(grep -a 'fp8 plane' "$OUT/h1409_${base_id}.${REV}.log" | head -1 | sed -E 's/.*tpc ([0-9.]+) MiB.*/\1/')
        printf '%sx%s\t%s\t%s\t1\t2\t8\t%s\t%s\t%s\t%s\n' "$N" "$K" "$N" "$K" "${PERF_US:-none}" "${utpc:-NA}" \
            "$([ "$PERF_PASS" = 1 ] && echo PASS || echo FAIL)" "$OUT/h1409_${base_id}.${REV}.log" | tee -a "$SUM"
        if [ "$PERF_PASS" != 1 ]; then allpass=0; echo "h1409: moe_n1 failed at ${N}x${K} -- stopping"; break; fi
        if [ "$FAULT" = 1 ]; then allpass=0; echo "h1409: device fault -- stopping"; break; fi
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

# ---------------------------------------------------------------------------
# Full-F8 Qwen4-35B-A3B load arm
# ---------------------------------------------------------------------------
arm_load_fullf8() {
    local tag=${1:-wd}; [ "$#" -ge 1 ] && shift || true
    local extra="$*"
    local log="$OUT/h1409_load_fullf8_${tag}.${REV}.log"
    [ -f "$F_FULLF8" ] || { echo "missing fixture $F_FULLF8"; exit 2; }
    local envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_GAUDI_FP8=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1 $extra"
    hdr "$log" "load_fullf8 $tag"
    echo "cmd: ./llama-cli -m $F_FULLF8 -c 128 -p 'Once upon a time' -n 2 --ignore-eos -ngl 99 -nkvo --temp 0 -lm mmap -v" >>"$log"
    echo "env: $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-cli -m "$F_FULLF8" -c 128 -p "Once upon a time" -n 2 --ignore-eos -ngl 99 -nkvo \
        --temp 0 -lm mmap -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean err_hit=0
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    grep -aqE 'Compute error|op not supported|host map failed|error loading model|failed to load model' "$log" && err_hit=1
    local n_planes tpc_nonzero plane_mib
    n_planes=$(grep -ac 'fp8 plane' "$log" || true)
    tpc_nonzero=$(grep -a 'fp8 plane' "$log" | grep -acv 'tpc 0.00 MiB' || true)
    plane_mib=$(grep -a 'fp8 plane' "$log" | sed -E 's/.*\(([0-9.]+) MiB.*tpc ([0-9.]+) MiB.*/\1 \2/' | \
        awk '{s+=$1+$2; t+=$2} END {printf "%.2f %.2f", s, t}')
    local mem_lines load_line buf_g buf_m buf_c eval_line prompt_line tokens_line
    mem_lines=$(printf '%s\n' "$clean" | grep -a 'common_memory_breakdown_print' | tail -2)
    load_line=$(printf '%s\n' "$clean" | grep -aE 'load time =' | tail -1)
    buf_g=$(printf '%s\n' "$clean" | grep -aE 'GAUDI0 model buffer size' | tail -1)
    buf_m=$(printf '%s\n' "$clean" | grep -aE 'CPU_Mapped model buffer size' | grep -av '=     0.00 MiB' | tail -1)
    buf_c=$(printf '%s\n' "$clean" | grep -aE 'CPU model buffer size' | tail -1)
    prompt_line=$(printf '%s\n' "$clean" | grep -aE 'prompt eval time' | tail -1)
    eval_line=$(printf '%s\n' "$clean" | grep -aE 'eval time =' | tail -1)
    tokens_line=$(printf '%s\n' "$clean" | grep -aE 'Once upon a time' | tail -1 | cut -c1-140)
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$err_hit" = 0 ] || pass=0
    [ -n "$prompt_line" ] || pass=0
    [ "${n_planes:-0}" -ge 1 ] || pass=0
    {
        echo "--- END load_fullf8 $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${MODEL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        printf '%s\n' "$mem_lines" | sed 's/^/  /'
        echo "  $load_line"
        echo "  $buf_g"
        echo "  $buf_m"
        echo "  $buf_c"
        echo "  $prompt_line"
        echo "  $eval_line"
        echo "  fp8 planes=$n_planes tpc_nonzero=$tpc_nonzero plane_mib_total_mme+tpc=$plane_mib"
        echo "  f16 copies built=$(grep -ac 'f16 copy .* built for' "$log" || true) f16-expert=$(grep -a 'f16 copy .* built for' "$log" | grep -ac 'exps' || true)"
        echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_moe_engaged=$(grep -ac 'fp8 MOE .*ENGAGED' "$log" || true) fp8_moe_gemv_engaged=$(grep -ac 'fp8 MOE GEMV ENGAGED' "$log" || true) fp8_mme_engaged=$(grep -ac 'fp8 ENGAGED' "$log" || true)"
        echo "  fp8 plane sample: $(grep -a 'fp8 plane' "$log" | head -1 | cut -c1-220)"
        printf '%s\n' "$clean" | grep -aE 'L10 census|L10 pass cache FINAL' | tail -3 | sed 's/^/  /'
        echo "  tokens: $tokens_line"
        printf '%s\n' "$clean" | grep -aiE 'error|failed|abort|nan|inf ' | grep -av 'error_msg\|no errors\|set_abort_callback\|tokens per second' | head -6 | sed 's/^/  ! /'
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    LOAD_PASS=$pass
    return 0
}

# ---------------------------------------------------------------------------
# PPL (full-F8 fixture, 8x64, cache ON)
# ---------------------------------------------------------------------------
summarize_ppl() {
    local log=$1 clean
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    echo "  ppl: $(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)"
    printf '%s\n' "$clean" | grep -aE '^Mean PPL\(Q\)|^Mean PPL\(base\)|^Mean    KLD|^Mean PPL\(Q\)/PPL\(base\)|^Same top p|^RMS .p|^Median|\[[0-9]+\][0-9]' | sed 's/^/  /'
    echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_planes=$(grep -ac 'fp8 plane' "$log" || true) fp8_plane_tpc_nonzero=$(grep -a 'fp8 plane' "$log" | grep -acv 'tpc 0.00 MiB' || true) fp8_gemv=$(grep -ac 'fp8 MOE GEMV ENGAGED\|fp8 GEMV ENGAGED' "$log" || true) fp8_mme_engaged=$(grep -ac 'fp8 .*ENGAGED' "$log" || true) f16_copies=$(grep -ac 'f16 copy .* built for' "$log" || true)"
    echo "  plane_mib_total=$(grep -a 'fp8 plane' "$log" | sed -E 's/.*\(([0-9.]+) MiB.*tpc ([0-9.]+) MiB.*/\1 \2/' | awk '{s+=$1+$2} END {printf "%.2f", s}') mme=$(grep -a 'fp8 plane' "$log" | sed -E 's/.*\(([0-9.]+) MiB.*/\1/' | awk '{s+=$1} END {printf "%.2f", s}')"
    printf '%s\n' "$clean" | grep -aE 'load_tensors:.*model buffer size|common_memory_breakdown_print|GAUDI0 \(HL225\)|load time =|prompt eval time|eval time =' | grep -av '=     0.00 MiB' | tail -12 | sed 's/^/  /'
    printf '%s\n' "$clean" | grep -aE 'L10 census|L10 pass cache FINAL|L10 multicache|scal list cache FINAL' | tail -6 | sed 's/^/  /'
    printf '%s\n' "$clean" | grep -aiE 'error|failed|abort|nan|inf ' | grep -av 'error_msg\|no errors\|set_abort_callback\|tokens per second' | head -6 | sed 's/^/  ! /'
}

ppl_cpu() {
    local model=$1 ftag=$2 chunks=$3 ctx=$4 lm=$5 tag=${6:-}
    [ -n "$tag" ] && tag="_$tag"
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    local log="$OUT/h1409_ppl_${ftag}_cpu${tag}.${REV}.log"
    local lp="$OUT/h1409_ppl_${ftag}_cpu${tag}.logits"
    hdr "$log" "ppl_cpu $ftag $chunks $ctx $lm"
    echo "cmd: ./llama-perplexity -m $model -f $CORPUS -c $ctx -b $ctx --chunks $chunks -ngl 0 -dev none -lm $lm --save-all-logits $lp -v" >>"$log"
    timeout "$CPU_PPL_TIMEOUT" env GGML_GAUDI_LAUNCH=hlthunk \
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
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CPU_PPL_TIMEOUT}s"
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

# ppl_gaudi <model> <ftag> <on|off> <chunks> <ctx> <lm> [tag] [K=V..]
ppl_gaudi() {
    local model=$1 ftag=$2 arm=$3 chunks=$4 ctx=$5 lm=$6 tag=${7:-}
    if [ "$#" -ge 7 ]; then shift 7; else shift 6; fi
    local extra="$*"
    local envs="GGML_GAUDI_CLAIM_TRACE=1 GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1"
    case "$arm" in
        on)  envs="GGML_GAUDI_FP8=1 $envs" ;;
        off) envs="GGML_GAUDI_FP8=0 $envs" ;;
    esac
    envs="$envs $extra"
    [ -n "$tag" ] && tag="_$tag"
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    local log="$OUT/h1409_ppl_${ftag}_gaudi_${arm}${tag}.${REV}.log"
    local lp="$OUT/h1409_ppl_${ftag}_cpu${tag}.logits"
    [ -s "$lp" ] || lp="$OUT/h1409_ppl_${ftag}_cpu.logits"
    local kld_args=""
    [ -s "$lp" ] && kld_args="--kl-divergence --kl-divergence-base $lp"
    hdr "$log" "ppl_gaudi $ftag $arm $chunks $ctx $lm"
    echo "cmd: ./llama-perplexity -m $model -f $CORPUS -c $ctx -b $ctx --chunks $chunks -ngl 99 -nkvo -lm $lm $kld_args -v" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-perplexity -m "$model" -f "$CORPUS" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 99 -nkvo -lm "$lm" \
        $kld_args -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ppl pass=1
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ppl=$(printf '%s\n' "$clean" | grep -aE '^ *Final estimate: PPL' | tail -1)
    [ -z "$ppl" ] && ppl=$(printf '%s\n' "$clean" | grep -aE '^Mean PPL\(Q\) ' | tail -1)
    [ "$rc" = 0 ] || pass=0; [ -n "$ppl" ] || pass=0
    [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
    grep -aqE 'Compute error|op not supported|error loading model|failed to load model|host map failed' "$log" && pass=0
    printf '%s\n' "$clean" | grep -aE '^Mean PPL|^Mean    KLD|^Final estimate' | grep -aqiE 'nan|inf' && pass=0
    {
        echo "--- END ppl_gaudi $ftag $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${MODEL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        summarize_ppl "$log"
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
        log="$OUT/h1409_smoke.${REV}.log"
        hdr "$log" "smoke"
        {
            for s in 'fp8 plane' 'NATIVE_FP8' 'moe-id: MUL_MAT_ID' 'fp8 MOE ENGAGED' 'fp8 GEMV ENGAGED' 'GGML_GAUDI_FP8_TPC_PLANE'; do
                if grep -aq "$s" ./libggml-gaudi.so 2>/dev/null; then echo "  string present: $s"; else echo "  !! string MISSING: $s"; fi
            done
            echo "  fixtures:"
            ls -l "$F_FULLF8" 2>&1 | sed 's/^/    /'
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
    # ---- full-F8 fixture ---------------------------------------------------
    load_fullf8)
        arm_load_fullf8 "$@" ;;
    ppl_cpu_fullf8)
        chunks=${1:-8}; ctx=${2:-64}; lm=${3:-mmap}; tag=${4:-}
        ppl_cpu "$F_FULLF8" fullf8 "$chunks" "$ctx" "$lm" "$tag" ;;
    ppl_gaudi_fullf8)
        arm_=${1:-on}; chunks=${2:-8}; ctx=${3:-64}; lm=${4:-mmap}; tag=${5:-}
        if [ "$#" -ge 5 ]; then shift 5; else shift 4; fi
        ppl_gaudi "$F_FULLF8" fullf8 "$arm_" "$chunks" "$ctx" "$lm" "$tag" "$@" ;;
    # ---- n=1 cells ---------------------------------------------------------
    dense_n1)
        arm_dense_n1 "$@" ;;
    dense_n1_tpc)
        arm_dense_n1 tpc GGML_GAUDI_FP8_TPC_PLANE=1 ;;
    moe_n1)
        arm_moe_n1 "$@" ;;
    *)
        echo "usage: h1409_probe.sh smoke | battery_dense_flagless | battery_dense_f8 | battery_mmid | battery_addid | load_fullf8 [tag] [K=V..] | ppl_cpu_fullf8 [chunks ctx lm tag] | ppl_gaudi_fullf8 <on|off> [chunks ctx lm tag] [K=V..] | dense_n1 [tag] | dense_n1_tpc | moe_n1 [tag]" >&2
        exit 2 ;;
esac
exit 0
