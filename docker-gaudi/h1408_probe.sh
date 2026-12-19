#!/bin/bash
# h1408 -- MoE production path: quantized 3-D expert weights (Item 0), prefill
# route cells (Item 1), MoE graph ops (Item 2), synthetic MoE GGUF + F8 MoE
# fixture + real Qwen4-35B-A3B model gate (Item 3), regressions (Item 4).
# Plan: agent-plans/llama.cpp/gaudi/plans/h1408-gaudi2-moe-production-model-handover.md
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1408_probe.sh <arm> [...]
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1408: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1408"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./test-backend-ops ./libggml-gaudi.so ./llama-cli ./llama-bench ./llama-perplexity"
CX_TIMEOUT="${H1408_CELL_TIMEOUT:-900}"
BAT_TIMEOUT="${H1408_BAT_TIMEOUT:-3600}"
MODEL_TIMEOUT="${H1408_MODEL_TIMEOUT:-3600}"
FIX_DIR=/mnt/build_gaudi/fixtures_h1408
M_Q4=models/Qwen4-35B-A3B-q4.gguf

# Tools / staged payload check
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1408: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for b in ./test-backend-ops ./llama-cli ./llama-bench ./llama-perplexity; do
    [ -x "$b" ] || { echo "h1408: missing executable $b in /mnt/build_gaudi" >&2; exit 1; }
done

scan_log() {
    local log=$1
    FAULT=0; grep -aqE "$FAULT_RE" "$log" && FAULT=1
    MOCK=0; grep -aq 'MOCK launcher' "$log" && MOCK=1
}

hdr() {
    local log=$1 tag=$2
    {
        echo "=== h1408 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
}

# type name -> ggml enum code in the test-file format
type_code() {
    case "$1" in
        f32|F32) echo 0 ;;
        f16|F16) echo 1 ;;
        q4_0|Q4_0) echo 2 ;;
        q8_0|Q8_0) echo 8 ;;
        q4_k|Q4_K) echo 12 ;;
        q5_k|Q5_K) echo 13 ;;
        q6_k|Q6_K) echo 14 ;;
        iq4_xs|IQ4_XS) echo 23 ;;
        bf16|BF16) echo 30 ;;
        mxfp4|MXFP4) echo 39 ;;
        f8|f8_e4m3|F8) echo 43 ;;
        *) return 1 ;;
    esac
}
type_tname() { case "$1" in f32|F32) echo f32;; f16|F16) echo f16;; q4_0|Q4_0) echo q4_0;;
    q8_0|Q8_0) echo q8_0;; q4_k|Q4_K) echo q4_k;; q5_k|Q5_K) echo q5_k;; q6_k|Q6_K) echo q6_k;;
    iq4_xs|IQ4_XS) echo iq4_xs;; bf16|BF16) echo bf16;; mxfp4|MXFP4) echo mxfp4;; f8|f8_e4m3|F8) echo f8_e4m3;; *) return 1;; esac; }

# Generic test-file MUL_MAT_ID line (h1407 mmid_line). gran 0 = no scale,
# 1 = per-expert [n_as] weight scale, 2 = [N,n_expert], 3 = scalar.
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
dense_line() {
    local tc=$1 K=$2 rows=$3 n_tok=$4
    local nsrc=2 s3=""
    if [ "$tc" = 43 ]; then nsrc=3; s3="0 1 1 1 1 0 0 0 0"; fi
    local z16="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    echo "28 0 $rows $n_tok 1 1 16 $z16 $nsrc $tc $K $rows 1 1 0 0 0 0 0 $K $n_tok 1 1 0 0 0 0 $s3 -"
}
addid_line() {
    local n_embd=$1 n_expert=$2 n_used=$3 n_tok=$4
    local z16="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    echo "3 0 $n_embd $n_used $n_tok 1 16 $z16 3 0 $n_embd $n_used $n_tok 1 0 0 0 0 0 $n_embd $n_expert 1 1 0 0 0 0 26 $n_used $n_tok 1 1 0 0 0 0 -"
}

# run_file_test <tag> <casesfile> <envs>
run_file_test() {
    local tag=$1 cf=$2 envs=$3
    local log="$OUT/h1408_${tag}.${REV}.log"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops test -b GAUDI0 --test-file $cf" >>"$log"
    echo "cases:" >>"$log"; sed 's/^/  /' "$cf" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$CX_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./test-backend-ops test -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ok_n fail_n ns_n
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ok_n=$(printf '%s\n' "$clean" | grep -acE '\): OK$' || true)
    fail_n=$(printf '%s\n' "$clean" | grep -acE '\): .*FAIL$' || true)
    ns_n=$(printf '%s\n' "$clean" | grep -ac 'not supported' || true)
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fail_n" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "${ok_n:-0}" -ge 1 ] || pass=0
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CX_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$MOCK" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  case lines: OK=$ok_n FAIL=$fail_n not_supported=$ns_n"
        printf '%s\n' "$clean" | grep -aE '\): (OK|.*FAIL)$|not supported' | sed 's/^/    /' | head -60 >>"$log"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    FILE_PASS=$pass
    return 0
}

# run_battery <name> <tag> <envs> <opfilter> [paramfilter]
run_battery() {
    local name=$1 tag=$2 envs=$3 flt=$4 pflt=${5:-}
    local log="$OUT/h1408_${name}_${tag}.${REV}.log"
    local cmd="./test-backend-ops test -b GAUDI0 -o '$flt'"
    [ -n "$pflt" ] && cmd="$cmd -p '$pflt'"
    {
        echo "=== h1408 $name $tag @ rev=$REV $(date -u +%FT%TZ) ==="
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
    local ns_txt="$OUT/h1408_notsup_${name}_${tag}.${REV}.txt" fl_txt="$OUT/h1408_fail_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a 'not supported' >"$ns_txt" 2>/dev/null || true
    printf '%s\n' "$clean" | grep -aE '\): .*FAIL$' >"$fl_txt" 2>/dev/null || true
    local errs_txt="$OUT/h1408_errdbg_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a '^\[ERRDBG\]' >"$errs_txt" 2>/dev/null || true
    local n_err max_err n_over_5e3
    n_err=$(wc -l <"$errs_txt" | tr -d ' ')
    max_err=$(awk '{if ($2+0 > m) m=$2+0} END {if (m == "") print "NA"; else printf "%.3e", m}' "$errs_txt")
    n_over_5e3=$(awk '{if ($2+0 > 5e-3) n++} END {print n+0}' "$errs_txt")
    local moe_n
    moe_n=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true)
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
        echo "  moe: engaged=$moe_n"
        echo "  ERRDBG lines=$n_err max_nmse=$max_err over_5e-3=$n_over_5e3 (file $errs_txt)"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  notsup: $ns_txt  fails: $fl_txt"
        echo "  log: $log"
    } | tee -a "$log"
    BAT_PASS=$pass
    return 0
}

# run_perf_case <tag> <casesfile> <envs> : sets PERF_US, PERF_PASS
run_perf_case() {
    local tag=$1 cf=$2 envs=$3
    local log="$OUT/h1408_${tag}.${REV}.log"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf" >>"$log"
    echo "case: $(head -1 "$cf")" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$CX_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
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
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CX_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  perf line: ${pline:-(none)}"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$PERF_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } >>"$log"
    return 0
}

arm_smoke() {
    # h1408 first contact: battery-filtered tiny correctness slice over the
    # newly admitted quantized expert types + the F8 MoE battery. Battery mode
    # initializes the test harness' sentinels; test-file mode does not (the
    # generic op leaves them uninitialized, so their random bytes can read as
    # NaN and trip the harness NaN check on both backends) -- see the record.
    local log="$OUT/h1408_smoke.${REV}.log"
    hdr "$log" "smoke"
    {
        echo "  ELF: gemv_q4_0_zp $(stat -c %s kernels/gemv_q4_0_zp_gaudi2.o 2>/dev/null || echo missing) B, q4_0_lanes_tok_zw4 $(stat -c %s kernels/gemv_q4_0_lanes_tok_zw4_gaudi2.o 2>/dev/null || echo missing) B"
        for s in 'gaudi_moe_expert_repack' 'moe-id: MUL_MAT_ID' 'moe-id: quantized weight'; do
            if grep -aq "$s" ./libggml-gaudi.so 2>/dev/null; then echo "  string present: $s"; else echo "  !! string MISSING: $s"; fi
        done
    } | tee -a "$log"
    local qflt='type_a=(q4_0|q8_0|q4_K|q5_K|q6_K|iq4_xs|mxfp4),'
    run_battery mmid_qtypes smoke "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1" 'MUL_MAT_ID.*' "$qflt"
    local qpass=$BAT_PASS
    local qlog="$OUT/h1408_mmid_qtypes_smoke.${REV}.log"
    run_battery f8_smoke smoke "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT_ID.*' 'type_a=f8_e4m3'
    local fpass=$BAT_PASS
    local flog="$OUT/h1408_f8_smoke_smoke.${REV}.log"
    local allpass=1
    [ "$qpass" = 1 ] && [ "$fpass" = 1 ] || allpass=0
    {
        echo "--- END smoke ---"
        echo "  quantized-types battery: $([ "$qpass" = 1 ] && echo PASS || echo FAIL) log: $qlog"
        echo "  f8 battery: $([ "$fpass" = 1 ] && echo PASS || echo FAIL) log: $flog"
        echo "  gate: $([ "$allpass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$allpass" = 1 ] || exit 1
}

# fixture_ppl_cpu <fixture> <chunks> <ctx> [tag] : CPU reference PPL (+ logits save)
arm_fixture_ppl_cpu() {
    local fx=$1 chunks=$2 ctx=$3 tag=${4:-}
    [ -n "$tag" ] && tag="_$tag"
    local f="$FIX_DIR/$fx"; [ -f "$f" ] || { echo "missing fixture $f"; exit 2; }
    local corpus=/mnt/build_gaudi/h1363_ppl_corpus.txt
    [ -f "$corpus" ] || { echo "missing corpus $corpus"; exit 2; }
    local log="$OUT/h1408_fixture_ppl_cpu_${fx%.gguf}${tag}.${REV}.log"
    local lp="$OUT/h1408_fixture_${fx%.gguf}_cpu${tag}.logits"
    hdr "$log" "fixture_ppl_cpu $fx"
    # -dev none: WITHOUT it the scheduler still offloads supported ops (e.g.
    # FLASH_ATTN_EXT) to GAUDI0 even at -ngl 0, so the "CPU" arm is not pure CPU.
    echo "cmd: ./llama-perplexity -m $f -f $corpus -c $ctx -b $ctx --chunks $chunks -ngl 0 -dev none -lm dio --save-all-logits $lp -v" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_LAUNCH=hlthunk \
        ./llama-perplexity -m "$f" -f "$corpus" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 0 -dev none -lm dio \
        --save-all-logits "$lp" -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ppl nan_ok
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ppl=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
    nan_ok=1
    printf '%s\n' "$clean" | grep -aqiE 'nan|inf' && printf '%s\n' "$clean" | grep -aqE 'Final estimate: PPL' && true
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ -n "$ppl" ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ -s "$lp" ] || pass=0
    {
        echo "--- END fixture_ppl_cpu rc=$rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  $ppl"
        echo "  logits: $lp ($(stat -c %s "$lp" 2>/dev/null || echo 0) B)"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    FIX_PASS=$pass
    return 0
}

# fixture_ppl_gaudi <fixture> <chunks> <ctx> <mode: kld|plain> [tag] [K=V ..]
arm_fixture_ppl_gaudi() {
    local fx=$1 chunks=$2 ctx=$3 mode=$4 tag=${5:-}; [ "$#" -ge 5 ] && shift 5 || shift 4
    local extra="$*"
    [ -n "$tag" ] && tag="_$tag"
    local f="$FIX_DIR/$fx"; [ -f "$f" ] || { echo "missing fixture $f"; exit 2; }
    local corpus=/mnt/build_gaudi/h1363_ppl_corpus.txt
    local log="$OUT/h1408_fixture_ppl_gaudi_${fx%.gguf}${tag}.${REV}.log"
    local lp="$OUT/h1408_fixture_${fx%.gguf}_cpu.logits"
    local kld_args=""
    [ "$mode" = kld ] && kld_args="--kl-divergence --kl-divergence-base $lp"
    local envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1 $extra"
    case "$fx" in *f8*) envs="GGML_GAUDI_FP8=1 $envs";; esac
    hdr "$log" "fixture_ppl_gaudi $fx"
    echo "cmd: ./llama-perplexity -m $f -f $corpus -c $ctx -b $ctx --chunks $chunks -ngl 99 -lm dio $kld_args -v" >>"$log"
    echo "env: $envs" >>"$log"
    timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./llama-perplexity -m "$f" -f "$corpus" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 99 -lm dio \
        $kld_args -v </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ppl kld_line moe_n l10_moe l10_dense
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ppl=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
    kld_line=$(printf '%s\n' "$clean" | grep -aE 'Mean    KLD|Mean PPL\(Q\)|Mean PPL\(base\)' | tr '\n' ' ')
    [ -z "$ppl" ] && ppl=$(printf '%s\n' "$clean" | grep -aE 'Mean PPL\(Q\)' | tail -1)
    moe_n=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true)
    l10_moe=$(grep -ac 'moe-ids' "$log" || true)
    l10_dense=$(grep -aE 'pass cache|pass-cache|L10' "$log" | grep -aiE 'hit|refus' | tail -3 | tr '\n' ' ')
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ -n "$ppl" ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    printf '%s\n' "$ppl $kld_line" | grep -aqiE 'nan|inf' && pass=0
    {
        echo "--- END fixture_ppl_gaudi rc=$rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  $ppl"
        [ -n "$kld_line" ] && echo "  kld: $kld_line"
        echo "  moe engaged=$moe_n moe-ids(any)=$l10_moe"
        echo "  l10: $l10_dense"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    GATE_PASS=$pass
    return 0
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke) arm_smoke ;;
    mmid_qtypes)
        tag="${1:-qtypes}"; shift || true
        run_battery mmid_qtypes "$tag" "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1" 'MUL_MAT_ID.*' 'type_a=(q4_0|q8_0|q4_K|q5_K|q6_K|iq4_xs|mxfp4),'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    mmid_battery)
        tag="${1:-q4}"; shift || true
        extra=""; for kv in "$@"; do extra="$extra $kv"; done
        [ "$#" -gt 0 ] && tag="$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')"
        run_battery mmid "$tag" "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1$extra" 'MUL_MAT_ID.*'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    addid_battery)
        tag="${1:-fp8_off}"; shift || true
        run_battery addid "$tag" "GGML_GAUDI_MUL_MAT_ID=1" 'ADD_ID'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    f8battery)
        tag="${1:-fp8_on}"; shift || true
        run_battery f8 "$tag" "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT_ID.*' 'type_a=f8_e4m3'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    dense_flagless)
        tag="${1:-flagless}"; shift || true
        run_battery dense "$tag" "GGML_GAUDI_FP8=0" 'MUL_MAT'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    dense_f8)
        tag="${1:-fp8_on}"; shift || true
        run_battery dense_f8 "$tag" "GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT' 'type_a=f8_e4m3'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    fixture_bench)
        fx=$1; arm=$2; shift 2
        f="$FIX_DIR/$fx"; [ -f "$f" ] || { echo "missing fixture $f"; exit 2; }
        log="$OUT/h1408_fixture_bench_${fx%.gguf}_${arm}.${REV}.log"
        envs="GGML_GAUDI_CLAIM_TRACE=1"; ngl=0; devopt="-dev none"
        if [ "$arm" = gaudi ]; then
            devopt=""
            ngl=99; envs="GGML_GAUDI_MUL_MAT_ID=1 $envs"
            case "$fx" in *f8*) envs="GGML_GAUDI_FP8=1 $envs";; esac
        fi
        hdr "$log" "fixture_bench $fx $arm"
        echo "cmd: ./llama-bench -m $f -p 512 -n 128 -r 3 -ngl $ngl $devopt -lm dio -v" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./llama-bench -m "$f" -p 512 -n 128 -r 3 -ngl "$ngl" $devopt -lm dio -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        rows=$(printf '%s\n' "$clean" | grep -aE 'pp512|tg128' | tail -4)
        pass=1; [ "$rc" = 0 ] || pass=0; [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
        grep -aq 'pp512' <<<"$rows" || pass=0
        {
            echo "--- END fixture_bench rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            printf '%s\n' "$rows" | sed 's/^/  /'
            echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true)"
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    # ---- real model: Qwen4-35B-A3B Q4_0 (32 GB), -lm dio ----------------
    qwen4_load)
        arm=${1:-gaudi}; tag=${2:-}; { [ "$#" -ge 2 ] && shift 2 || shift 1; }
        extra="$*"
        [ -n "$tag" ] && tag="_$tag"
        [ -f "$M_Q4" ] || { echo "missing model $M_Q4"; exit 2; }
        log="$OUT/h1408_qwen4_load_${arm}${tag}.${REV}.log"
        envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1 $extra"; ngl=99; kvopt=""
        lm="dio"; devopt=""
        case "$arm" in
            cpu)  envs=""; ngl=0; lm="mmap"; devopt="-dev none" ;;
            *nkvo*) kvopt="-nkvo" ;;
        esac
        hdr "$log" "qwen4_load $arm"
        echo "cmd: ./llama-cli -m $M_Q4 -c 128 -p 'Once upon a time' -n 2 --ignore-eos -ngl $ngl $devopt $kvopt --temp 0 -lm $lm -v" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./llama-cli -m "$M_Q4" -c 128 -p "Once upon a time" -n 2 --ignore-eos -ngl "$ngl" $devopt $kvopt --temp 0 -lm "$lm" -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        {
            echo "--- END qwen4_load rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            printf '%s\n' "$clean" | grep -aE 'load_tensors:.*model buffer size|moe-id: MUL_MAT_ID|experss|expert.*repack|offloaded|graph: nodes|memory_breakdown|buffer size is|error loading|failed' | sed 's/^/  /' | head -40
            echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_planes=$(grep -ac 'fp8 plane' "$log" || true)"
            echo "  tokens: $(printf '%s\n' "$clean" | grep -aE '^Once upon a time' | tail -1 | cut -c1-120)"
            if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$rc" = 0 ] && [ "$FAULT" = 0 ] && [ "$MOCK" = 0 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    qwen4_ppl_cpu)
        chunks=${1:-2}; ctx=${2:-64}; lm=${3:-mmap}; tag=${4:-}
        [ -n "$tag" ] && tag="_$tag"
        [ -f "$M_Q4" ] || { echo "missing model $M_Q4"; exit 2; }
        corpus=/mnt/build_gaudi/h1363_ppl_corpus.txt
        log="$OUT/h1408_qwen4_ppl_cpu${tag}.${REV}.log"
        lp="$OUT/h1408_qwen4_cpu${tag}.logits"
        hdr "$log" "qwen4_ppl_cpu $chunks $ctx $lm"
        echo "cmd: ./llama-perplexity -m $M_Q4 -f $corpus -c $ctx -b $ctx --chunks $chunks -ngl 0 -dev none -lm $lm --save-all-logits $lp -v" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_LAUNCH=hlthunk \
            ./llama-perplexity -m "$M_Q4" -f "$corpus" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 0 -dev none -lm "$lm" \
            --save-all-logits "$lp" -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        ppl=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
        pass=1; [ "$rc" = 0 ] || pass=0; [ -n "$ppl" ] || pass=0; [ -s "$lp" ] || pass=0
        [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
        {
            echo "--- END qwen4_ppl_cpu rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  $ppl"
            echo "  logits: $lp ($(stat -c %s "$lp" 2>/dev/null || echo 0) B)"
            printf '%s\n' "$clean" | grep -aiE 'error|failed|abort|nan' | grep -av 'error_msg\|no errors' | head -8 | sed 's/^/  ! /'
            if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    qwen4_ppl_gaudi)
        chunks=${1:-2}; ctx=${2:-64}; mode=${3:-kld}; base=${4:-cpu}; tag=${5:-}
        if [ "$#" -ge 5 ]; then shift 5; else shift 4; fi
        extra="$*"
        [ -n "$tag" ] && tag="_$tag"
        [ -f "$M_Q4" ] || { echo "missing model $M_Q4"; exit 2; }
        corpus=/mnt/build_gaudi/h1363_ppl_corpus.txt
        log="$OUT/h1408_qwen4_ppl_gaudi${tag}.${REV}.log"
        lp="$OUT/h1408_qwen4_${base}.logits"
        kld_args=""
        case "$mode" in
            kld)  kld_args="--kl-divergence --kl-divergence-base $lp" ;;
            save) kld_args="--save-all-logits $OUT/h1408_qwen4_gaudi.logits" ;;
        esac
        envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1 $extra"
        hdr "$log" "qwen4_ppl_gaudi $chunks $ctx $mode $base"
        lm="dio"; case "$tag" in *mmap*) lm="mmap" ;; esac
        # -nkvo: the qwen4exp KV cache is written with SET_ROWS (I64 row ids)
        # into a view of the cache; the Gaudi backend does not claim that
        # device-cache SET_ROWS (P1b SET_ROWS is host-buft only), and the
        # scheduler asserts when an in-place view's cache is on a backend that
        # refuses the op (without -nkvo graph reserve aborts in
        # ggml_backend_sched_split_graph). With -nkvo the cache lives on the
        # CPU host and the experts stay on GAUDI0.
        echo "cmd: ./llama-perplexity -m $M_Q4 -f $corpus -c $ctx -b $ctx --chunks $chunks -ngl 99 -nkvo -lm $lm $kld_args -v" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./llama-perplexity -m "$M_Q4" -f "$corpus" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 99 -nkvo -lm "$lm" \
            $kld_args -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        ppl=$(printf '%s\n' "$clean" | grep -aE '^ *Final estimate: PPL' | tail -1)
        kld_lines=$(printf '%s\n' "$clean" | grep -aE '^ *chunk +PPL|^ +[0-9]+ +[0-9]+\.[0-9]+|^Mean PPL\(Q\) |^Mean    KLD:' | tr '\n' ' ')
        [ -z "$ppl" ] && ppl=$(printf '%s\n' "$clean" | grep -aE '^Mean PPL\(Q\) ' | tail -1)
        [ -z "$ppl" ] && ppl=$(printf '%s\n' "$clean" | grep -aE '^ +[0-9]+ +[0-9]+\.[0-9]+' | tail -1)
        pass=1; [ "$rc" = 0 ] || pass=0; [ -n "$ppl" ] || pass=0
        [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
        printf '%s\n' "$ppl $kld_lines" | grep -aqiE 'nan|inf' && pass=0
        {
            echo "--- END qwen4_ppl_gaudi rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  $ppl"
            [ -n "$kld_lines" ] && echo "  table: $kld_lines"
            echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) moe-ids=$(grep -ac 'moe-ids' "$log" || true)"
            printf '%s\n' "$clean" | grep -aE 'L10 census|L10 pass cache FINAL|model buffer size|memory breakdown|GAUDI0 \(HL225\)' | tail -8 | sed 's/^/  /'
            printf '%s\n' "$clean" | grep -aiE 'error|failed|abort' | grep -av 'error_msg\|no errors\|set_abort_callback' | head -8 | sed 's/^/  ! /'
            if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    qwen4_bench)
        arm=${1:-gaudi}; shift || true; extra="$*"; [ -n "$extra" ] && tag="_$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')" || tag=""
        [ -f "$M_Q4" ] || { echo "missing model $M_Q4"; exit 2; }
        log="$OUT/h1408_qwen4_bench_${arm}${tag}.${REV}.log"
        envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1 $extra"; ngl=99
        [ "$arm" = cpu ] && { envs=""; ngl=0; }
        hdr "$log" "qwen4_bench $arm"
        kvopt=""; [ "$arm" != cpu ] && kvopt="-nkvo 1"
        echo "cmd: ./llama-bench -m $M_Q4 -p 512 -n 128 -r 3 -ngl $ngl $kvopt -lm dio -v" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./llama-bench -m "$M_Q4" -p 512 -n 128 -r 3 -ngl "$ngl" $kvopt -lm dio -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        rows=$(printf '%s\n' "$clean" | grep -aE 'pp512|tg128' | tail -4)
        pass=1; [ "$rc" = 0 ] || pass=0; [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
        grep -aq 'pp512' <<<"$rows" || pass=0
        {
            echo "--- END qwen4_bench rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            printf '%s\n' "$rows" | sed 's/^/  /'
            echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true)"
            printf '%s\n' "$clean" | grep -aE 'model buffer size|L10 pass cache FINAL' | tail -5 | sed 's/^/  /'
            if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    small_ppl_cpu)
        model=$1; chunks=$2; ctx=$3; lm=$4; tag=${5:-}
        [ -n "$tag" ] && tag="_$tag"
        m="models/$model"; [ -f "$m" ] || { echo "missing model $m"; exit 2; }
        corpus=/mnt/build_gaudi/h1363_ppl_corpus.txt
        log="$OUT/h1408_small_${model%.gguf}_cpu${tag}.${REV}.log"
        lp="$OUT/h1408_small_${model%.gguf}_cpu.logits"
        hdr "$log" "small_ppl_cpu $model $chunks $ctx $lm"
        echo "cmd: ./llama-perplexity -m $m -f $corpus -c $ctx -b $ctx --chunks $chunks -ngl 0 -dev none -lm $lm --save-all-logits $lp -v" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_LAUNCH=hlthunk \
            ./llama-perplexity -m "$m" -f "$corpus" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 0 -dev none -lm "$lm" \
            --save-all-logits "$lp" -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        ppl=$(printf '%s\n' "$clean" | grep -aE 'Final estimate: PPL' | tail -1)
        {
            echo "--- END small_ppl_cpu rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  $ppl"
            echo "  logits: $lp ($(stat -c %s "$lp" 2>/dev/null || echo 0) B)"
            echo "  gate: $([ "$rc" = 0 ] && [ -n "$ppl" ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    small_ppl_gaudi)
        model=$1; chunks=$2; ctx=$3; nkvo=$4; tag=${5:-}
        [ "$#" -ge 5 ] && shift 5 || shift 4
        extra="$*"
        [ -n "$tag" ] && tag="_$tag"
        m="models/$model"; [ -f "$m" ] || { echo "missing model $m"; exit 2; }
        corpus=/mnt/build_gaudi/h1363_ppl_corpus.txt
        log="$OUT/h1408_small_${model%.gguf}_gaudi${tag}.${REV}.log"
        lp="$OUT/h1408_small_${model%.gguf}_cpu.logits"
        kvopt=""; [ "$nkvo" = 1 ] && kvopt="-nkvo"
        envs="GGML_GAUDI_CLAIM_TRACE=1 $extra"
        hdr "$log" "small_ppl_gaudi $model $chunks $ctx nkvo=$nkvo"
        echo "cmd: ./llama-perplexity -m $m -f $corpus -c $ctx -b $ctx --chunks $chunks -ngl 99 $kvopt -lm dio --kl-divergence --kl-divergence-base $lp -v" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./llama-perplexity -m "$m" -f "$corpus" -c "$ctx" -b "$ctx" --chunks "$chunks" -ngl 99 $kvopt -lm dio \
            --kl-divergence --kl-divergence-base "$lp" -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        stats=$(printf '%s\n' "$clean" | grep -aE 'Mean PPL\(Q\) +:|Mean PPL\(base\) +:|Mean    KLD:|Mean PPL\(Q\)/PPL\(base\) +:' | tr '\n' ' ')
        {
            echo "--- END small_ppl_gaudi rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  stats: ${stats:-(none)}"
            printf '%s\n' "$clean" | grep -aE 'L10 census|L10 pass cache FINAL' | tail -3 | sed 's/^/  /'
            if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$rc" = 0 ] && [ -n "$stats" ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    small_bench)
        model=$1; arm=$2; nkvo=$3; p=$4; n=$5; tag=${6:-}
        [ -n "$tag" ] && tag="_$tag"
        m="models/$model"; [ -f "$m" ] || { echo "missing model $m"; exit 2; }
        log="$OUT/h1408_small_${model%.gguf}_bench_${arm}${tag}.${REV}.log"
        ngl=99; kvopt=""; [ "$nkvo" = 1 ] && kvopt="-nkvo 1"; envs="GGML_GAUDI_CLAIM_TRACE=1"; devopt=""
        [ "$arm" = cpu ] && { ngl=0; kvopt=""; envs=""; devopt="-dev none"; }
        hdr "$log" "small_bench $model $arm"
        echo "cmd: ./llama-bench -m $m -p $p -n $n -r 3 -ngl $ngl $devopt $kvopt -lm dio -v" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$MODEL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./llama-bench -m "$m" -p "$p" -n "$n" -r 3 -ngl "$ngl" $devopt $kvopt -lm dio -v </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        rows=$(printf '%s\n' "$clean" | grep -aE "pp$p|tg$n" | tail -4)
        {
            echo "--- END small_bench rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            printf '%s\n' "$rows" | sed 's/^/  /'
            echo "  gate: $([ "$rc" = 0 ] && [ "$FAULT" = 0 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    moe_graph_ops)
        tag=${1:-ops}; shift || true
        run_battery graphops "$tag" "GGML_GAUDI_MUL_MAT_ID=1" 'MUL_MAT_ID_FUSION,MUL_MAT_ID_SHARED,ADD_ID,GET_ROWS,SOFT_MAX,ARGSORT,TOP_K,SUM_ROWS,SCALE_BIAS,CLAMP,DIV,CONT'
        ;;
    # ---- Item 1 prefill route cells: one perf case + dense control --------
    cellpair)
        wt=$1; N=$2; K=$3; n_tok=$4; n_used=$5; n_expert=$6
        tc=$(type_code "$wt") && tn=$(type_tname "$wt") || { echo "bad type $wt"; exit 2; }
        base_id="moeid_${tn}_${N}x${K}_nt${n_tok}_nu${n_used}_ne${n_expert}"
        id_cf="$OUT/h1408_${base_id}.cases"
        mmid_line "$tc" "$K" "$N" "$n_tok" "$n_used" "$n_expert" "$n_used" 0 >"$id_cf"
        env="GGML_GAUDI_MUL_MAT_ID=1"; [ "$tc" = 43 ] && env="$env GGML_GAUDI_FP8=1"
        [ "$wt" = q4_0 ] && env="$env GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_KXN=0"
        run_perf_case "$base_id" "$id_cf" "$env"
        id_us=$PERF_US id_pass=$PERF_PASS
        rows_d=$(( N * n_used ))
        dtc=$tc dtn=$tn dnote=""
        if [ "$tc" = 1 ] && [ "$n_tok" -gt 8 ]; then dtc=30; dtn=bf16; dnote="dense=bf16(f16>8unclaimed)"; fi
        d_cf="$OUT/h1408_dense_${dtn}_${rows_d}x${K}_nt${n_tok}.cases"
        dense_line "$dtc" "$K" "$rows_d" "$n_tok" >"$d_cf"
        denv=""; [ "$dtc" = 43 ] && denv="GGML_GAUDI_FP8=1"
        [ "$wt" = q4_0 ] && denv="$denv GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_KXN=0"
        run_perf_case "dense_${dtn}_${rows_d}x${K}_nt${n_tok}" "$d_cf" "$denv"
        d_us=$PERF_US d_pass=$PERF_PASS ratio=NA
        [ -n "$id_us" ] && [ -n "$d_us" ] && [ "$d_us" != 0 ] && ratio=$(awk -v a="$id_us" -v b="$d_us" 'BEGIN{printf "%.3f", a/b}')
        echo -e "$wt\t${N}x${K}\t$n_tok\t$n_used\t$n_expert\t$id_us\t$id_pass\t$d_us\t$d_pass\t$ratio" | tee -a "$OUT/h1408_cells_prefill.${REV}.txt"
        ;;
    cells_prefill)
        set_=${1:-A}; N=$2; K=$3; types=${4:-"q4_0 f16 f8"}
        tab="$OUT/h1408_cells_prefill_${set_}.${REV}.txt"
        printf 'type\tshape\tn_tok\tn_used\tn_expert\tid_us\tid_pass\tdense_us\tdense_pass\tloop_over_dense\n' >"$tab"
        rc=0
        declare -A dense_cache=()
        for wt in $types; do
            for n in 64 128 256 512; do
                for nu in 1 2 4 8; do
                    for ne in 8 64 128; do
                        # filter: small = n_used {1,2,8} x n_expert {8,128}
                        if [ "$set_" = small ] && { [ "$nu" = 4 ] || [ "$ne" = 64 ]; }; then continue; fi
                        tc=$(type_code "$wt"); tn=$(type_tname "$wt")
                        base_id="moeid_${tn}_${N}x${K}_nt${n}_nu${nu}_ne${ne}"
                        cf="$OUT/h1408_${base_id}.cases"
                        mmid_line "$tc" "$K" "$N" "$n" "$nu" "$ne" "$nu" 0 >"$cf"
                        env="GGML_GAUDI_MUL_MAT_ID=1"; [ "$tc" = 43 ] && env="$env GGML_GAUDI_FP8=1"
                        [ "$wt" = q4_0 ] && env="$env GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_KXN=0"
                        run_perf_case "$base_id" "$cf" "$env" >/dev/null
                        id_us=$PERF_US; id_pass=$PERF_PASS
                        rows_d=$(( N * nu ))
                        dtc=$tc dtn=$tn dnote=""
                        if [ "$tc" = 1 ] && [ "$n" -gt 8 ]; then dtc=30; dtn=bf16; dnote="dense=bf16"; fi
                        dkey="${dtc}_${rows_d}_${K}_${n}"
                        if [ -z "${dense_cache[$dkey]:-}" ]; then
                            d_cf="$OUT/h1408_dense_${dtn}_${rows_d}x${K}_nt${n}.cases"
                            dense_line "$dtc" "$K" "$rows_d" "$n" >"$d_cf"
                            denv=""; [ "$dtc" = 43 ] && denv="GGML_GAUDI_FP8=1"
                            [ "$wt" = q4_0 ] && denv="$denv GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_KXN=0"
                            run_perf_case "dense_${dtn}_${rows_d}x${K}_nt${n}" "$d_cf" "$denv" >/dev/null
                            dense_cache[$dkey]="$PERF_US $PERF_PASS"
                        fi
                        d_us=${dense_cache[$dkey]%% *}; d_pass=${dense_cache[$dkey]##* }
                        ratio=NA; [ -n "$id_us" ] && [ -n "$d_us" ] && [ "$d_us" != 0 ] && ratio=$(awk -v a="$id_us" -v b="$d_us" 'BEGIN{printf "%.3f", a/b}')
                        printf '%s\t%sx%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$wt" "$N" "$K" "$n" "$nu" "$ne" "$id_us" "$id_pass" "$d_us" "$d_pass" "$ratio" | tee -a "$tab"
                        if [ "$id_pass" != 1 ] || [ "$d_pass" != 1 ]; then echo "cell failed $wt $N x $K nt=$n nu=$nu ne=$ne"; return 1; fi
                    done
                done
            done
        done
        echo "table: $tab"
        ;;
    fixture_ppl_cpu) arm_fixture_ppl_cpu "$@" ;;
    fixture_ppl_gaudi) arm_fixture_ppl_gaudi "$@" ;;
    *)
        echo "usage: h1408_probe.sh smoke | mmid_qtypes [tag] | mmid_battery [tag] [K=V..] | addid_battery [tag] | f8battery [tag] | dense_flagless [tag] | dense_f8 [tag] | fixture_ppl_cpu <fixture> <chunks> <ctx> [tag] | fixture_ppl_gaudi <fixture> <chunks> <ctx> <kld|plain> [tag] [K=V..] | fixture_bench <fixture> <cpu|gaudi>" >&2
        exit 2 ;;
esac
exit 0
