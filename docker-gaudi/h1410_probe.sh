#!/bin/bash
# h1410 -- MoE MUL_MAT_ID dispatch overhead: host-path breakdown, one-pass
# batching cells (decode + prefill + dense controls), batteries, model bench.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1410-gaudi2-moe-dispatch-overhead-handover.md
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1410_probe.sh <arm> [...]
#
# ARMS
#   smoke                         strings / ELFs / fixtures check
#   prof                          host breakdown: F8/F16/Q4_0, 8 active experts,
#                                 2048x2048 nu8 ne8 n_tok 1/64/512 + target n=1
#                                 shapes (2048x2048, 17408x5120 nu2 ne8)
#   prof_cell <type> <N> <K> <n_tok> <nu> <ne> [tag] [K=V..]
#                                 one timing-on MUL_MAT_ID cell (breakdown row)
#   cells_decode [tag]            decode n=1 cells + dense controls (h1407 grid
#                                 + Q4_0)
#   cells_prefill [tag]           prefill Q4_0 512x2048 nu 1/2/8 nt 64..512 +
#                                 F8/F16 sampled cells (+ dense controls)
#   cellpair <type> <N> <K> <n_tok> <nu> <ne> [tag] [K=V..]
#                                 one ID + dense control + timing run
#   battery_mmid / battery_addid / battery_dense_flagless / battery_dense_f8
#   bench_fullf8 [p n tag]        llama-bench full-F8 fixture (MUL_MAT_ID=1 FP8=1
#                                 WEIGHT_ON_DEVICE=1, -lm mmap)
#   bench_mixed [p n tag]         llama-bench mixed fixture (-lm mmap)
#   bench_q4ref [p n tag]         llama-bench Q4 ref (-lm dio)
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1410: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1410"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./test-backend-ops ./libggml-gaudi.so ./llama-cli ./llama-bench ./llama-perplexity"
CELL_TIMEOUT="${H1410_CELL_TIMEOUT:-900}"
BAT_TIMEOUT="${H1410_BAT_TIMEOUT:-3600}"
MODEL_TIMEOUT="${H1410_MODEL_TIMEOUT:-5400}"
F_FULLF8="${H1410_FULLF8:-/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf}"
F_MIXED="${H1410_MIXED:-/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf}"
M_Q4="${H1410_Q4:-models/Qwen4-35B-A3B-q4.gguf}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1410: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for b in ./test-backend-ops ./llama-cli ./llama-bench ./llama-perplexity; do
    [ -x "$b" ] || { echo "h1410: missing executable $b in /mnt/build_gaudi" >&2; exit 1; }
done

scan_log() {
    local log=$1
    FAULT=0; grep -aqE "$FAULT_RE" "$log" && FAULT=1
    MOCK=0; grep -aq 'MOCK launcher' "$log" && MOCK=1
}

hdr() {
    local log=$1 tag=$2
    {
        echo "=== h1410 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
}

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
type_tname() {
    case "$1" in
        f32|F32) echo f32 ;; f16|F16) echo f16 ;; q4_0|Q4_0) echo q4_0 ;;
        q8_0|Q8_0) echo q8_0 ;; q4_k|Q4_K) echo q4_k ;; q5_k|Q5_K) echo q5_k ;;
        q6_k|Q6_K) echo q6_k ;; iq4_xs|IQ4_XS) echo iq4_xs ;; bf16|BF16) echo bf16 ;;
        mxfp4|MXFP4) echo mxfp4 ;; f8|f8_e4m3|F8) echo f8_e4m3 ;; *) return 1 ;;
    esac
}

# Generic test-file MUL_MAT_ID line (h1407/h1408 form). gran 0 = no scale,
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

run_battery() {
    local name=$1 tag=$2 envs=$3 flt=$4 pflt=${5:-}
    local log="$OUT/h1410_${name}_${tag}.${REV}.log"
    local cmd="./test-backend-ops test -b GAUDI0 -o '$flt'"
    [ -n "$pflt" ] && cmd="$cmd -p '$pflt'"
    {
        echo "=== h1410 $name $tag @ rev=$REV $(date -u +%FT%TZ) ==="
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
    local ns_txt="$OUT/h1410_notsup_${name}_${tag}.${REV}.txt" fl_txt="$OUT/h1410_fail_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a 'not supported' >"$ns_txt" 2>/dev/null || true
    printf '%s\n' "$clean" | grep -aE '\): .*FAIL$' >"$fl_txt" 2>/dev/null || true
    local errs_txt="$OUT/h1410_errdbg_${name}_${tag}.${REV}.txt"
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
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BAT_PASS=$pass
    return 0
}

# run_perf_case <tag> <casesfile> <envs> : sets PERF_US, PERF_PASS, and the
# moe timing fields (TIMING_ON=1 runs print the breakdown line into the log).
run_perf_case() {
    local tag=$1 cf=$2 envs=$3
    local log="$OUT/h1410_${tag}.${REV}.log"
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
    PERF_LOG="$log"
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

# parse the h1410 moe op breakdown line into MOE_* shell vars
parse_moe_timing() {
    local log=$1
    local l
    l=$(grep -a '\[gaudi-timing\] --- moe op:' "$log" | tail -1 | tr -d '\r')
    MOE_LINE="$l"
    MOE_OPS=$(printf '%s\n' "$l" | sed -nE 's/.*--- moe op: ([0-9]+) ops.*/\1/p')
    MOE_USOP=$(printf '%s\n' "$l" | sed -nE 's/.*ops, ([0-9.]+) us\/op \(.*/\1/p')
    MOE_CH=$(printf '%s\n' "$l" | sed -nE 's/.*chunks\/op ([0-9.]+),.*/\1/p')
    MOE_PS=$(printf '%s\n' "$l" | sed -nE 's/.*passes\/op ([0-9.]+),.*/\1/p')
    MOE_GA=$(printf '%s\n' "$l" | sed -nE 's/.*gathers\/op ([0-9.]+),.*/\1/p')
    MOE_SC=$(printf '%s\n' "$l" | sed -nE 's/.*scatters\/op ([0-9.]+)\).*/\1/p')
    MOE_ES=$(printf '%s\n' "$l" | sed -nE 's/.*\| entry_sync ([0-9.]+),.*/\1/p')
    MOE_RD=$(printf '%s\n' "$l" | sed -nE 's/.*entry_sync [0-9.]+, read ([0-9.]+),.*/\1/p')
    MOE_UP=$(printf '%s\n' "$l" | sed -nE 's/.*read [0-9.]+, upload ([0-9.]+),.*/\1/p')
    MOE_GAUS=$(printf '%s\n' "$l" | sed -nE 's/.*upload [0-9.]+, gather ([0-9.]+),.*/\1/p')
    MOE_RT=$(printf '%s\n' "$l" | sed -nE 's/.*gather [0-9.]+, route ([0-9.]+),.*/\1/p')
    MOE_SCUS=$(printf '%s\n' "$l" | sed -nE 's/.*route [0-9.]+, scatter ([0-9.]+),.*/\1/p')
    MOE_ZR=$(printf '%s\n' "$l" | sed -nE 's/.*scatter [0-9.]+, zero ([0-9.]+),.*/\1/p')
    MOE_XS=$(printf '%s\n' "$l" | sed -nE 's/.*zero [0-9.]+, exit_sync ([0-9.]+) us\/op.*/\1/p')
    local b
    b=$(grep -a '\[gaudi-timing\] build ' "$log" | tail -1 | tr -d '\r')
    MOE_BUILD=$(printf '%s\n' "$b" | sed -nE 's/.*\( *([0-9.]+) us\/call, ([0-9]+) calls\).*/\1 \2/p')
    b=$(grep -a '\[gaudi-timing\] stage ' "$log" | tail -1 | tr -d '\r')
    MOE_STAGE=$(printf '%s\n' "$b" | sed -nE 's/.*\( *([0-9.]+) us\/call, ([0-9]+) calls\).*/\1 \2/p')
}

env_for_type() {
    local wt=$1 base="GGML_GAUDI_MUL_MAT_ID=1"
    [ "$wt" = f8 ] && base="$base GGML_GAUDI_FP8=1"
    [ "$wt" = q4_0 ] && base="$base GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_KXN=0"
    echo "$base"
}

# prof_cell <wt> <N> <K> <n_tok> <nu> <ne> [extra env ..]
prof_cell() {
    local wt=$1 N=$2 K=$3 n_tok=$4 nu=$5 ne=$6
    shift 6
    local extra="$*"
    local tc tn
    tc=$(type_code "$wt") && tn=$(type_tname "$wt") || { echo "bad type $wt"; return 1; }
    local tag="prof_${tn}_${N}x${K}_nt${n_tok}_nu${nu}_ne${ne}"
    local cf="$OUT/h1410_${tag}.cases"
    mmid_line "$tc" "$K" "$N" "$n_tok" "$nu" "$ne" "$nu" 0 >"$cf"
    local envs="$(env_for_type "$wt") GGML_GAUDI_LAUNCH_TIMING=1 $extra"
    run_perf_case "$tag" "$cf" "$envs"
    parse_moe_timing "$PERF_LOG"
    PROPERF_US=$PERF_US; PROPERF_PASS=$PERF_PASS
    {
        echo "PROF $wt ${N}x${K} nt=$n_tok nu=$nu ne=$ne: us/run=${PERF_US:-none} gate=$([ "$PERF_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  $MOE_LINE"
        echo "  build_us_per_call/n=${MOE_BUILD:-NA} stage_us_per_call/n=${MOE_STAGE:-NA}"
    } | tee -a "$OUT/h1410_prof.${REV}.txt"
}

arm_prof() {
    local tab="$OUT/h1410_prof.${REV}.txt"
    printf 'type\tshape\tn_tok\tnu\tne\tus_per_run\tops\tchunks/op\tpasses/op\tgathers/op\tscatters/op\tentry_sync\tread\tupload\tgather\troute\tscatter\tzero\texit_sync\tbuild_us_call/n\tstage_us_call/n\tgate\n' >"$tab"
    for wt in f8 f16 q4_0; do
        for nt in 1 64 512; do
            prof_cell "$wt" 2048 2048 "$nt" 8 8
        done
    done
    # target n=1 shapes (nu2 ne8)
    prof_cell f8 2048 2048 1 2 8
    prof_cell f8 17408 5120 1 2 8
    prof_cell f16 2048 2048 1 2 8
    prof_cell q4_0 512 2048 64 8 128
}

# run_pair <wt> <N> <K> <n_tok> <nu> <ne> [tag] [extra env ..]
# sets ROW_* ; appends one row to $tab if TAB is set.
run_pair() {
    local wt=$1 N=$2 K=$3 n_tok=$4 nu=$5 ne=$6
    shift 6
    local tag="" extra=""
    if [ "$#" -ge 1 ]; then tag=$1; shift; fi
    [ "$#" -ge 1 ] && extra="$*"
    local tc tn
    tc=$(type_code "$wt") && tn=$(type_tname "$wt") || { echo "bad type $wt"; return 1; }
    local base="moeid_${tn}_${N}x${K}_nt${n_tok}_nu${nu}_ne${ne}"
    local id_cf="$OUT/h1410_${base}.cases"
    mmid_line "$tc" "$K" "$N" "$n_tok" "$nu" "$ne" "$nu" 0 >"$id_cf"
    local id_env="$(env_for_type "$wt") $extra"
    run_perf_case "$base" "$id_cf" "$id_env"
    local id_us=$PERF_US id_pass=$PERF_PASS id_log=$PERF_LOG
    # timing-on rerun of the ID cell (breakdown buckets)
    run_perf_case "${base}_timing" "$id_cf" "$id_env GGML_GAUDI_LAUNCH_TIMING=1"
    local rb_us=$PERF_US rb_pass=$PERF_PASS
    parse_moe_timing "$PERF_LOG"
    # dense control: rows = nu*N, same K, same n_tok, same route env
    local rows_d=$(( N * nu ))
    local dtc=$tc dtn=$tn dnote=""
    if [ "$tc" = 1 ] && [ "$n_tok" -gt 8 ]; then dtc=30; dtn=bf16; dnote="dense=bf16"; fi
    local d_cf="$OUT/h1410_dense_${dtn}_${rows_d}x${K}_nt${n_tok}.cases"
    local d_tag="dense_${dtn}_${rows_d}x${K}_nt${n_tok}"
    dense_line "$dtc" "$K" "$rows_d" "$n_tok" >"$d_cf"
    local d_env=""
    [ "$dtc" = 43 ] && d_env="GGML_GAUDI_FP8=1"
    [ "$wt" = q4_0 ] && d_env="$d_env GGML_GAUDI_Q4_F16_COPY=0 GGML_GAUDI_Q4_KXN=0"
    run_perf_case "$d_tag" "$d_cf" "$d_env $extra"
    local d_us=$PERF_US d_pass=$PERF_PASS d_log=$PERF_LOG
    local ratio=NA
    if [ -n "$id_us" ] && [ -n "$d_us" ] && [ "$d_us" != 0 ]; then
        ratio=$(awk -v a="$id_us" -v b="$d_us" 'BEGIN{printf "%.3f", a/b}')
    fi
    ROW_ID_US=$id_us; ROW_ID_PASS=$id_pass; ROW_RB_US=$rb_us
    ROW_D_US=$d_us; ROW_D_PASS=$d_pass; ROW_RATIO=$ratio
    ROW_MOE_LINE=$MOE_LINE
    ROW_CH=$MOE_CH; ROW_PS=$MOE_PS; ROW_GA=$MOE_GA; ROW_SC=$MOE_SC
    ROW_ES=$MOE_ES; ROW_RD=$MOE_RD; ROW_UP=$MOE_UP; ROW_GAUS=$MOE_GAUS
    ROW_RT=$MOE_RT; ROW_SCUS=$MOE_SCUS; ROW_ZR=$MOE_ZR; ROW_XS=$MOE_XS
    ROW_BUILD=$MOE_BUILD; ROW_STAGE=$MOE_STAGE; ROW_EXTRA="$dnote $extra"
    ROW_ID_LOG=$id_log; ROW_D_LOG=$d_log
    if [ -n "${TAB:-}" ]; then
        printf '%s\t%sx%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$wt" "$N" "$K" "$n_tok" "$nu" "$ne" "${id_us:-none}" "$([ "$id_pass" = 1 ] && echo PASS || echo FAIL)" \
            "${rb_us:-none}" "${d_us:-none}" "$([ "$d_pass" = 1 ] && echo PASS || echo FAIL)" "$ratio" \
            "${MOE_CH:-NA}" "${MOE_PS:-NA}" "${MOE_GA:-NA}" "${MOE_SC:-NA}" \
            "${MOE_ES:-NA}" "${MOE_RD:-NA}" "${MOE_UP:-NA}" "${MOE_GAUS:-NA}" "${MOE_RT:-NA}" "${MOE_SCUS:-NA}" \
            "${MOE_ZR:-NA}" "${MOE_XS:-NA}" "${MOE_BUILD:-NA}" "${MOE_STAGE:-NA}" "${ROW_EXTRA:-}" | tee -a "$TAB"
    else
        echo "PAIR $wt ${N}x${K} nt=$n_tok nu=$nu ne=$ne: id=${id_us:-none} (rb=$rb_us) dense=${d_us:-none} ratio=$ratio"
        echo "  $MOE_LINE"
    fi
    { echo "  id_log: $ROW_ID_LOG"; echo "  dense_log: $ROW_D_LOG"; } >>"$TAB" 2>/dev/null || true
    [ "$id_pass" = 1 ] && [ "$d_pass" = 1 ] && [ "$rb_pass" = 1 ]
}

header_cells() {
    printf 'type\tshape\tn_tok\tnu\tne\tid_us\tid_gate\trb_us\tdense_us\tdense_gate\tratio\tchunks/op\tpasses/op\tgathers/op\tscatters/op\tentry_sync\tread\tupload\tgather\troute\tscatter\tzero\texit_sync\tbuild_us_call/n\tstage_us_call/n\textra\n' >"$1"
}

arm_cells_decode() {
    local tag=${1:-}
    local ts=""; [ -n "$tag" ] && ts="_$tag"
    TAB="$OUT/h1410_cells_decode${ts}.${REV}.txt"
    header_cells "$TAB"
    local rc=0
    # 17408x5120 nu2 ne8, F8/F16/Q4_0
    for wt in f8 f16 q4_0; do
        run_pair "$wt" 17408 5120 1 2 8 || { rc=1; echo "fail $wt 17408x5120"; return 1; }
    done
    # 5120x5120 nu 1/2/4/8, F8/F16/Q4_0
    for wt in f8 f16 q4_0; do
        for nu in 1 2 4 8; do
            run_pair "$wt" 5120 5120 1 "$nu" 8 || { rc=1; echo "fail $wt 5120x5120 nu=$nu"; return 1; }
        done
    done
    # 2048x2048 nu2 ne 8/64/128, F8/F16/Q4_0
    for wt in f8 f16 q4_0; do
        for ne in 8 64 128; do
            run_pair "$wt" 2048 2048 1 2 "$ne" || { rc=1; echo "fail $wt 2048x2048 ne=$ne"; return 1; }
        done
    done
    echo "table: $TAB"
    return $rc
}

arm_cells_prefill() {
    local tag=${1:-}
    local ts=""; [ -n "$tag" ] && ts="_$tag"
    TAB="$OUT/h1410_cells_prefill${ts}.${REV}.txt"
    header_cells "$TAB"
    # Q4_0 gate/up shape 512x2048 ne128: nu 1/2/8, nt 64/128/256/512
    for wt in q4_0; do
        for nt in 64 128 256 512; do
            for nu in 1 2 8; do
                run_pair "$wt" 512 2048 "$nt" "$nu" 128 || { echo "fail $wt 512x2048 nt=$nt nu=$nu"; return 1; }
            done
        done
    done
    # sampled F8/F16 cells (h1408 table)
    run_pair f8 512 2048 64 8 128 || return 1
    run_pair f8 512 2048 512 8 128 || return 1
    run_pair f16 512 2048 64 8 128 || return 1
    run_pair f8 2048 512 64 8 128 || return 1
    run_pair f16 2048 512 64 8 128 || return 1
    echo "table: $TAB"
    return 0
}

arm_cellpair() {
    local wt=$1 N=$2 K=$3 n_tok=$4 nu=$5 ne=$6
    shift 6
    local tag="" extra=""
    if [ "$#" -ge 1 ]; then tag=$1; shift; fi
    [ "$#" -ge 1 ] && extra="$*"
    local ts=""; [ -n "$tag" ] && ts="_$tag"
    local tab="$OUT/h1410_cellpair${ts}.${REV}.txt"
    [ -f "$tab" ] || header_cells "$tab"
    TAB="$tab"
    run_pair "$wt" "$N" "$K" "$n_tok" "$nu" "$ne" "$tag" "$extra"
}

bench_model() {
    local model=$1 ftag=$2 p=$3 n=$4 lm=$5 tag=$6
    shift 6
    local extra="$*"
    local envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1 $extra"
    [ "$ftag" = qwen4_q4ref ] && envs="GGML_GAUDI_MUL_MAT_ID=1 $extra"
    [ -f "$model" ] || { echo "missing model $model"; exit 2; }
    [ -n "$tag" ] && tag="_$tag"
    local log="$OUT/h1410_bench_${ftag}${tag}.${REV}.log"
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
    [ "$rc" = 0 ] || pass=0; [ "$FAULT" = 0 ] || pass=0; [ "$MOCK" = 0 ] || pass=0
    grep -aq "pp$p" <<<"$rows" || pass=0
    grep -aqE 'Compute error|op not supported|host map failed|error loading model|failed to load model' "$log" && pass=0
    {
        echo "--- END bench $ftag rc=$rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        printf '%s\n' "$rows" | sed 's/^/  /'
        echo "  moe engaged=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true) fp8_planes=$(grep -ac 'fp8 plane' "$log" || true) fp8_moe_mme=$(grep -ac 'fp8 MOE ENGAGED' "$log" || true) fp8_moe_gemv=$(grep -ac 'fp8 MOE GEMV ENGAGED' "$log" || true)"
        printf '%s\n' "$clean" | grep -aE 'model buffer size|L10 pass cache FINAL|L10 census|L10 multicache' | tail -6 | sed 's/^/  /'
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke)
        log="$OUT/h1410_smoke.${REV}.log"
        hdr "$log" "smoke"
        {
            for s in 'moe op:' 'passes/op' 'moe-id: MUL_MAT_ID' 'fp8 plane' 'NATIVE_FP8' 'fp8 MOE ENGAGED'; do
                if grep -aq "$s" ./libggml-gaudi.so 2>/dev/null; then echo "  string present: $s"; else echo "  !! string MISSING: $s"; fi
            done
            for f in kernels/get_rows_f32_gaudi2.o kernels/set_rows_f32_gaudi2.o kernels/fp8_amax_f32_gaudi2.o \
                     kernels/fp8_quant_f32_gaudi2.o kernels/fp8_quant_dyn_f32_gaudi2.o kernels/fp8_epilogue_f32_gaudi2.o \
                     kernels/gemv_f8_e4m3_lanes_gaudi2.o kernels/gemv_q4_0_lanes_tok_zw4_gaudi2.o \
                     kernels/gemv_f16a_gaudi2.o; do
                [ -f "$f" ] && echo "  ELF $(basename $f) $(stat -c %s $f) B" || echo "  !! ELF MISSING $f"
            done
            ls -l "$F_FULLF8" "$F_MIXED" "$M_Q4" 2>&1 | sed 's/^/  /'
            echo "--- END smoke ---"
        } | tee -a "$log" ;;
    prof)
        arm_prof ;;
    prof_cell)
        TAB="$OUT/h1410_prof_cell.${REV}.txt"
        [ -f "$TAB" ] || header_cells "$TAB"
        prof_cell "$@" ;;
    cells_decode)
        arm_cells_decode "$@" ;;
    cells_prefill)
        arm_cells_prefill "$@" ;;
    cellpair)
        arm_cellpair "$@" ;;
    battery_mmid)
        run_battery mmid fp8_on "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT_ID.*'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_addid)
        run_battery addid fp8_off "GGML_GAUDI_MUL_MAT_ID=1" 'ADD_ID'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_dense_flagless)
        run_battery dense_flagless flagless "GGML_GAUDI_FP8=0" 'MUL_MAT'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    battery_dense_f8)
        run_battery dense_f8 fp8_on "GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT' 'type_a=f8_e4m3'
        [ "$BAT_PASS" = 1 ] || exit 1 ;;
    bench_fullf8)
        p=${1:-512}; n=${2:-128}; tag=${3:-}
        if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi
        bench_model "$F_FULLF8" qwen4_fullf8 "$p" "$n" mmap "$tag" "$@" ;;
    bench_mixed)
        p=${1:-512}; n=${2:-128}; tag=${3:-}
        if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi
        bench_model "$F_MIXED" qwen4_mixed "$p" "$n" mmap "$tag" "$@" ;;
    bench_q4ref)
        p=${1:-512}; n=${2:-128}; tag=${3:-}
        if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi
        bench_model "$M_Q4" qwen4_q4ref "$p" "$n" dio "$tag" "$@" ;;
    *)
        echo "usage: h1410_probe.sh smoke | prof | prof_cell <wt> <N> <K> <nt> <nu> <ne> [K=V..] | cells_decode [tag] | cells_prefill [tag] | cellpair <wt> <N> <K> <nt> <nu> <ne> [tag] [K=V..] | battery_mmid | battery_addid | battery_dense_flagless | battery_dense_f8 | bench_fullf8 [p n tag] | bench_mixed [p n tag] | bench_q4ref [p n tag]" >&2
        exit 2 ;;
esac
exit 0
