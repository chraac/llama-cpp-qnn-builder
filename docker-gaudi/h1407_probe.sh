#!/bin/bash
# h1407 -- MoE MUL_MAT_ID / ADD_ID on the card: first dispatch, test-backend-ops
# battery, FP8 MoE (Item 2), rate cells (Item 3).
# Plan: agent-plans/llama.cpp/gaudi/plans/h1407-gaudi2-moe-mulmat-id-card-handover.md
#
# Run INSIDE the device container, ONE arm per invocation:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1407_probe.sh <arm> [...]
#
# ARMS
#   smoke                       first contact for h1407: md5s + required kernel
#                               ELFs + tiny generic MUL_MAT_ID cases (F32 /
#                               F16 / BF16 / F8 with GGML_GAUDI_FP8=1) +
#                               tiny ADD_ID, test mode.
#   mmid_small [tag]            small MUL_MAT_ID battery subset (-p regex m=32/64)
#                               with MUL_MAT_ID=1 FP8=1, one process, timeout 600.
#   mmid_battery [tag] [K=V..]  full `-o 'MUL_MAT_ID.*'` battery (MUL_MAT_ID=1,
#                               FP8=0 by default; later K=V appended to env).
#   f8battery [tag]             F8-only MUL_MAT_ID battery at MUL_MAT_ID=1 FP8=1
#                               (CLAIM_TRACE + PRINT_ERR); summary + ERRDBG file.
#   addid_battery [tag]         `-o ADD_ID` battery at MUL_MAT_ID=1.
#   dense_flagless [tag]        dense `-o MUL_MAT` battery with MUL_MAT_ID unset,
#                               FP8=0 (expect 772/772).
#   dense_f8 [tag]              dense `-o MUL_MAT -p 'type_a=f8_e4m3'` at FP8=1.
#   dense_knob_on [tag]         dense `-o MUL_MAT` at FP8=1 (expect 808/808).
#   cellpair <type> <N> <K> <n_tok> <n_used> <n_expert> [tag] [K=V ...]
#                               one MoE cell: generic MUL_MAT_ID perf case
#                               (dense b_rows = n_used, ids permute 0..n_used-1
#                               per token -> n_used experts x n_tok columns) and
#                               its dense MUL_MAT control (rows = n_used*N,
#                               same K, n_tok). Both + the readback-arms.
#   cells <set> [tag]           cell grids:
#                                 A: 17408x5120, n_expert 8, n_used 2, types
#                                    f8/f16/f32, n_tok {1,4,16,64,512}
#                                 B: 5120x5120, n_expert 8, n_used {1,2,4,8},
#                                    types f8/f16, n_tok {1,16}
#                                 C: 2048x2048, n_expert {8,64,128}, n_used 2,
#                                    types f8/f16, n_tok {1,16}
#                                 each cell writes its dense control and a
#                                 LAUNCH_TIMING readback run (ids share) table.
#   cells_small                 A reduced grid for a quick pass.
#   readback <type> <N> <K> <n_tok> <n_used> <n_expert> [tag]
#                               one timing-on cell run (GGML_GAUDI_LAUNCH_TIMING=1)
#                               printing the [gaudi-timing] moe ids line.
#
# Every arm: rev/md5 header, attestation when the tool prints it, MOCK
# launcher rejected, fault regex checked (a fault ends the arm nonzero).
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1407: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1407"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./test-backend-ops ./libggml-gaudi.so ./kernels/get_rows_f32_gaudi2.o ./kernels/set_rows_f32_gaudi2.o ./kernels/add_f32_gaudi2.o ./kernels/add_f32_tail_gaudi2.o ./kernels/copy_f32_gaudi2.o ./kernels/gemv_f32_gaudi2.o ./kernels/gemv_f16a_gaudi2.o ./kernels/gemv_bf16a_gaudi2.o ./kernels/cast_f32_to_f16_gaudi2.o ./kernels/cast_f32_to_bf16_gaudi2.o ./kernels/fp8_amax_f32_gaudi2.o ./kernels/fp8_quant_f32_gaudi2.o ./kernels/fp8_quant_dyn_f32_gaudi2.o ./kernels/fp8_epilogue_f32_gaudi2.o ./kernels/gemv_f8_e4m3_lanes_gaudi2.o"
CELL_TIMEOUT="${H1407_CELL_TIMEOUT:-600}"
BAT_TIMEOUT="${H1407_BAT_TIMEOUT:-2400}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1407: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for f in kernels/get_rows_f32_gaudi2.o kernels/set_rows_f32_gaudi2.o kernels/add_f32_gaudi2.o \
         kernels/add_f32_tail_gaudi2.o kernels/copy_f32_gaudi2.o kernels/gemv_f32_gaudi2.o \
         kernels/gemv_f16a_gaudi2.o kernels/gemv_bf16a_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o \
         kernels/cast_f32_to_bf16_gaudi2.o kernels/fp8_amax_f32_gaudi2.o kernels/fp8_quant_f32_gaudi2.o \
         kernels/fp8_quant_dyn_f32_gaudi2.o kernels/fp8_epilogue_f32_gaudi2.o \
         kernels/gemv_f8_e4m3_lanes_gaudi2.o; do
    [ -f "$f" ] || { echo "h1407: missing kernel ELF $f -- refusing to run" >&2; exit 1; }
done
[ -x ./test-backend-ops ] || { echo "h1407: missing ./test-backend-ops" >&2; exit 1; }

hdr() {
    local log=$1 tag=$2
    {
        echo "=== h1407 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
}

# type name for the test-file type code (ggml_type_name spelling is accepted
# as input; the line carries the enum code).
type_code() {
    case "$1" in
        f32|F32) echo 0 ;;
        f16|F16) echo 1 ;;
        bf16|BF16) echo 30 ;;
        f8|f8_e4m3|F8) echo 43 ;;
        *) return 1 ;;
    esac
}
type_tname() {
    case "$1" in
        f32|F32) echo f32 ;;
        f16|F16) echo f16 ;;
        bf16|BF16) echo bf16 ;;
        f8|f8_e4m3|F8) echo f8_e4m3 ;;
        *) return 1 ;;
    esac
}

# Generic test-file lines (test_generic_op). N = weight rows (output
# channels), K = contraction, n_tok = tokens, n_used = ids width, n_expert =
# as->ne[2], b_rows = b->ne[1] (divides n_used).
mmid_line() {
    local tc=$1 K=$2 N=$3 n_tok=$4 n_used=$5 n_expert=$6 b_rows=$7 gran=${8:-0}
    # sources: as, b, ids, [scale_as], [scale_b]
    local nsrc=3 s3=""
    if [ "$tc" = 43 ] || [ "$gran" != 0 ]; then
        # scale_as: scalar (gran==3) / [n_as] (1) / [N,n_as] (2)
        if [ "$gran" = 2 ]; then
            s3="0 $N $n_expert 1 1 0 0 0 0"
        elif [ "$gran" = 3 ]; then
            s3="0 1 1 1 1 0 0 0 0"
        else
            s3="0 $n_expert 1 1 1 0 0 0 0"
        fi
        nsrc=4
    fi
    local z16="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    echo "29 0 $N $n_used $n_tok 1 16 $z16 $nsrc $tc $K $N $n_expert 1 0 0 0 0 0 $K $b_rows $n_tok 1 0 0 0 0 26 $n_used $n_tok 1 1 0 0 0 0 $s3 -"
}

dense_line() {
    local tc=$1 K=$2 rows=$3 n_tok=$4
    local nsrc=2 s3=""
    if [ "$tc" = 43 ]; then
        nsrc=3
        s3="0 1 1 1 1 0 0 0 0"   # scalar weight scale
    fi
    local z16="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    echo "28 0 $rows $n_tok 1 1 16 $z16 $nsrc $tc $K $rows 1 1 0 0 0 0 0 $K $n_tok 1 1 0 0 0 0 $s3 -"
}

addid_line() {
    local n_embd=$1 n_expert=$2 n_used=$3 n_tok=$4
    local z16="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
    echo "3 0 $n_embd $n_used $n_tok 1 16 $z16 3 0 $n_embd $n_used $n_tok 1 0 0 0 0 0 $n_embd $n_expert 1 1 0 0 0 0 26 $n_used $n_tok 1 1 0 0 0 0 -"
}

# check_faults <log> -> sets FAULT (0/1) and MOCK (0/1)
scan_log() {
    local log=$1
    FAULT=0; grep -aqE "$FAULT_RE" "$log" && FAULT=1
    MOCK=0; grep -aq 'MOCK launcher' "$log" && MOCK=1
}

# run_file_test <tag> <casesfile> <envs> (test mode)
run_file_test() {
    local tag=$1 cf=$2 envs=$3
    local log="$OUT/h1407_${tag}.${REV}.log"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops test -b GAUDI0 --test-file $cf" >>"$log"
    echo "cases:" >>"$log"; sed 's/^/  /' "$cf" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        $envs ./test-backend-ops test -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    scan_log "$log"
    local clean ok_n fail_n
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    ok_n=$(printf '%s\n' "$clean" | grep -acE '\): OK$' || true)
    fail_n=$(printf '%s\n' "$clean" | grep -acE '\): .*FAIL$' || true)
    local pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fail_n" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "${ok_n:-0}" -ge 1 ] || pass=0
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$MOCK" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  case lines: OK=$ok_n FAIL=$fail_n"
        printf '%s\n' "$clean" | grep -aE '\): (OK|.*FAIL)$|not supported' | sed 's/^/    /' | head -40 >>"$log"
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
    local log="$OUT/h1407_${name}_${tag}.${REV}.log"
    local cmd="./test-backend-ops test -b GAUDI0 -o '$flt'"
    [ -n "$pflt" ] && cmd="$cmd -p '$pflt'"
    {
        echo "=== h1407 $name $tag @ rev=$REV $(date -u +%FT%TZ) ==="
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
    local ns_txt="$OUT/h1407_notsup_${name}_${tag}.${REV}.txt" fl_txt="$OUT/h1407_fail_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a 'not supported' >"$ns_txt" 2>/dev/null || true
    printf '%s\n' "$clean" | grep -aE '\): .*FAIL$' >"$fl_txt" 2>/dev/null || true
    local errs_txt="$OUT/h1407_errdbg_${name}_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a '^\[ERRDBG\]' >"$errs_txt" 2>/dev/null || true
    local n_err max_err n_over_base n_over_5e3
    n_err=$(wc -l <"$errs_txt" | tr -d ' ')
    max_err=$(awk '{if ($2+0 > m) m=$2+0} END {if (m == "") print "NA"; else printf "%.3e", m}' "$errs_txt")
    n_over_base=$(awk '{if ($2+0 > 5e-4) n++} END {print n+0}' "$errs_txt")
    n_over_5e3=$(awk '{if ($2+0 > 5e-3) n++} END {print n+0}' "$errs_txt")
    local moe_n fp8_mme fp8_gemv fp8_planes
    moe_n=$(grep -ac 'moe-id: MUL_MAT_ID .* engaged' "$log" || true)
    fp8_mme=$(grep -ac 'mme-mulmat seam: fp8 MOE ENGAGED' "$log" || true)
    fp8_gemv=$(grep -ac 'mme-mulmat seam: fp8 MOE GEMV ENGAGED' "$log" || true)
    fp8_planes=$(grep -ac 'fp8 plane .* built for' "$log" || true)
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
        echo "  moe: engaged=$moe_n fp8_moe_chunks=$fp8_mme fp8_moe_gemv_chunks=$fp8_gemv planes_built=$fp8_planes"
        echo "  ERRDBG lines=$n_err max_nmse=$max_err over_5e-4=$n_over_base over_5e-3=$n_over_5e3 (file $errs_txt)"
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
    local log="$OUT/h1407_${tag}.${REV}.log"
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
        [ "$MOCK" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  perf line: ${pline:-(none)}"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$PERF_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

# one MoE pair: ID cell + dense control + timing-on readback run.
# run_cell_pair <type> <N> <K> <n_tok> <n_used> <n_expert> [tag] [K=V..]
run_cell_pair() {
    local wt=$1 N=$2 K=$3 n_tok=$4 n_used=$5 n_expert=$6 tag=${7:-}
    [ "$#" -ge 7 ] && shift 7 || shift 6
    local extra="$*"
    local ts=""; [ -n "$tag" ] && ts="_$tag"
    local tc tn
    tc=$(type_code "$wt") && tn=$(type_tname "$wt") || { echo "bad type $wt"; return 1; }
    local base_id="moeid_${tn}_${N}x${K}_nt${n_tok}_nu${n_used}_ne${n_expert}${ts}"
    local id_cf="$OUT/h1407_${base_id}.cases" id_log_tag="${base_id}"
    mmid_line "$tc" "$K" "$N" "$n_tok" "$n_used" "$n_expert" "$n_used" 0 >"$id_cf"
    local id_env="GGML_GAUDI_MUL_MAT_ID=1"
    [ "$tc" = 43 ] && id_env="$id_env GGML_GAUDI_FP8=1"
    # dense control: rows = n_used*N, same K and n_tok (same FLOPs when each
    # token uses n_used experts; the dense weight is n_used*N*K vs the ID's
    # n_expert*N*K). An f16 dense MUL_MAT above 8 tokens is unclaimed by the
    # dense gate (n_tok <= 8), so those rows use a bf16 dense control (same
    # 2-byte weight and MME path); the note is recorded in the table.
    local rows_d=$(( N * n_used ))
    local dtc=$tc dtn=$tn dnote=""
    if [ "$tc" = 1 ] && [ "$n_tok" -gt 8 ]; then
        dtc=30; dtn=bf16; dnote="dense=bf16(f16>8unclaimed)"
    fi
    local d_cf="$OUT/h1407_dense_${dtn}_${rows_d}x${K}_nt${n_tok}${ts}.cases"
    local d_tag="dense_${dtn}_${rows_d}x${K}_nt${n_tok}${ts}"
    dense_line "$dtc" "$K" "$rows_d" "$n_tok" >"$d_cf"
    local d_env=""; [ "$dtc" = 43 ] && d_env="GGML_GAUDI_FP8=1"
    run_perf_case "$id_log_tag" "$id_cf" "$id_env $extra"
    local id_us=$PERF_US id_pass=$PERF_PASS
    run_perf_case "$d_tag" "$d_cf" "$d_env $extra"
    local d_us=$PERF_US d_pass=$PERF_PASS
    # readback share: timing-on rerun of the decode (n_tok == 1) ID cell only
    local rb_cf="$id_cf" rb_us="" moe_line="" e_us=NA r_us=NA x_us=NA
    if [ "$n_tok" = 1 ]; then
        run_perf_case "${id_log_tag}_timing" "$rb_cf" "$id_env GGML_GAUDI_LAUNCH_TIMING=1 $extra"
        rb_us=$PERF_US
        local rb_log="$OUT/h1407_${id_log_tag}_timing.${REV}.log"
        moe_line=$(grep -a '\[gaudi-timing\] --- moe ids:' "$rb_log" | tail -1 | tr -d '\r')
        e_us=$(printf '%s\n' "$moe_line" | sed -E 's/.*entry_sync [0-9]+ calls ([0-9.]+) us\/call.*/\1/')
        r_us=$(printf '%s\n' "$moe_line" | sed -E 's/.*read ([0-9.]+) us\/call.*/\1/')
        x_us=$(printf '%s\n' "$moe_line" | sed -E 's/.*exit_sync [0-9]+ calls ([0-9.]+) us\/call.*/\1/')
        [ -n "$e_us" ] || e_us=NA
        [ -n "$r_us" ] || r_us=NA
        [ -n "$x_us" ] || x_us=NA
    fi
    local share="NA"
    if [ "$e_us" != NA ] && [ "$r_us" != NA ] && [ "$id_us" != "" ] && [ "$id_us" != "0" ]; then
        share=$(awk -v e="$e_us" -v r="$r_us" -v t="$id_us" 'BEGIN{printf "%.1f", 100.0*(e+r)/t}')
    fi
    ROW_ID_US=$id_us; ROW_ID_PASS=$id_pass; ROW_D_US=$d_us; ROW_D_PASS=$d_pass
    ROW_SYNC=$e_us; ROW_READ=$r_us; ROW_EXITSYNC=$x_us; ROW_SHARE=$share; ROW_RB_US=$rb_us
    ROW_EXTRA="$dnote $extra"; ROW_ID_LOG="$OUT/h1407_${id_log_tag}.${REV}.log"; ROW_D_LOG="$OUT/h1407_${d_tag}.${REV}.log"
    return 0
}

cell_table_row() {
    local wt=$1 N=$2 K=$3 n_tok=$4 n_used=$5 n_expert=$6 tab=$7
    printf '%s\t%sx%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$wt" "$N" "$K" "$n_tok" "$n_used" "$n_expert" \
        "${ROW_ID_US:-none}" "$([ "${ROW_ID_PASS:-0}" = 1 ] && echo PASS || echo FAIL)" \
        "${ROW_D_US:-none}" "$([ "${ROW_D_PASS:-0}" = 1 ] && echo PASS || echo FAIL)" \
        "${ROW_SYNC:-NA}" "${ROW_READ:-NA}" "${ROW_EXITSYNC:-NA}" "${ROW_SHARE:-NA}" "${ROW_EXTRA:-}" | tee -a "$tab"
}

arm_cellpair() {
    local wt=$1 N=$2 K=$3 n_tok=$4 n_used=$5 n_expert=$6 tag=${7:-}
    [ "$#" -ge 7 ] && shift 7 || shift 6
    local extra=${1:-}
    local tab="$OUT/h1407_cellpair.${REV}.txt"
    [ -f "$tab" ] || printf 'type\tshape\tn_tok\tn_used\tn_expert\tid_us\tid_gate\tdense_us\tdense_gate\tentry_sync_us\tread_us\texit_sync_us\tread_share_pct\textra\n' >"$tab"
    run_cell_pair "$wt" "$N" "$K" "$n_tok" "$n_used" "$n_expert" "$tag" "$extra"
    cell_table_row "$wt" "$N" "$K" "$n_tok" "$n_used" "$n_expert" "$tab"
    { echo "  id_log: $ROW_ID_LOG"; echo "  dense_log: $ROW_D_LOG"; } | tee -a "$tab"
    [ "${ROW_ID_PASS:-0}" = 1 ] && [ "${ROW_D_PASS:-0}" = 1 ]
}

arm_cells() {
    local set=${1:-all} tag=${2:-}
    local ts=""; [ -n "$tag" ] && ts="_$tag"
    local tab="$OUT/h1407_cells_${set}${ts}.${REV}.txt"
    printf 'type\tshape\tn_tok\tn_used\tn_expert\tid_us\tid_gate\tdense_us\tdense_gate\tentry_sync_us\tread_us\texit_sync_us\tread_share_pct\textra\n' >"$tab"
    local rc=0
    if [ "$set" = all ] || [ "$set" = small ] || [ "$set" = A ]; then
        local ntoks="1 4 16 64 512"; [ "$set" = small ] && ntoks="1 16"
        for wt in f8 f16 bf16 f32; do
            [ "$set" = small ] && [ "$wt" = f32 ] && continue
            for n in $ntoks; do
                # skip the F32 prefill cells: the dense TPC route re-reads the
                # weight per column (no MME F32 path) and would time the
                # dense F32 GEMV, not MoE.
                if [ "$wt" = f32 ] && [ "$n" -gt 16 ]; then continue; fi
                run_cell_pair "$wt" 17408 5120 "$n" 2 8 "$ts" ""
                cell_table_row "$wt" 17408 5120 "$n" 2 8 "$tab"
                if [ "${ROW_ID_PASS:-0}" != 1 ] || [ "${ROW_D_PASS:-0}" != 1 ]; then
                    rc=1; echo "h1407: cells A failed at $wt 17408x5120 n=$n -- stopping"; return 1
                fi
            done
        done
    fi
    if [ "$set" = all ] || [ "$set" = small ] || [ "$set" = B ]; then
        local ntoks="1 16"; [ "$set" = small ] && ntoks="1"
        for wt in f8 f16 bf16; do
            for nu in 1 2 4 8; do
                for n in $ntoks; do
                    run_cell_pair "$wt" 5120 5120 "$n" "$nu" 8 "$ts" ""
                    cell_table_row "$wt" 5120 5120 "$n" "$nu" 8 "$tab"
                    if [ "${ROW_ID_PASS:-0}" != 1 ] || [ "${ROW_D_PASS:-0}" != 1 ]; then
                        rc=1; echo "h1407: cells B failed at $wt 5120x5120 nu=$nu n=$n -- stopping"; return 1
                    fi
                done
            done
        done
    fi
    if [ "$set" = all ] || [ "$set" = small ] || [ "$set" = C ]; then
        local ntoks="1 16"; [ "$set" = small ] && ntoks="1"
        for wt in f8 f16 bf16; do
            for ne in 8 64 128; do
                for n in $ntoks; do
                    run_cell_pair "$wt" 2048 2048 "$n" 2 "$ne" "$ts" ""
                    cell_table_row "$wt" 2048 2048 "$n" 2 "$ne" "$tab"
                    if [ "${ROW_ID_PASS:-0}" != 1 ] || [ "${ROW_D_PASS:-0}" != 1 ]; then
                        rc=1; echo "h1407: cells C failed at $wt 2048x2048 ne=$ne n=$n -- stopping"; return 1
                    fi
                done
            done
        done
    fi
    echo "table: $tab"
    return $rc
}

arm_smoke() {
    local cf="$OUT/h1407_smoke.cases"
    {
        mmid_line 0 32 32 3 2 4 2 0
        mmid_line 1 32 32 3 2 4 1 0
        mmid_line 30 32 32 3 2 4 2 0
        addid_line 32 4 2 3
    } >"$cf"
    run_file_test smoke "$cf" "GGML_GAUDI_MUL_MAT_ID=1"
    local pass=$FILE_PASS
    local log="$OUT/h1407_smoke.${REV}.log"
    {
        echo "  ELF: get_rows $(stat -c %s kernels/get_rows_f32_gaudi2.o) B, set_rows $(stat -c %s kernels/set_rows_f32_gaudi2.o) B"
        for s in 'moe-id: MUL_MAT_ID' 'ggml_get_rows_f32' 'ggml_set_rows_f32' 'GGML_GAUDI_MUL_MAT_ID'; do
            if grep -aq "$s" ./libggml-gaudi.so 2>/dev/null; then echo "  string present: $s"; else echo "  !! string MISSING: $s"; fi
        done
    } | tee -a "$log"

    # F8 E4M3 tiny case: the generic test-file comparator gates at 5e-4 (no
    # NATIVE_FP8 relaxation, only test_mul_mat_id carries it), so judge this
    # one on its ERRDBG vs 5e-3 (the h1403 testcell rule) + the engagement lines.
    local f8cf="$OUT/h1407_smoke_f8.cases" f8log="$OUT/h1407_smoke_f8.${REV}.log"
    mmid_line 43 32 32 3 2 4 2 0 >"$f8cf"
    hdr "$f8log" "smoke_f8"
    echo "cmd: ./test-backend-ops test -b GAUDI0 --test-file $f8cf" >>"$f8log"
    echo "case: $(cat "$f8cf")" >>"$f8log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1 \
        ./test-backend-ops test -b GAUDI0 --test-file "$f8cf" </dev/null >>"$f8log" 2>&1
    local f8rc=$?
    scan_log "$f8log"
    local f8clean nmse f8moe f8gemv f8ok=1
    f8clean=$(sed 's/\x1b\[[0-9;]*m//g' "$f8log" | tr -d '\r')
    nmse=$(printf '%s\n' "$f8clean" | awk '/^\[ERRDBG\]/{if ($2+0 > m) m=$2+0; n++} END{if (n>0) printf "%.9g", m; else print "none"}')
    f8moe=$(grep -ac 'mme-mulmat seam: fp8 MOE ENGAGED' "$f8log" || true)
    f8gemv=$(grep -ac 'mme-mulmat seam: fp8 MOE GEMV ENGAGED' "$f8log" || true)
    [ "$FAULT" = 0 ] || f8ok=0
    [ "$MOCK" = 0 ] || f8ok=0
    grep -aq 'fp8 plane .* built for' "$f8log" || f8ok=0
    awk -v e="$nmse" 'BEGIN{exit !(e+0 >= 0 && e+0 <= 5e-3)}' || f8ok=0
    {
        echo "--- END smoke_f8 rc=$f8rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$f8log" || echo '(none)')"
        echo "  ERRDBG max_nmse=$nmse (gate 5e-3) fp8_moe_chunks=$f8moe fp8_moe_gemv_chunks=$f8gemv"
        if [ "$FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$f8ok" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $f8log"
    } | tee -a "$log"
    local allpass=1
    [ "$pass" = 1 ] && [ "$f8ok" = 1 ] || allpass=0
    {
        echo "--- END smoke ---"
        echo "  gate: $([ "$allpass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    [ "$allpass" = 1 ] || exit 1
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke)
        arm_smoke
        ;;
    mmid_small)
        tag="${1:-small}"; shift || true
        run_battery mmid_small "$tag" "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1" "MUL_MAT_ID" 'm=(32|64),'
        [ "$BAT_PASS" = 1 ] || exit 1
        ;;
    mmid_battery)
        tag="${1:-mnid}"; shift || true
        extra=""; for kv in "$@"; do extra="$extra $kv"; done
        [ "$#" -gt 0 ] && tag="$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')"
        run_battery mmid "$tag" "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_CLAIM_TRACE=1$extra" 'MUL_MAT_ID.*'
        [ "$BAT_PASS" = 1 ] || exit 1
        ;;
    f8battery)
        tag="${1:-fp8_on}"; shift || true
        run_battery f8 "$tag" "GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT_ID.*' 'type_a=f8_e4m3'
        [ "$BAT_PASS" = 1 ] || exit 1
        ;;
    addid_battery)
        tag="${1:-fp8_off}"; shift || true
        run_battery addid "$tag" "GGML_GAUDI_MUL_MAT_ID=1" 'ADD_ID'
        [ "$BAT_PASS" = 1 ] || exit 1
        ;;
    dense_flagless)
        tag="${1:-flagless}"; shift || true
        run_battery dense "$tag" "GGML_GAUDI_FP8=0" 'MUL_MAT'
        [ "$BAT_PASS" = 1 ] || exit 1
        ;;
    dense_f8)
        tag="${1:-fp8_on}"; shift || true
        run_battery dense_f8 "$tag" "GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" 'MUL_MAT' 'type_a=f8_e4m3'
        [ "$BAT_PASS" = 1 ] || exit 1
        ;;
    dense_knob_on)
        tag="${1:-fp8_on}"; shift || true
        run_battery dense_knob "$tag" "GGML_GAUDI_FP8=1" 'MUL_MAT'
        [ "$BAT_PASS" = 1 ] || exit 1
        ;;
    cellpair)
        arm_cellpair "$@"
        ;;
    cells)
        arm_cells "$@"
        ;;
    readback)
        wt=$1 N=$2 K=$3 n_tok=$4 n_used=$5 n_expert=$6 tag=${7:-rb}
        tc=$(type_code "$wt") && tn=$(type_tname "$wt") || { echo "bad type $wt"; exit 2; }
        cf="$OUT/h1407_readback_${tn}_${N}x${K}_nt${n_tok}_nu${n_used}_ne${n_expert}.cases"
        mmid_line "$tc" "$K" "$N" "$n_tok" "$n_used" "$n_expert" "$n_used" 0 >"$cf"
        envs="GGML_GAUDI_MUL_MAT_ID=1 GGML_GAUDI_LAUNCH_TIMING=1"
        [ "$tc" = 43 ] && envs="$envs GGML_GAUDI_FP8=1"
        log="$OUT/h1407_readback_${tn}_${N}x${K}_nt${n_tok}_nu${n_used}_ne${n_expert}.${REV}.log"
        hdr "$log" "readback $tn ${N}x${K} nt=$n_tok nu=$n_used ne=$n_expert"
        echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf" >>"$log"
        echo "env: $envs" >>"$log"
        timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
            $envs ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
        rc=$?
        scan_log "$log"
        pline=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r' | grep -aE 'runs - .* us/run' | head -1)
        moe_line=$(grep -a '\[gaudi-timing\] --- moe ids:' "$log" | tail -1 | tr -d '\r')
        {
            echo "--- END readback rc=$rc ---"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  perf line: ${pline:-(none)}"
            echo "  timing: ${moe_line:-(none)}"
            echo "  gate: $([ "$rc" = 0 ] && [ "$FAULT" = 0 ] && [ "$MOCK" = 0 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        ;;
    *)
        echo "usage: h1407_probe.sh smoke | mmid_small [tag] | mmid_battery [tag] [K=V..] | f8battery [tag] | addid_battery [tag] | dense_flagless [tag] | dense_f8 [tag] | dense_knob_on [tag] | cellpair <type> <N> <K> <n_tok> <n_used> <n_expert> [tag] [K=V..] | cells <set> [tag] | readback <type> <N> <K> <n_tok> <n_used> <n_expert>" >&2
        exit 2
        ;;
esac
exit 0
