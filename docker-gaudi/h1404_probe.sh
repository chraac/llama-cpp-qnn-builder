#!/bin/bash
# h1404 -- FP8 E4M3 TPC GEMV for decode (n = 1): rung + cells.
# Plan: agent-plans/llama.cpp/gaudi/plans/h1404-gaudi2-fp8-tpc-gemv-handover.md
#
# Run INSIDE the device container, ONE arm per invocation (copy this file into
# the build tree first; run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1404_probe.sh <arm> [...]
#
# ARMS
#   smoke                       first contact for h1404: binary/kernel md5 +
#                               ELF presence + one tiny gemv_f8 cell
#                               (N=256 K=64 n=1, full check)
#   cell <N> <K> <n> [K=V ...]  one gaudi-bringup gemv_f8 cell (N output rows,
#                               K contraction, n tokens); extra K=V tokens are
#                               appended to the env (later wins). Log:
#                               $OUT/h1404_f8_<N>x<K>_n<n>[_<tag>].${REV}.log
#   check                       correctness cells (full CPU reference,
#                               GAUDI_F8_CHECK=1): the 7 27B shapes at n=1,
#                               1024x5120 n=4, and the small tail shape
#                               300x36 n=3 (row tail + K tail + 3 tokens).
#                               Table: $OUT/h1404_check.${REV}.txt
#   rate [tag] [K=V ...]        rate sweep: the 7 27B shapes x n {1,2,4,8,16},
#                               GAUDI_F8_CHECK=0 (sampled check rows 0,1,N/2,N-1
#                               per token). Table: $OUT/h1404_rate[_<tag>].${REV}.txt
#   ctrl_f16 [tag]              the f16 GEMV controls on the same 7 shapes at
#                               n=1: gaudi-bringup gemv_perf with
#                               GAUDI_GEMV_KERNEL=gemv_f16a (the shipped wide-act
#                               f16 body) and gemv_f16 (the f16 upconvert body),
#                               24 TPCs. Table: $OUT/h1404_f16[_<tag>].${REV}.txt
#   prod_q4 [tag]               production-cell control: test-backend-ops perf
#                               with a Q4_0 weight [K,N], f32 act [K,1], n=1,
#                               cache ON (the h1363 method) on the 7 shapes.
#   prod_f16 [tag]              same with an F16 weight.
#   ctrl_q4 [tag]               the shipped Q4_0 decode GEMV control on the same
#                               7 shapes at n=1: gaudi-bringup stage_probe
#                               GAUDI_STAGE_BODY=xp (ggml_gemv_q4_0_blk128shuf_xp
#                               on its 512-row staged plane), 24 TPCs.
#                               Table: $OUT/h1404_q4[_<tag>].${REV}.txt
#   item1 [tag]                 check + rate + ctrl_f16 + ctrl_q4 in one
#                               container session (sequential processes).
#
# Every arm: rev/md5 header, device attestation when the tool prints it,
# MOCK launcher rejected, fault regex checked (a fault ends the arm with
# nonzero status), logs pulled by run_device.sh.
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1404: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1404"; mkdir -p "$OUT" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./gaudi-bringup ./test-backend-ops ./libggml-gaudi.so ./kernels/gemv_f8_e4m3_lanes_gaudi2.o ./kernels/gemv_q4_0_blk128shuf_xp_gaudi2.o ./kernels/gemv_f16a_gaudi2.o ./kernels/gemv_f16_gaudi2.o"
SHAPES="17408:5120 5120:17408 5120:6144 10240:5120 12288:5120 6144:5120 1024:5120"
CELL_TIMEOUT="${H1404_CELL_TIMEOUT:-300}"

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1404: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for f in kernels/gemv_f8_e4m3_lanes_gaudi2.o kernels/gemv_q4_0_blk128shuf_xp_gaudi2.o kernels/gemv_f16a_gaudi2.o kernels/gemv_f16_gaudi2.o; do
    [ -f "$f" ] || { echo "h1404: missing kernel ELF $f -- refusing to run" >&2; exit 1; }
done
[ -x ./gaudi-bringup ] || { echo "h1404: missing ./gaudi-bringup" >&2; exit 1; }

hdr() {
    local log=$1 tag=$2
    {
        echo "=== h1404 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
}

# run_f8_cell <N> <K> <n> [extra env] [tag suffix] [check 0|1]
# Sets F8_US F8_WGB F8_RGB F8_WMB F8_RMB F8_CHKOK F8_PASS F8_FAULT F8_MIS F8_EXACT
run_f8_cell() {
    local rows=$1 k=$2 n=$3 extra=${4:-} tag_sfx=${5:-} check=${6:-1}
    local tag="f8_${rows}x${k}_n${n}${tag_sfx}"
    local log="$OUT/h1404_${tag}.${REV}.log"
    hdr "$log" "$tag"
    echo "cmd: ./gaudi-bringup gemv_f8  env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GAUDI_F8_N=$rows GAUDI_F8_K=$k GAUDI_F8_TOK=$n GAUDI_F8_CHECK=$check GAUDI_F8_RUNS=20 GAUDI_F8_WARMUP=5 GGML_GAUDI_TPC_PARTS=24 GGML_GAUDI_TPC_DCORE_MASK=0xF$extra" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
        GGML_GAUDI_LAUNCH=hlthunk GAUDI_F8_N="$rows" GAUDI_F8_K="$k" GAUDI_F8_TOK="$n" \
        GAUDI_F8_CHECK="$check" GAUDI_F8_RUNS=20 GAUDI_F8_WARMUP=5 \
        GGML_GAUDI_TPC_PARTS=24 GGML_GAUDI_TPC_DCORE_MASK=0xF $extra \
        ./gaudi-bringup gemv_f8 </dev/null >>"$log" 2>&1
    local rc=$?
    local med_line chk_line
    med_line=$(grep -a '\[F8 GEMV\] median' "$log" | tail -1)
    chk_line=$(grep -a '\[F8 GEMV CHECK\]' "$log" | tail -1)
    F8_US=$(printf '%s\n' "$med_line" | sed -E 's/.*median ([0-9.]+) us\/run.*/\1/')
    F8_WGB=$(printf '%s\n' "$med_line" | sed -E 's/.*weights [0-9.]+ MB -> ([0-9.]+) GB\/s.*/\1/')
    F8_RGB=$(printf '%s\n' "$med_line" | sed -E 's/.*plane reads [0-9.]+ MB -> ([0-9.]+) GB\/s.*/\1/')
    F8_WMB=$(printf '%s\n' "$med_line" | sed -E 's/.*weights ([0-9.]+) MB.*/\1/')
    F8_RMB=$(printf '%s\n' "$med_line" | sed -E 's/.*plane reads ([0-9.]+) MB.*/\1/')
    F8_MIS=$(printf '%s\n' "$chk_line" | sed -E 's/.*mismatches ([0-9]+).*/\1/')
    F8_EXACT=$(printf '%s\n' "$chk_line" | sed -E 's/.*exact=([0-9]+).*/\1/')
    F8_FAULT=0; grep -aqE "$FAULT_RE" "$log" && F8_FAULT=1
    local mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    local pass_line=0; grep -aq '\[F8 GEMV PASS\]' "$log" && pass_line=1
    local fail_line=0; grep -aq '\[F8 GEMV FAIL\]' "$log" && fail_line=1
    F8_PASS=1
    [ "$rc" = 0 ] || F8_PASS=0
    [ "$F8_FAULT" = 0 ] || F8_PASS=0
    [ "$mock" = 0 ] || F8_PASS=0
    [ "$pass_line" = 1 ] || F8_PASS=0
    [ "$fail_line" = 0 ] || F8_PASS=0
    [ -n "$F8_US" ] || F8_PASS=0
    [ "${F8_MIS:-1}" = 0 ] || F8_PASS=0
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none printed by this tool)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  median line: $med_line"
        echo "  check line: $chk_line"
        if [ "$F8_FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$F8_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

# run_f16_ctrl <body> <N> <K> [tag suffix]
run_f16_ctrl() {
    local body=$1 rows=$2 k=$3 tag_sfx=${4:-}
    local tag="f16_${body}_${rows}x${k}${tag_sfx}"
    local log="$OUT/h1404_${tag}.${REV}.log"
    hdr "$log" "$tag"
    echo "cmd: ./gaudi-bringup gemv_perf  env: GAUDI_GEMV_KERNEL=$body GAUDI_GEMV_N=$rows GAUDI_GEMV_K=$k GAUDI_GEMV_RUNS=20 GAUDI_GEMV_WARMUP=5 GGML_GAUDI_TPC_PARTS=24 GGML_GAUDI_TPC_DCORE_MASK=0xF" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
        GGML_GAUDI_LAUNCH=hlthunk GAUDI_GEMV_KERNEL="$body" GAUDI_GEMV_N="$rows" GAUDI_GEMV_K="$k" \
        GAUDI_GEMV_RUNS=20 GAUDI_GEMV_WARMUP=5 GGML_GAUDI_TPC_PARTS=24 GGML_GAUDI_TPC_DCORE_MASK=0xF \
        ./gaudi-bringup gemv_perf </dev/null >>"$log" 2>&1
    local rc=$?
    local med_line; med_line=$(grep -a '\[GEMV PERF\] median' "$log" | tail -1)
    CTL_US=$(printf '%s\n' "$med_line" | sed -E 's/.*median ([0-9.]+) us\/run.*/\1/')
    CTL_WGB=$(printf '%s\n' "$med_line" | sed -E 's/.*-> ([0-9.]+) GB\/s.*/\1/')
    CTL_WMB=$(printf '%s\n' "$med_line" | sed -E 's/.*weights ([0-9.]+) MB.*/\1/')
    CTL_PASS=1
    [ "$rc" = 0 ] || CTL_PASS=0
    grep -aq '\[GEMV PERF PASS\]' "$log" || CTL_PASS=0
    grep -aq '\[GEMV PERF FAIL\]' "$log" && CTL_PASS=0
    grep -aqE "$FAULT_RE" "$log" && CTL_PASS=0
    grep -aq 'MOCK launcher' "$log" && CTL_PASS=0
    [ -n "$CTL_US" ] || CTL_PASS=0
    {
        echo "--- END $tag rc=$rc ---"
        echo "  median line: $med_line"
        echo "  gate: $([ "$CTL_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

# run_q4_ctrl <N> <K> [tag suffix]
run_q4_ctrl() {
    local rows=$1 k=$2 tag_sfx=${3:-}
    local items=$((rows / 512))
    local tag="q4xp_${rows}x${k}${tag_sfx}"
    local log="$OUT/h1404_${tag}.${REV}.log"
    hdr "$log" "$tag"
    echo "cmd: ./gaudi-bringup stage_probe  env: GAUDI_STAGE=4 GAUDI_STAGE_BODY=xp GAUDI_STAGE_K=$k GAUDI_STAGE_ITEMS=$items GAUDI_STAGE_XD_IN_PLANE=1 GAUDI_STAGE_XD_PATTERN=1 GAUDI_STAGE_W_TILE_TAG=1 GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
        GGML_GAUDI_LAUNCH=hlthunk GAUDI_STAGE=4 GAUDI_STAGE_BODY=xp GAUDI_STAGE_K="$k" GAUDI_STAGE_ITEMS="$items" \
        GAUDI_STAGE_XD_IN_PLANE=1 GAUDI_STAGE_XD_PATTERN=1 GAUDI_STAGE_W_TILE_TAG=1 \
        GAUDI_STAGE_RUNS=20 GAUDI_STAGE_WARMUP=5 \
        ./gaudi-bringup stage_probe </dev/null >>"$log" 2>&1
    local rc=$?
    local med_line; med_line=$(grep -a '\[STAGE\] median' "$log" | tail -1)
    CTL_US=$(printf '%s\n' "$med_line" | sed -E 's/.*median ([0-9.]+) us\/run.*/\1/')
    CTL_WGB=$(printf '%s\n' "$med_line" | sed -E 's/.*\| ([0-9.]+) GB\/s total.*/\1/')
    CTL_WMB=$(printf '%s\n' "$med_line" | sed -E 's/.*traffic ([0-9.]+) MB.*/\1/')
    CTL_PASS=1
    [ "$rc" = 0 ] || CTL_PASS=0
    grep -aq '\[STAGE FAIL\]' "$log" && CTL_PASS=0
    grep -aqE "$FAULT_RE" "$log" && CTL_PASS=0
    grep -aq 'MOCK launcher' "$log" && CTL_PASS=0
    [ -n "$CTL_US" ] || CTL_PASS=0
    {
        echo "--- END $tag rc=$rc ---"
        echo "  median line: $med_line"
        echo "  gate: $([ "$CTL_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

# run_prod_ctl <q4|f16> <N> <K> [tag suffix]
# Production test-backend-ops perf cell (same harness as the h1403 fp8 claim
# cells): src0 weight [K,N], src1 f32 [K,1], dst f32 [N,1], cache ON.
run_prod_ctl() {
    local w=$1 rows=$2 k=$3 tag_sfx=${4:-}
    local tag="prod_${w}_${rows}x${k}${tag_sfx}"
    local log="$OUT/h1404_${tag}.${REV}.log"
    local cf="$OUT/h1404_prod_${rows}x${k}.cases"
    local t line nb0 nb1 nb2
    if [ "$w" = q4 ]; then
        t=2; nb0=18; nb1=$(( (k / 32) * 18 )); nb2=$(( nb1 * rows ))
    else
        t=1; nb0=2; nb1=$(( 2 * k )); nb2=$(( 2 * k * rows ))
    fi
    line="28 0 $rows 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 $t $k $rows 1 1 $nb0 $nb1 $nb2 $nb2 0 $k 1 1 1 4 $((4*k)) $((4*k)) $((4*k)) -"
    echo "$line" >"$cf"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf" >>"$log"
    echo "case: $line" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    local pline; pline=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE 'runs - .* us/run' | head -1 | tr -d '\r')
    CTL_US=$(printf '%s\n' "$pline" | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/')
    CTL_WGB=$(printf '%s\n' "$pline" | sed -E 's/.* ([0-9.]+ GB\/s).*/\1/')
    CTL_PASS=1
    [ "$rc" = 0 ] || CTL_PASS=0
    [ -n "$CTL_US" ] || CTL_PASS=0
    grep -aq 'not supported' "$log" && CTL_PASS=0
    grep -aqE 'compare failed|FAILED|Failing tests' "$log" && CTL_PASS=0
    grep -aqE "$FAULT_RE" "$log" && CTL_PASS=0
    grep -aq 'MOCK launcher' "$log" && CTL_PASS=0
    {
        echo "--- END $tag rc=$rc ---"
        echo "  perf line: $pline"
        echo "  gate: $([ "$CTL_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

arm_prod() {
    local w="${1:?q4|f16}"; local tag="${2:-}"; if [ "$#" -ge 2 ]; then shift 2; fi
    local tag_sfx=""; [ -n "$tag" ] && tag_sfx="_$tag"
    SUM="$OUT/h1404_prod_${w}${tag_sfx}.${REV}.txt"
    printf 'weight\tshape\tn\tus/run\trate\tgate\tlog\n' >"$SUM"
    local allpass=1
    for pair in $SHAPES; do
        rows=${pair%%:*}; k=${pair##*:}
        run_prod_ctl "$w" "$rows" "$k" "$tag_sfx"
        printf '%s\t%s\t1\t%s\t%s\t%s\t%s\n' "$w" "${rows}x${k}" "${CTL_US:-none}" \
            "${CTL_WGB:-none}" "$([ "$CTL_PASS" = 1 ] && echo PASS || echo FAIL)" \
            "$OUT/h1404_prod_${w}_${rows}x${k}${tag_sfx}.${REV}.log" | tee -a "$SUM"
        [ "$CTL_PASS" = 1 ] || { allpass=0; echo "h1404: prod $w cell failed (${rows}x${k}) -- stopping"; break; }
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

# ---- production FP8 cells/batteries (h1404 Item 2) -------------------------
# One --test-file line: op 28 MUL_MAT, out f32 [N, n], src0 f8_e4m3 [K, N]
# (K contiguous), src1 f32 [K, n], src2 f32 scale_a (scalar or [N]), optional
# src3 f32 scalar scale_b (input scale) — the h1403 case_line verbatim.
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
    local cf="$OUT/h1404_${tag}.cases" log="$OUT/h1404_${tag}.${REV}.log"
    local line; line=$(case_line_f8 "$rows" "$k" "$n" "$mode") || { PC_PASS=0; return 1; }
    echo "$line" >"$cf"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf" >>"$log"
    echo "case: $line" >>"$log"
    echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_FP8=1$extra" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        GGML_GAUDI_FP8=1 $extra ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    local pline; pline=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -aE 'runs - .* us/run' | head -1 | tr -d '\r')
    PC_US=$(printf '%s\n' "$pline" | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/')
    PC_GEMV=$(grep -ac 'kernel ggml_gemv_f8_e4m3_lanes' "$log" || true)
    PC_MME=$(grep -ac 'mme-mulmat seam: fp8 ENGAGED' "$log" || true)
    PC_GENG=$(grep -ac 'fp8 GEMV ENGAGED' "$log" || true)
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
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  perf line: $pline"
        echo "  us/run: ${PC_US:-"(none)"}  gemv_kernel_lines=$PC_GEMV fp8_GEMV_ENGAGED=$PC_GENG mme_fp8_ENGAGED=$PC_MME"
        if [ "$PC_FAULT" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$PC_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

arm_prodcells() {
    local mode="${1:-dyn}"; local tag="${2:-}"; if [ "$#" -ge 2 ]; then shift 2; fi
    local tag_sfx=""; [ -n "$tag" ] && tag_sfx="_$tag"
    SUM="$OUT/h1404_prodcells_${mode}${tag_sfx}.${REV}.txt"
    printf 'shape\tn\tmode\tus/run\tgemv_lines\tgemv_engaged\tgate\tlog\n' >"$SUM"
    local allpass=1
    for pair in $SHAPES; do
        rows=${pair%%:*}; k=${pair##*:}
        run_pcell "$rows" "$k" 1 "$mode" "" "$tag_sfx"
        printf '%s\t1\t%s\t%s\t%s\t%s\t%s\t%s\n' "${rows}x${k}" "$mode" "${PC_US:-none}" \
            "${PC_GEMV:-none}" "${PC_GENG:-none}" "$([ "$PC_PASS" = 1 ] && echo PASS || echo FAIL)" \
            "$OUT/h1404_pcell_${rows}x${k}_n1_${mode}${tag_sfx}.${REV}.log" | tee -a "$SUM"
        if [ "$PC_PASS" != 1 ]; then allpass=0; echo "h1404: prodcells failed at ${rows}x${k} -- stopping"; break; fi
        if [ "$PC_FAULT" = 1 ]; then allpass=0; echo "h1404: device fault -- stopping"; break; fi
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

run_battery2() {
    local name=$1 tag=$2 envs=$3 filter=${4:-} print_err=${5:-0}
    local log="$OUT/h1404_${name}_${tag}.${REV}.log"
    local cmd="./test-backend-ops test -b GAUDI0 -o MUL_MAT"
    [ -n "$filter" ] && cmd="$cmd -p '$filter'"
    {
        echo "=== h1404 $name $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "cmd: $cmd"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs"
        echo "--- BEGIN $name $tag ---"
    } >"$log" 2>&1
    local flt_args=()
    [ -n "$filter" ] && flt_args=(-p "$filter")
    timeout 3600 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk $envs \
        ./test-backend-ops test -b GAUDI0 -o MUL_MAT "${flt_args[@]}" </dev/null >>"$log" 2>&1
    local rc=$?
    local clean summary_line ok_n fail_n eng_mme eng_gemv ref planes fault mock pass t1 t2 pair
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    summary_line=$(printf '%s\n' "$clean" | grep -aE '[0-9]+/[0-9]+ tests passed' | tail -1)
    ok_n=$(printf '%s\n' "$clean" | grep -acE ': OK$' || true)
    fail_n=$(printf '%s\n' "$clean" | grep -acE ': FAIL$' || true)
    eng_mme=$(grep -ac 'mme-mulmat seam: fp8 ENGAGED' "$log" || true)
    eng_gemv=$(grep -ac 'fp8 GEMV ENGAGED' "$log" || true)
    ref=$(grep -ac 'fp8 claim refused' "$log" || true)
    planes=$(grep -ac 'fp8 plane .* built for' "$log" || true)
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fail_n" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    pair=$(printf '%s\n' "$summary_line" | grep -aoE '[0-9]+/[0-9]+ tests passed' | tail -1)
    t1="${pair%%/*}"; t2="${pair#*/}"; t2="${t2%% *}"
    if [ -z "$t1" ] || [ "$t1" != "$t2" ] || [ "${t1:-0}" -le 0 ] 2>/dev/null; then pass=0; fi
    local errs_txt="$OUT/h1404_errdbg_${name}_${tag}.${REV}.txt"
    : >"$errs_txt"
    printf '%s\n' "$clean" | grep -a '^\[ERRDBG\]' >"$errs_txt" 2>/dev/null || true
    local max_err n_5e4
    max_err=$(awk '{if ($2+0 > m) m=$2+0} END {if (m == "") print "NA"; else printf "%.3e", m}' "$errs_txt")
    n_5e4=$(awk '{if ($2+0 > 5e-4) n++} END {print n+0}' "$errs_txt")
    {
        echo "--- END $name $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 3600s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  summary: ${summary_line:-(none)} (ok_lines=$ok_n fail_lines=$fail_n)"
        echo "  fp8 ENGAGED: GEMV=$eng_gemv MME=$eng_mme refused=$ref planes_built=$planes"
        echo "  ERRDBG lines: $(wc -l <"$errs_txt" | tr -d ' ') max_nmse=$max_err over_5e-4=$n_5e4"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BATH_PASS=$pass
    return 0
}

# run_ptest <N> <K> <n> <mode> [tag suffix]: production-shape F8 correctness
# through test-backend-ops test --test-file (NATIVE_FP8 gate 5e-3 on ERRDBG;
# the generic --test-file comparator gates at 5e-4).
run_ptest() {
    local rows=$1 k=$2 n=$3 mode=$4 tag_sfx=${5:-}
    local tag="ptest_${rows}x${k}_n${n}_${mode}${tag_sfx}"
    local cf="$OUT/h1404_${tag}.cases" log="$OUT/h1404_${tag}.${REV}.log"
    local line; line=$(case_line_f8 "$rows" "$k" "$n" "$mode") || { PT_PASS=0; return 1; }
    echo "$line" >"$cf"
    hdr "$log" "$tag"
    echo "cmd: ./test-backend-ops test -b GAUDI0 --test-file $cf" >>"$log"
    echo "env: GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" >>"$log"
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_LAUNCH=hlthunk \
        GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1 \
        ./test-backend-ops test -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    local clean; clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    PT_NMSE=$(printf '%s\n' "$clean" | awk '/^\[ERRDBG\]/{if ($2+0 > m) m=$2+0; n++} END{if (n>0) printf "%.9g", m; else print "none"}')
    local nl; nl=$(printf '%s\n' "$clean" | grep -ac '^\[ERRDBG\]' || true)
    PT_GENG=$(grep -ac 'fp8 GEMV ENGAGED' "$log" || true)
    local fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    local mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    PT_PASS=1
    # the generic --test-file comparator gates at 5e-4 (no NATIVE_FP8
    # relaxation) so rc may be 1 on a value-exact-above-5e-4 case; judge on
    # ERRDBG vs 5e-3 (the h1403 testcell rule)
    [ "$fault" = 0 ] || PT_PASS=0
    [ "$mock" = 0 ] || PT_PASS=0
    [ "${nl:-0}" -gt 0 ] || PT_PASS=0
    [ "$PT_GENG" -gt 0 ] || PT_PASS=0
    awk -v e="$PT_NMSE" 'BEGIN{exit !(e+0 <= 5e-3)}' || PT_PASS=0
    {
        echo "--- END $tag rc=$rc ---"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        echo "  ERRDBG lines=$nl max_nmse=$PT_NMSE (gate 5e-3) GEMV_ENGAGED=$PT_GENG"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$PT_PASS" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    return 0
}

extra_env_args() {
    EXTRA=""; TAG=""
    if [ "$#" -gt 0 ]; then
        for kv in "$@"; do EXTRA="$EXTRA $kv"; done
        TAG="_$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')"
    fi
}

arm_check() {
    local tag_sfx=${1:-_chk}
    SUM="$OUT/h1404_check${tag_sfx}.${REV}.txt"
    printf 'shape\tn\tus\tGBps_weights\tmismatches\texact\tgate\tlog\n' >"$SUM"
    local allpass=1
    for spec in "17408 5120 1" "5120 17408 1" "5120 6144 1" "6144 5120 1" \
                "10240 5120 1" "12288 5120 1" "1024 5120 1" "1024 5120 4" "300 36 3"; do
        # shellcheck disable=SC2086
        run_f8_cell $spec "" "$tag_sfx" 1
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$(echo $spec | cut -d' ' -f1)x$(echo $spec | cut -d' ' -f2)" \
            "$(echo $spec | cut -d' ' -f3)" "${F8_US:-none}" "${F8_WGB:-none}" \
            "${F8_MIS:-none}" "${F8_EXACT:-none}" \
            "$([ "$F8_PASS" = 1 ] && echo PASS || echo FAIL)" \
            "$OUT/h1404_f8_$(echo $spec | cut -d' ' -f1)x$(echo $spec | cut -d' ' -f2)_n$(echo $spec | cut -d' ' -f3)${tag_sfx}.${REV}.log" | tee -a "$SUM"
        [ "$F8_PASS" = 1 ] || { allpass=0; break; }
        [ "$F8_FAULT" = 1 ] && { echo "h1404: device fault -- stopping check"; break; }
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

arm_rate() {
    local tag="${1:-}"; if [ "$#" -ge 1 ]; then shift; fi
    extra_env_args "$@"
    local tag_sfx=""; [ -n "$tag" ] && tag_sfx="_$tag"
    SUM="$OUT/h1404_rate${tag_sfx}.${REV}.txt"
    printf 'shape\tn\tus\tmin\tmax\tweights_MB\tGBps_weights\tplane_reads_MB\tGBps_reads\tmismatches\tgate\tlog\n' >"$SUM"
    local allpass=1
    for pair in $SHAPES; do
        rows=${pair%%:*}; k=${pair##*:}
        for n in 1 2 4 8 16; do
            run_f8_cell "$rows" "$k" "$n" "$EXTRA" "$tag_sfx" 0
            local mn mx
            mn=$(grep -a '\[F8 GEMV\] median' "$OUT/h1404_f8_${rows}x${k}_n${n}${tag_sfx}.${REV}.log" | tail -1 | sed -E 's/.*min ([0-9.]+) max.*/\1/')
            mx=$(grep -a '\[F8 GEMV\] median' "$OUT/h1404_f8_${rows}x${k}_n${n}${tag_sfx}.${REV}.log" | tail -1 | sed -E 's/.*max ([0-9.]+)\).*/\1/')
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "${rows}x${k}" "$n" "${F8_US:-none}" "${mn:-none}" "${mx:-none}" \
                "${F8_WMB:-none}" "${F8_WGB:-none}" "${F8_RMB:-none}" "${F8_RGB:-none}" \
                "${F8_MIS:-none}" "$([ "$F8_PASS" = 1 ] && echo PASS || echo FAIL)" \
                "$OUT/h1404_f8_${rows}x${k}_n${n}${tag_sfx}.${REV}.log" | tee -a "$SUM"
            if [ "$F8_PASS" != 1 ]; then allpass=0; echo "h1404: rate cell failed at ${rows}x${k} n=$n -- stopping"; break 2; fi
            if [ "$F8_FAULT" = 1 ]; then allpass=0; echo "h1404: device fault -- stopping"; break 2; fi
        done
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

arm_ctrl_f16() {
    local tag="${1:-}"; if [ "$#" -ge 1 ]; then shift; fi
    local tag_sfx=""; [ -n "$tag" ] && tag_sfx="_$tag"
    SUM="$OUT/h1404_f16${tag_sfx}.${REV}.txt"
    printf 'body\tshape\tus\tweights_MB\tGBps_weights\tgate\tlog\n' >"$SUM"
    local allpass=1
    for body in gemv_f16a gemv_f16; do
        for pair in $SHAPES; do
            rows=${pair%%:*}; k=${pair##*:}
            run_f16_ctrl "$body" "$rows" "$k" "$tag_sfx"
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$body" "${rows}x${k}" "${CTL_US:-none}" \
                "${CTL_WMB:-none}" "${CTL_WGB:-none}" \
                "$([ "$CTL_PASS" = 1 ] && echo PASS || echo FAIL)" \
                "$OUT/h1404_f16_${body}_${rows}x${k}${tag_sfx}.${REV}.log" | tee -a "$SUM"
            [ "$CTL_PASS" = 1 ] || { allpass=0; echo "h1404: f16 control failed ($body ${rows}x${k}) -- stopping"; break 2; }
        done
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

arm_ctrl_q4() {
    local tag="${1:-}"; if [ "$#" -ge 1 ]; then shift; fi
    local tag_sfx=""; [ -n "$tag" ] && tag_sfx="_$tag"
    SUM="$OUT/h1404_q4${tag_sfx}.${REV}.txt"
    printf 'body\tshape\tus\tq_bytes_MB\tGBps_q\tgate\tlog\n' >"$SUM"
    local allpass=1
    for pair in $SHAPES; do
        rows=${pair%%:*}; k=${pair##*:}
        run_q4_ctrl "$rows" "$k" "$tag_sfx"
        printf 'blk128shuf_xp\t%s\t%s\t%s\t%s\t%s\t%s\n' "${rows}x${k}" "${CTL_US:-none}" \
            "${CTL_WMB:-none}" "${CTL_WGB:-none}" \
            "$([ "$CTL_PASS" = 1 ] && echo PASS || echo FAIL)" \
            "$OUT/h1404_q4xp_${rows}x${k}${tag_sfx}.${REV}.log" | tee -a "$SUM"
        [ "$CTL_PASS" = 1 ] || { allpass=0; echo "h1404: q4 control failed (${rows}x${k}) -- stopping"; break; }
    done
    echo "table: $SUM"
    [ "$allpass" = 1 ]
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke)
        log="$OUT/h1404_smoke.${REV}.log"
        {
            echo "=== h1404 smoke @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            for f in gemv_f8_e4m3_lanes_gaudi2.o gemv_q4_0_blk128shuf_xp_gaudi2.o gemv_f16a_gaudi2.o gemv_f16_gaudi2.o; do
                echo "  ELF kernels/$f: $(stat -c %s kernels/$f 2>/dev/null) B"
            done
            for s in 'gemv_f8_e4m3_lanes' 'GAUDI_F8_K' 'mac.f8_143'; do
                if grep -aq "$s" ./gaudi-bringup 2>/dev/null; then echo "  string present: $s"; else echo "  note: string not in gaudi-bringup: $s"; fi
            done
            echo "--- BEGIN smoke cell N=256 K=64 n=1 (full check) ---"
        } >"$log" 2>&1
        run_f8_cell 256 64 1 "" "" 1
        {
            echo "--- END smoke ---"
            echo "  cell gate: $([ "$F8_PASS" = 1 ] && echo PASS || echo FAIL)  log: $OUT/h1404_f8_256x64_n1.${REV}.log"
            echo "  gate: $([ "$F8_PASS" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$F8_PASS" = 1 ] || exit 1
        ;;
    cell)
        rows="${1:?N}"; k="${2:?K}"; n="${3:?n_tok}"; shift 3 || true
        extra_env_args "$@"
        run_f8_cell "$rows" "$k" "$n" "$EXTRA" "$TAG" 1
        [ "$F8_PASS" = 1 ] || exit 1
        ;;
    check)
        arm_check
        ;;
    rate)
        arm_rate "$@"
        ;;
    ctrl_f16)
        arm_ctrl_f16 "$@"
        ;;
    ctrl_q4)
        arm_ctrl_q4 "$@"
        ;;
    prod_q4)
        arm_prod q4 "$@"
        ;;
    prod_f16)
        arm_prod f16 "$@"
        ;;
    testprod)
        rows="${1:?N}"; k="${2:?K}"; n="${3:?n_tok}"; shift 3 || true
        mode="${1:-dyn}"
        case "$mode" in dyn|in|vec|vecin) shift || true ;; *) mode="dyn" ;; esac
        extra_env_args "$@"
        run_ptest "$rows" "$k" "$n" "$mode" "$TAG"
        [ "$PT_PASS" = 1 ] || exit 1
        ;;
    testprods)
        rc=0
        for spec in "17408 5120 1 dyn" "5120 17408 1 dyn" "5120 6144 1 dyn" "1024 5120 1 dyn" \
                    "1024 5120 1 in" "1024 5120 1 vec" "17408 512 1 dyn"; do
            # shellcheck disable=SC2086
            run_ptest $spec || rc=1
            [ "$PT_PASS" = 1 ] || { echo "h1404: testprod failed at $spec -- stopping"; exit 1; }
        done
        exit $rc
        ;;
    prodcell)
        rows="${1:?N}"; k="${2:?K}"; n="${3:?n_tok}"; shift 3 || true
        mode="${1:-dyn}"
        case "$mode" in dyn|in|vec|vecin) shift || true ;; *) mode="dyn" ;; esac
        extra_env_args "$@"
        run_pcell "$rows" "$k" "$n" "$mode" "$EXTRA" "$TAG"
        [ "$PC_PASS" = 1 ] || exit 1
        ;;
    prodcells)
        arm_prodcells "$@"
        ;;
    f8battery)
        tag="${1:-fp8_on}"; shift || true
        run_battery2 f8battery "$tag" "GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1" "type_a=f8_e4m3" 1
        [ "$BATH_PASS" = 1 ] || exit 1
        ;;
    battery)
        tag="${1:-fp8_on}"; shift || true
        extra_env_args "$@"
        run_battery2 battery "$tag$TAG" "GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1$EXTRA" "" 0
        [ "$BATH_PASS" = 1 ] || exit 1
        ;;
    flagless)
        tag="${1:-flagless}"; shift || true
        run_battery2 battery "$tag" "GGML_GAUDI_FP8=0 GGML_GAUDI_CLAIM_TRACE=1" "" 0
        [ "$BATH_PASS" = 1 ] || exit 1
        ;;
    item1)
        tag="${1:-}"; if [ "$#" -ge 1 ]; then shift; fi
        ts=""; [ -n "$tag" ] && ts="_$tag"
        rc=0
        arm_check "_chk${ts}" || rc=1
        [ "$rc" = 0 ] && { arm_rate "$tag" || rc=1; }
        [ "$rc" = 0 ] && { arm_ctrl_f16 "$tag" || rc=1; }
        [ "$rc" = 0 ] && { arm_ctrl_q4 "$tag" || rc=1; }
        [ "$rc" = 0 ] && { arm_prod q4 "$tag" || rc=1; }
        [ "$rc" = 0 ] && { arm_prod f16 "$tag" || rc=1; }
        exit $rc
        ;;
    *)
        echo "usage: h1404_probe.sh smoke | cell <N> <K> <n> [K=V ...] | check | rate [tag] [K=V ...] | ctrl_f16 [tag] | ctrl_q4 [tag] | prod_q4 [tag] | prod_f16 [tag] | item1 [tag]" >&2
        exit 2
        ;;
esac
exit 0
