#!/bin/bash
# h1403 -- FP8 E4M3 in production: card validation (Item 3) of the
# GGML_GAUDI_FP8 opt-in MUL_MAT path (ggml_mul_mat_ext scales, OCP->fp8_143
# weight plane, activation quant, MME fp8_143 C bf16, scaled epilogue).
# Plan: agent-plans/llama.cpp/gaudi/plans/h1403-gaudi2-fp8-production-path-handover.md
#
# Run INSIDE the device container, ONE arm per invocation (copy this file into
# the build tree first; run_device.sh does not ship scripts out of docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1391 -- ./h1403_probe.sh <arm> [...]
#
# ARMS
#   smoke                        first contact: binary/kernel md5 + fp8 seam
#                                strings + one tiny F8 MUL_MAT cell
#                                (1024x5120 n=4 dyn, trace on)
#   cell <N> <K> <n> [mode] [K=V ...]
#                                test-backend-ops perf, one F8_E4M3 MUL_MAT
#                                case via --test-file (out f32 [N,n], weight
#                                f8_e4m3 [K,N], act f32 [K,n]); N is the output-
#                                channel dim (ggml ne[1] of the weight), K the
#                                contraction dim, n = n_tok.
#                                mode:
#                                  dyn   (default) weight scale scalar, NO input
#                                        scale -> dynamic activation scale
#                                        amax/240 (the test-backend-ops battery
#                                        case form)
#                                  in    scalar weight scale + scalar input
#                                        scale (static quant scale, the loader
#                                        form when *.input_scale exists)
#                                  vec   per-output-channel [N] weight scale,
#                                        dynamic activation scale
#                                  vecin [N] weight scale + scalar input scale
#                                extra K=V tokens are appended to the env (later
#                                wins), e.g. GGML_GAUDI_CLAIM_TRACE=1.
#                                Log: $OUT/h1403_cell_<N>x<K>_n<n>_<mode>.${REV}.log
#   census <N> <K> <n> [mode] [K=V ...]
#                                same case with GGML_GAUDI_CLAIM_TRACE=1 (census,
#                                not a timing arm): gates on fp8 ENGAGED > 0 and
#                                zero refusals; counts claims/planes/refusals.
#   cellsweep [mode] [tag] [K=V ...]
#                                production grid: {17408x5120, 5120x17408} x
#                                n {1,2,4,8,16,64,128,256,512} + the other five
#                                27B shapes at n=512 (1024x5120, 5120x6144,
#                                6144x5120, 10240x5120, 12288x5120), one
#                                process per cell. A non-empty tag suffixes
#                                every cell log name too, so a tagged sweep
#                                never overwrites the baseline cells; extra
#                                K=V tokens are appended to every cell's env.
#                                Table:
#                                $OUT/h1403_cells_<mode>[_<tag>].${REV}.txt
#   battery [tag] [K=V ...]      test-backend-ops test -b GAUDI0 -o MUL_MAT with
#                                GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 (extra
#                                K=V appended; pass GGML_GAUDI_FP8=0 for the
#                                knob-off arm). Log: $OUT/h1403_battery_<tag>.${REV}.log
#   f8only [tag] [K=V ...]       focused F8 MUL_MAT battery:
#                                test-backend-ops test -b GAUDI0 -o MUL_MAT
#                                -p 'type_a=f8_e4m3' with GGML_GAUDI_FP8=1
#                                GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1
#                                (prints the per-case NMSE as [ERRDBG]), so the
#                                5e-3 NATIVE_FP8 gate and every admitted case's
#                                error are visible. Log:
#                                $OUT/h1403_f8only_<tag>.${REV}.log
#   hosttests                    run the card-free host gtests staged in the
#                                build tree (knobs, mme-desc, launch-hlthunk)
#                                and the fp8 sim twin; log
#                                $OUT/h1403_hosttests.${REV}.log
#   testcell <N> <K> <n> [mode] [K=V ...]
#                                correctness of one production-shaped F8
#                                MUL_MAT case: same --test-file case as `cell`
#                                but `test-backend-ops test` (compares GAUDI0
#                                against CPU through the NATIVE_FP8 5e-3 gate).
#                                Log: $OUT/h1403_testcell_<N>x<K>_n<n>_<mode>.${REV}.log
#
# Every arm: rev/md5 header, device attestation ('hlthunk launcher: card')
# recorded, MOCK launcher rejected, fault regex checked (a fault ends the arm
# with nonzero status), logs pulled by run_device.sh.
#
# NEVER set GGML_GAUDI_MME_STREAM_SUBMIT, GGML_GAUDI_TPC_LAUNCH_FORM=default,
# any GGML_GAUDI_TPC_CMD*, or vendor_init_pf.
set -u
[ -d /mnt/build_gaudi ] || { echo "h1403: not in the device container (/mnt/build_gaudi)" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1403"; mkdir -p "$OUT" || exit 1
CASES="$OUT/h1403_cases"; mkdir -p "$CASES" || exit 1
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
MD5_FILES="./test-backend-ops ./llama-bench ./gaudi-bringup ./libggml-gaudi.so ./kernels/fp8_amax_f32_gaudi2.o ./kernels/fp8_quant_f32_gaudi2.o ./kernels/fp8_quant_dyn_f32_gaudi2.o ./kernels/fp8_epilogue_f32_gaudi2.o"
CELL_TIMEOUT="${H1403_CELL_TIMEOUT:-600}"

# Refuse before any device work if the LUT payload or the libs are missing
# (h1348 faulted the device without them; h1391: fresh tree needs libscal too).
for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
    [ -f "$f" ] || { echo "h1403: missing $f in /mnt/build_gaudi -- refusing to run" >&2; exit 1; }
done
for f in kernels/fp8_amax_f32_gaudi2.o kernels/fp8_quant_f32_gaudi2.o kernels/fp8_quant_dyn_f32_gaudi2.o kernels/fp8_epilogue_f32_gaudi2.o; do
    [ -f "$f" ] || { echo "h1403: missing kernel ELF $f -- refusing to run" >&2; exit 1; }
done
[ -x ./test-backend-ops ] || { echo "h1403: missing ./test-backend-ops" >&2; exit 1; }

usage() {
    echo "usage: h1403_probe.sh smoke | cell <N> <K> <n> [dyn|in|vec|vecin] [K=V ...] | census <N> <K> <n> [mode] [K=V ...] | cellsweep [mode] [tag] | battery [tag] [K=V ...] | f8only [tag] [K=V ...]" >&2
}

# Selected knob resolution from the ONE `[gaudi-knobs]` line (always direct stderr).
knobs_of() {
    grep -am1 '\[gaudi-knobs\]' "$1" 2>/dev/null \
        | grep -aoE 'GGML_GAUDI_(FP8|PASS_CACHE|CLAIM_TRACE|MME_IN_PASS|MME_MUL_MAT)=[^ ]*' \
        | tr '\n' ' '
}

fp8_engaged() { grep -ac 'mme-mulmat seam: fp8 ENGAGED' "$1" 2>/dev/null || true; }
fp8_refused() { grep -ac 'fp8 claim refused' "$1" 2>/dev/null || true; }
fp8_planes()  { grep -ac 'fp8 plane .* built for' "$1" 2>/dev/null || true; }
fp8_errs()    { grep -acE 'fp8 claim: .*(failed|unavailable|refused)|fp8 claim: prepare:|fp8 claim: submit:|fp8 claim: queue' "$1" 2>/dev/null || true; }

# One --test-file line: op 28 MUL_MAT, out f32 [N, n], src0 f8_e4m3 [K, N]
# (K contiguous), src1 f32 [K, n], src2 f32 scale_a (scalar or [N]), optional
# src3 f32 scalar scale_b (input scale).  Format of test_generic_op /
# test-export-graph-ops (see h1392 case_line).
case_line() {
    local rows=$1 k=$2 n=$3 mode=$4
    local nb0=1 nb1=$k nb2=$(( k * rows ))
    local a1=$(( 4 * k )) a2=$(( 4 * k * n ))
    local nsrc s3
    # ggml type ids: F32 = 0, F8_E4M3 = 43 (NOT 4: Q5_0)
    case "$mode" in
        dyn)
            nsrc=3; s3="0 1 1 1 1 4 4 4 4" ;;
        in)
            nsrc=4; s3="0 1 1 1 1 4 4 4 4 0 1 1 1 1 4 4 4 4" ;;
        vec)
            nsrc=3; s3="0 $rows 1 1 1 4 $(( 4 * rows )) $(( 4 * rows )) $(( 4 * rows ))" ;;
        vecin)
            nsrc=4; s3="0 $rows 1 1 1 4 $(( 4 * rows )) $(( 4 * rows )) $(( 4 * rows )) 0 1 1 1 1 4 4 4 4" ;;
        *) return 1 ;;
    esac
    echo "28 0 $rows $n 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 $nsrc 43 $k $rows 1 1 $nb0 $nb1 $nb2 $nb2 0 $k $n 1 1 4 $a1 $a2 $a2 $s3 -"
}

# run_cell <N> <K> <n> <mode> [extra env] [tag suffix] [require trace: 0|1]
# Sets RUN_US, CELL_PASS, CELL_ENG, CELL_REF, CELL_PLANES, CELL_ERR, CELL_FAULT.
run_cell() {
    local rows=$1 k=$2 n=$3 mode=$4 extra=${5:-} tag_sfx=${6:-} need_trace=${7:-0}
    local tag="cell_${rows}x${k}_n${n}_${mode}${tag_sfx}"
    local cf="$CASES/${tag}.cases" log="$OUT/h1403_${tag}.${REV}.log"
    local line
    line=$(case_line "$rows" "$k" "$n" "$mode") || { CELL_PASS=0; return 1; }
    echo "$line" >"$cf" || { CELL_PASS=0; return 1; }
    local envs="GGML_GAUDI_FP8=1$extra"
    {
        echo "=== h1403 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
        echo "case: $line"
        echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $cf"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN $tag ---"
    } >"$log" 2>&1
    timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./test-backend-ops perf -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
    local rc=$?
    local body
    body=$(awk '/^Failing tests:/{exit} {print}' "$log" | sed 's/\x1b\[[0-9;]*m//g')
    RUN_US=$(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' \
        | sed -E 's/.* - +([0-9.]+) us\/run.*/\1/' | head -1 | tr -d '\r')
    local eng ref planes errs bad nsupp fault mock pass eng_ok eng_msg
    eng=$(fp8_engaged "$log"); ref=$(fp8_refused "$log"); planes=$(fp8_planes "$log"); errs=$(fp8_errs "$log")
    bad=$(printf '%s\n' "$body" | grep -acE 'compare failed|FAILED|Failing|Backend GAUDI:.*FAIL' || true)
    nsupp=$(printf '%s\n' "$body" | grep -ac 'not supported' || true)
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    eng_ok=1; eng_msg=""
    if [ "$need_trace" = 1 ]; then
        if [ "$eng" -gt 0 ] && [ "$ref" -eq 0 ] && [ "$errs" -eq 0 ] && [ "$planes" -gt 0 ]; then
            eng_ok=1
        else
            eng_ok=0
            eng_msg="fp8 claim not exclusively engaged (ENGAGED=$eng refused=$ref planes=$planes errs=$errs)"
        fi
    else
        # no claim trace: the plane-built INFO line and zero error lines prove the path ran
        if [ "$planes" -gt 0 ] && [ "$errs" -eq 0 ]; then
            eng_ok=1
        else
            eng_ok=0
            eng_msg="fp8 path not proven (planes=$planes errs=$errs ENGAGED=$eng refused=$ref)"
        fi
    fi
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    [ "$bad" = 0 ] || pass=0
    [ "$nsupp" = 0 ] || pass=0
    [ -n "$RUN_US" ] || pass=0
    [ "$eng_ok" = 1 ] || pass=0
    {
        echo "--- END $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  perf line: $(printf '%s\n' "$body" | grep -aE 'runs - .* us/run' | head -1)"
        echo "  us/run: ${RUN_US:-"(none)"}"
        echo "  knobs: $(knobs_of "$log")"
        echo "  fp8 claim ENGAGED=$eng refused=$ref planes built=$planes errors=$errs"
        [ "$ref" -gt 0 ] && echo "  refusal sample: $(grep -a 'fp8 claim refused' "$log" | head -1 | sed 's/\x1b\[[0-9;]*m//g')"
        [ "$errs" -gt 0 ] && echo "  error sample: $(grep -aE 'fp8 claim' "$log" | grep -aE 'failed|unavailable|prepare:|submit:|queue' | head -1 | sed 's/\x1b\[[0-9;]*m//g')"
        echo "  not supported: $nsupp  compare/fail lines: $bad"
        [ "$eng_ok" = 1 ] || echo "  !! $eng_msg"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    CELL_PASS=$pass
    CELL_FAULT=$fault
    CELL_ENG=$eng; CELL_REF=$ref; CELL_PLANES=$planes; CELL_ERR=$errs
    return 0
}

# extra_env_args <all remaining args>: sets EXTRA (leading space) and TAG (_suffix).
extra_env_args() {
    EXTRA=""; TAG=""
    if [ "$#" -gt 0 ]; then
        for kv in "$@"; do EXTRA="$EXTRA $kv"; done
        TAG="_$(printf '%s' "$*" | tr -c 'A-Za-z0-9_-' '_')"
    fi
}

# run_battery <tag> [extra env]: test-backend-ops test -b GAUDI0 -o MUL_MAT.
run_battery() {
    local tag=$1 extra=${2:-}
    local envs="GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1$extra"
    local log="$OUT/h1403_battery_${tag}.${REV}.log"
    local rc summary_line fail_n ok_n nsupp_n eng ref planes fault mock pass t1 t2 pair
    {
        echo "=== h1403 battery $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "cmd: ./test-backend-ops test -b GAUDI0 -o MUL_MAT"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN battery $tag ---"
    } >"$log" 2>&1
    timeout 3600 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null >>"$log" 2>&1
    rc=$?
    local clean
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    summary_line=$(printf '%s\n' "$clean" | grep -aE '[0-9]+/[0-9]+ tests passed' | tail -1)
    ok_n=$(printf '%s\n' "$clean" | grep -acE ': OK$' || true)
    fail_n=$(printf '%s\n' "$clean" | grep -acE ': FAIL$' || true)
    nsupp_n=$(printf '%s\n' "$clean" | grep -ac 'not supported \[' || true)
    eng=$(fp8_engaged "$log"); ref=$(fp8_refused "$log"); planes=$(fp8_planes "$log")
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
    {
        echo "--- END battery $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 3600s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  summary: ${summary_line:-(none)} (admitted=$ok_n ok_lines, fail_lines=$fail_n, not_supported=$nsupp_n)"
        echo "  knobs: $(knobs_of "$log")"
        echo "  fp8 claim ENGAGED=$eng refused=$ref planes built=$planes"
        echo "  f8_e4m3 case lines: OK=$(printf '%s\n' "$clean" | grep -aE 'MUL_MAT\(.*type_a=f8_e4m3' | grep -acE ': OK$' || true) FAIL=$(printf '%s\n' "$clean" | grep -aE 'MUL_MAT\(.*type_a=f8_e4m3' | grep -acE ': FAIL$' || true) NOT_SUPPORTED=$(printf '%s\n' "$clean" | grep -aE 'MUL_MAT\(.*type_a=f8_e4m3' | grep -ac 'not supported' || true)"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    BATTERY_PASS=$pass
    return 0
}

# run_f8only <tag> [extra env]: focused F8 MUL_MAT battery with per-case NMSE.
run_f8only() {
    local tag=$1 extra=${2:-}
    local envs="GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1$extra"
    local log="$OUT/h1403_f8only_${tag}.${REV}.log"
    local rc clean summary_line ok_n fail_n nsupp_n eng ref planes errs fault mock pass t1 t2 pair
    {
        echo "=== h1403 f8only $tag @ rev=$REV $(date -u +%FT%TZ) ==="
        echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
        echo "cmd: ./test-backend-ops test -b GAUDI0 -o MUL_MAT -p 'type_a=f8_e4m3'"
        echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs"
        echo "--- BEGIN f8only $tag ---"
    } >"$log" 2>&1
    timeout 1800 env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels $envs \
        ./test-backend-ops test -b GAUDI0 -o MUL_MAT -p 'type_a=f8_e4m3' </dev/null >>"$log" 2>&1
    rc=$?
    clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
    summary_line=$(printf '%s\n' "$clean" | grep -aE '[0-9]+/[0-9]+ tests passed' | tail -1)
    ok_n=$(printf '%s\n' "$clean" | grep -acE ': OK$' || true)
    fail_n=$(printf '%s\n' "$clean" | grep -acE ': FAIL$' || true)
    nsupp_n=$(printf '%s\n' "$clean" | grep -ac 'not supported \[' || true)
    eng=$(fp8_engaged "$log"); ref=$(fp8_refused "$log"); planes=$(fp8_planes "$log"); errs=$(fp8_errs "$log")
    fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
    mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
    pass=1
    [ "$rc" = 0 ] || pass=0
    [ "$fail_n" = 0 ] || pass=0
    [ "$fault" = 0 ] || pass=0
    [ "$mock" = 0 ] || pass=0
    [ "$errs" = 0 ] || pass=0
    pair=$(printf '%s\n' "$summary_line" | grep -aoE '[0-9]+/[0-9]+ tests passed' | tail -1)
    t1="${pair%%/*}"; t2="${pair#*/}"; t2="${t2%% *}"
    if [ -z "$t1" ] || [ "$t1" != "$t2" ] || [ "${t1:-0}" -le 0 ] 2>/dev/null; then pass=0; fi
    local errs_txt="$OUT/h1403_errdbg_${tag}.${REV}.txt"
    printf '%s\n' "$clean" | grep -a '^\[ERRDBG\]' >"$errs_txt" 2>/dev/null || true
    local max_err n_5e4
    max_err=$(awk '{if ($2+0 > m) m=$2+0} END {if (m == "") print "NA"; else printf "%.3e", m}' "$errs_txt")
    n_5e4=$(awk '{if ($2+0 > 5e-4) n++} END {print n+0}' "$errs_txt")
    {
        echo "--- END f8only $tag rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT after 1800s"
        echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
        [ "$mock" = 1 ] && echo "  !! MOCK launcher -- nothing ran on the card"
        echo "  summary: ${summary_line:-(none)} (admitted=$ok_n ok_lines, fail_lines=$fail_n, not_supported=$nsupp_n)"
        echo "  knobs: $(knobs_of "$log")"
        echo "  fp8 claim ENGAGED=$eng refused=$ref planes built=$planes errors=$errs"
        echo "  ERRDBG lines: $(wc -l <"$errs_txt" | tr -d ' ') max_nmse=$max_err over_5e-4=$n_5e4 (5e-3 the NATIVE_FP8 gate)"
        echo "  F8 case results:"
        printf '%s\n' "$clean" | grep -aE 'MUL_MAT\(.*type_a=f8_e4m3' | sed 's/^/    /'
        echo "  ERRDBG values:"
        sed 's/^/    /' "$errs_txt"
        if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } | tee -a "$log"
    F8_PASS=$pass
    return 0
}

ARM="${1:-}"; shift || true
case "$ARM" in
    smoke)
        log="$OUT/h1403_smoke.${REV}.log"
        seam_ok=1
        for s in 'GGML_GAUDI_FP8' 'fp8 ENGAGED' 'fp8 plane' 'NATIVE_FP8'; do
            grep -aq "$s" ./libggml-gaudi.so 2>/dev/null || seam_ok=0
        done
        {
            echo "=== h1403 smoke @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum $MD5_FILES 2>/dev/null | tr '\n' ' ')"
            echo "LUT: kernels/tpc_func_lut.bin $(stat -c %s kernels/tpc_func_lut.bin 2>/dev/null) B, kernels/tpc_func_lut32.bin $(stat -c %s kernels/tpc_func_lut32.bin 2>/dev/null) B"
            for s in 'GGML_GAUDI_FP8' 'fp8 ENGAGED' 'fp8 plane' 'NATIVE_FP8'; do
                if grep -aq "$s" ./libggml-gaudi.so 2>/dev/null; then echo "  string present: $s"; else echo "  !! string MISSING: $s"; fi
            done
            for f in fp8_amax_f32_gaudi2.o fp8_quant_f32_gaudi2.o fp8_quant_dyn_f32_gaudi2.o fp8_epilogue_f32_gaudi2.o; do
                echo "  ELF kernels/$f: $(stat -c %s kernels/$f 2>/dev/null) B"
            done
            echo "--- BEGIN smoke cell 1024x5120 n=4 dyn (trace on) ---"
        } >"$log" 2>&1
        run_cell 1024 5120 4 dyn " GGML_GAUDI_CLAIM_TRACE=1" "" 1
        cp=$CELL_PASS
        {
            echo "--- END smoke ---"
            echo "  cell gate: $([ "$cp" = 1 ] && echo PASS || echo FAIL)  cell log: $OUT/h1403_cell_1024x5120_n4_dyn.${REV}.log"
            echo "  seam strings: $([ "$seam_ok" = 1 ] && echo OK || echo MISSING)"
            echo "  gate: $([ "$cp" = 1 ] && [ "$seam_ok" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$cp" = 1 ] && [ "$seam_ok" = 1 ] || exit 1
        ;;
    cell)
        rows="${1:?N (rows)}"; k="${2:?K}"; n="${3:?n_tok}"; shift 3 || true
        mode="${1:-dyn}"
        case "$mode" in dyn|in|vec|vecin) shift || true ;; *) mode="dyn" ;; esac
        extra_env_args "$@"
        run_cell "$rows" "$k" "$n" "$mode" "$EXTRA" "$TAG" 0
        [ "$CELL_PASS" = 1 ] || exit 1
        ;;
    census)
        rows="${1:?N (rows)}"; k="${2:?K}"; n="${3:?n_tok}"; shift 3 || true
        mode="${1:-dyn}"
        case "$mode" in dyn|in|vec|vecin) shift || true ;; *) mode="dyn" ;; esac
        extra_env_args "$@"
        run_cell "$rows" "$k" "$n" "$mode" "$EXTRA GGML_GAUDI_CLAIM_TRACE=1" "${TAG}_census" 1
        [ "$CELL_PASS" = 1 ] || exit 1
        ;;
    cellsweep)
        mode="${1:-dyn}"; tag="${2:-}"
        if [ "$#" -ge 2 ]; then shift 2; elif [ "$#" -eq 1 ]; then shift 1; fi
        case "$mode" in dyn|in|vec|vecin) ;; *) echo "h1403: unknown mode '$mode' (dyn|in|vec|vecin)" >&2; exit 2 ;; esac
        tag_sfx=""
        [ -n "$tag" ] && tag_sfx="_$tag"
        extra_env_args "$@"
        SUM="$OUT/h1403_cells_${mode}${tag_sfx}.${REV}.txt"
        printf 'shape\tn\tmode\tus/run\tgate\tfp8_eng\tfp8_ref\tplanes\tlog\n' >"$SUM"
        allpass=1
        for pair in 17408:5120 5120:17408; do
            rows=${pair%%:*}; k=${pair##*:}
            for n in 1 2 4 8 16 64 128 256 512; do
                run_cell "$rows" "$k" "$n" "$mode" "$EXTRA" "$tag_sfx"
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                    "${rows}x${k}" "$n" "$mode" "${RUN_US:-none}" \
                    "$([ "$CELL_PASS" = 1 ] && echo PASS || echo FAIL)" \
                    "$CELL_ENG" "$CELL_REF" "$CELL_PLANES" "$OUT/h1403_cell_${rows}x${k}_n${n}_${mode}${tag_sfx}.${REV}.log" | tee -a "$SUM"
                if [ "$CELL_PASS" != 1 ]; then
                    allpass=0
                    echo "h1403: cell failed at $pair n=$n mode=$mode -- stopping sweep"
                    break 2
                fi
                if [ "$CELL_FAULT" = 1 ]; then
                    echo "h1403: device fault at $pair n=$n -- stopping sweep"
                    break 2
                fi
            done
        done
        if [ "$allpass" = 1 ]; then
            for pair in 1024:5120 5120:6144 6144:5120 10240:5120 12288:5120; do
                rows=${pair%%:*}; k=${pair##*:}
                run_cell "$rows" "$k" 512 "$mode" "$EXTRA" "$tag_sfx"
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                    "${rows}x${k}" "512" "$mode" "${RUN_US:-none}" \
                    "$([ "$CELL_PASS" = 1 ] && echo PASS || echo FAIL)" \
                    "$CELL_ENG" "$CELL_REF" "$CELL_PLANES" "$OUT/h1403_cell_${rows}x${k}_n512_${mode}${tag_sfx}.${REV}.log" | tee -a "$SUM"
                if [ "$CELL_PASS" != 1 ]; then
                    allpass=0
                    echo "h1403: cell failed at $pair n=512 mode=$mode"
                    break
                fi
                if [ "$CELL_FAULT" = 1 ]; then
                    echo "h1403: device fault at $pair n=512 -- stopping sweep"
                    break
                fi
            done
        fi
        echo "table: $SUM"
        [ "$allpass" = 1 ] || exit 1
        ;;
    battery)
        tag="${1:-fp8_on}"; shift || true
        extra_env_args "$@"
        run_battery "$tag$TAG" "$EXTRA"
        [ "$BATTERY_PASS" = 1 ] || exit 1
        ;;
    f8only)
        tag="${1:-fp8_on}"; shift || true
        extra_env_args "$@"
        run_f8only "$tag$TAG" "$EXTRA"
        [ "$F8_PASS" = 1 ] || exit 1
        ;;
    testcell)
        rows="${1:?N (rows)}"; k="${2:?K}"; n="${3:?n_tok}"; shift 3 || true
        mode="${1:-dyn}"
        case "$mode" in dyn|in|vec|vecin) shift || true ;; *) mode="dyn" ;; esac
        extra_env_args "$@"
        tag="testcell_${rows}x${k}_n${n}_${mode}"
        cf="$CASES/${tag}.cases"; log="$OUT/h1403_${tag}.${REV}.log"
        line=$(case_line "$rows" "$k" "$n" "$mode") || { echo "bad mode" >&2; exit 1; }
        echo "$line" >"$cf"
        {
            echo "=== h1403 $tag @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./test-backend-ops ./libggml-gaudi.so 2>/dev/null | tr '\n' ' ')"
            echo "cmd: ./test-backend-ops test -b GAUDI0 --test-file $cf"
            echo "env: GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_FP8=1 GGML_GAUDI_CLAIM_TRACE=1$EXTRA"
            echo "--- BEGIN $tag ---"
        } >"$log" 2>&1
        timeout "$CELL_TIMEOUT" env GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_FP8=1 \
            GGML_GAUDI_CLAIM_TRACE=1 GGML_TEST_PRINT_ERR=1 $EXTRA ./test-backend-ops test -b GAUDI0 --test-file "$cf" </dev/null >>"$log" 2>&1
        rc=$?
        clean=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | tr -d '\r')
        ok_n=$(printf '%s\n' "$clean" | grep -acE ': OK$' || true)
        fail_n=$(printf '%s\n' "$clean" | grep -acE ': FAIL$' || true)
        # the generic --test-file comparator gates on the default 5e-4 NMSE;
        # an F8 quantized case is judged on the NATIVE_FP8 5e-3 gate instead.
        err_nmse=$(printf '%s\n' "$clean" | awk '/^\[ERRDBG\]/{if ($2+0 > m) m=$2+0; n++} END{if (n>0) printf "%.9g", m; else print "none"}')
        err_lines=$(printf '%s\n' "$clean" | grep -ac '^\[ERRDBG\]' || true)
        err_ok=1
        [ "$err_lines" -gt 0 ] || err_ok=0
        awk -v e="$err_nmse" 'BEGIN{exit !(e+0 <= 5e-3)}' || err_ok=0
        eng=$(fp8_engaged "$log"); ref=$(fp8_refused "$log"); planes=$(fp8_planes "$log"); errs=$(fp8_errs "$log")
        fault=0; grep -aqE "$FAULT_RE" "$log" && fault=1
        mock=0; grep -aq 'MOCK launcher' "$log" && mock=1
        pass=1
        [ "$fault" = 0 ] || pass=0
        [ "$mock" = 0 ] || pass=0
        [ "$eng" -gt 0 ] || pass=0
        [ "$ref" -eq 0 ] || pass=0
        [ "$errs" -eq 0 ] || pass=0
        [ "$err_ok" = 1 ] || pass=0
        {
            echo "--- END $tag rc=$rc ---"
            [ "$rc" = 124 ] && echo "  !! TIMED OUT after ${CELL_TIMEOUT}s"
            echo "  attest: $(grep -am1 "$ATTR" "$log" || echo '(none)')"
            echo "  harness lines: OK=$ok_n FAIL=$fail_n (the generic comparator's own 5e-4 gate)"
            echo "  NMSE: ${err_nmse} over $err_lines case(s) (NATIVE_FP8 gate 5e-3: $([ "$err_ok" = 1 ] && echo PASS || echo FAIL))"
            printf '%s\n' "$clean" | grep -aE '^\[ERRDBG\]' | tail -2 | sed 's/^/  /'
            echo "  fp8 claim ENGAGED=$eng refused=$ref planes built=$planes errors=$errs"
            if [ "$fault" = 1 ]; then echo "  !! DEVICE FAULT -- stop"; else echo "  faults: none in log"; fi
            echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
            echo "  log: $log"
        } | tee -a "$log"
        [ "$pass" = 1 ] || exit 1
        ;;
    testcells)
        rc=0
        for spec in "17408 5120 1 dyn" "17408 5120 64 dyn" "5120 5120 8 dyn" "17408 512 1 dyn" \
                    "1024 5120 4 dyn" "1024 5120 4 in" "1024 5120 4 vec"; do
            # shellcheck disable=SC2086
            bash ./h1403_probe.sh testcell $spec || rc=1
        done
        exit $rc
        ;;
    hosttests)
        log="$OUT/h1403_hosttests.${REV}.log"
        {
            echo "=== h1403 hosttests @ rev=$REV $(date -u +%FT%TZ) ==="
            echo "binary: $(md5sum ./test-gaudi-knobs ./test-gaudi-mme-desc ./test-gaudi-launch-hlthunk ./sim-fp8_kernels 2>/dev/null | tr '\n' ' ')"
            allok=1
            for t in test-gaudi-knobs test-gaudi-mme-desc test-gaudi-launch-hlthunk sim-fp8_kernels; do
                echo "--- $t ---"
                if [ -x "./$t" ]; then
                    ./$t 2>&1 | tail -12
                    rc=${PIPESTATUS[0]}
                    echo "  $t rc=$rc"
                    [ "$rc" = 0 ] || allok=0
                else
                    echo "  !! missing ./$t"
                    allok=0
                fi
            done
            echo "hosttests gate: $([ "$allok" = 1 ] && echo PASS || echo FAIL)"
            echo "log: $log"
        } 2>&1 | tee "$log"
        ;;
    *)
        usage
        exit 2
        ;;
esac
exit 0
