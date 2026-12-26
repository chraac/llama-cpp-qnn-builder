#!/bin/bash
# h1458 item 0 card driver -- Tables 1-4 baseline at dev d382cec4fa, in the
# h1426 format (`decode-optimization-phase5.md:99-420`), plus the MoE reads.
#
# Runs INSIDE the device container, ONE arm per invocation, ONE process/arm.
# Profile arms MUST run from the profiling tree (-DGGML_GAUDI_PROFILING=on,
# build_gaudi_h1458_prof):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1458_prof -- bash ./h1458_probe.sh <arm>
# (copy this driver into that tree first: run_device.sh ships the build tree,
# not docker-gaudi/.)
#
# ARMS
#   smoke              canary, NO model load: rev, md5s, staged libs/LUTs, fixtures
#   sanity27           Qwen3.8-27B-q4.gguf, device KV, cache ON:
#                      `-p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v`; tg256 must
#                      read about 22 t/s (21.0..23.5) before any Q4 arm starts
#   p_q4  p_q4_0       Qwen4 Q4_0 product carrier, cache on / cache-off twin
#   o_q4  o_q4_r2      Qwen4 Q4_0 one op per pass (BATCH_CHUNKS=1 Q8_TRACE=1),
#                      cache on; r2 is the A/A repeat (same env, second run)
#   o_q4_0             the one-op carrier's cache-off twin (pairing proofs only)
#   l_q4               launch-timed diagnostic (Qwen4 Q4_0): one launch per pass
#                      (BATCH_CHUNKS=1 BATCH_FLUSH_EACH=1 Q8_TRACE=1
#                      PASS_CACHE=0) -- separates the MoE op's gather / quantize
#                      / gemv / scatter launches; never a rate source
#   p_f8  o_f8  o_f8_0 aligned full-F8 reference, cache on / twin
#
# Regime: inherited GGML_GAUDI_*/GAUDI_*/GGML_SCHED_DEBUG unset first.
# BASE: LAUNCH=hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1,
# REQUIRE_LUTS=1, SET_ROWS_STRIDED=1, PASS_CACHE=1. Q4 arms `-lm dio`;
# F8 arms `-lm mmap` + WEIGHT_ON_DEVICE=1; all `-nkvo 0` (device KV).
# Profile arms add PROFILE=<csv>, OP_TRACE=1, LAUNCH_TIMING=1, LPRE_SPLIT=<csv>.
# Never CLAIM_TRACE / BATCH_TRACE / SCAL_PASS_TRACE; never GGML_GAUDI_BATCH=0.
# Every cache-on profile arm must print PASS_CACHE=1 on its [gaudi-knobs] line
# and an L10 pass cache FINAL line with hits > 0; a twin must show PASS_CACHE=0,
# the L10 census line and 0 hits.
#
# Outputs under /mnt/run_logs/gaudi/h1458/ (fetched to run_logs/gaudi/device/h1458/):
#   h1458_<arm>.<rev>.log / .csv(profile) / .lpre.csv / .census.txt
set -u

TREE="${H1458_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1458: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1458"; mkdir -p "$OUT" || exit 1

MODEL_Q4=""
for _c in models/Qwen4-35B-A3B-q4.gguf /mnt/models/Qwen4-35B-A3B-q4.gguf; do
    [ -f "$_c" ] && MODEL_Q4="$_c" && break
done
MODEL_F8=""
for _c in /mnt/models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf \
          models/h1409_qwen4_lossless_l0_39_f8_aligned.gguf \
          /mnt/models/qwen4_35b_lossless_l0_39_f8_aligned.gguf \
          models/qwen4_35b_lossless_l0_39_f8_aligned.gguf; do
    [ -f "$_c" ] && MODEL_F8="$_c" && break
done
MODEL_27B=""
for _c in models/Qwen3.8-27B-q4.gguf /mnt/models/Qwen3.8-27B-q4.gguf; do
    [ -f "$_c" ] && MODEL_27B="$_c" && break
done

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO_PROF="${H1458_PROF_TIMEOUT:-7200}"
TMO_SAN="${H1458_SAN_TIMEOUT:-1800}"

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

collect_counts() { # <log>; sets ATT MOCK FAULT STOP ERRH L10_LINE HITS KNOBS
    local log=$1
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true); ATT=${ATT:-0}
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true); MOCK=${MOCK:-0}
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true); FAULT=${FAULT:-0}
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true); STOP=${STOP:-0}
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true); ERRH=${ERRH:-0}
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    HITS=$(printf '%s\n' "$L10_LINE" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); HITS=${HITS:-0}
    KNOBS=$(awk '
        /\[gaudi-knobs\]/ { rec = $0; on = 1; next }
        on {
            if ($0 ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ / || $0 !~ /GGML_GAUDI_/) { on = 0; next }
            rec = rec $0
        }
        END { print rec }
    ' "$log" 2>/dev/null)
}

print_verdict() { # <arm> <log> <csv|""> <rc> <pass> [extra lines...]
    local arm=$1 log=$2 csv=$3 rc=$4 pass=$5; shift 5
    local kinds="(none)"
    if [ -n "$csv" ] && [ -f "$csv" ]; then
        kinds=$(tail -n +2 "$csv" | cut -d, -f1 | sort | uniq -c | awk '{printf "%s=%s ", $2, $1}')
        [ -n "$kinds" ] || kinds="(none)"
    fi
    local at_ln fa_ln st_ln er_ln bl
    at_ln=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)
    fa_ln=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)
    st_ln=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)
    er_ln=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)
    bl=$(grep -aE 'pp64\+tg128|pp512\+tg256|tg256|tg128' "$log" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | cut -c1-220)
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT"
        echo "  attest: count=$ATT first=${at_ln:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=${fa_ln:-(none)}"
        echo "  stop: count=$STOP first=${st_ln:-(none)}"
        echo "  errors: count=$ERRH first=${er_ln:-(none)}"
        local x
        for x in "$@"; do echo "  $x" | cut -c1-260; done
        echo "  bench: ${bl:-(none)}"
        echo "  L10: ${L10_LINE:-(missing)}"
        echo "  csv kinds: $kinds"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
        [ -n "$csv" ] && echo "  csv: $csv"
    } | tee -a "$log"
    [ "$pass" = 1 ]
}

# ---------------------------------------------------------------- smoke
run_smoke() {
    local arm=$1
    local log="$OUT/h1458_${arm}.${REV}.log"
    local fail=0 perf_n
    perf_n=$(perf_logger_count)
    local req_staged=(
        "kernels/tpc_func_lut.bin:f1af3039183cfc49dccd48fc14bea483"
        "kernels/tpc_func_lut32.bin:b5de768aa9e215d7f063d477a32e02a8"
        "libscal.so:c129c138ad9df07dd62014fc3d47c62b"
        "libhl_logger.so:0afab21ba68226c71d8489da66a609a4"
    )
    {
        echo "=== h1458 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "--- BEGIN $arm (no model load) ---"
        echo "build_rev.txt: $REV"
        md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null
        echo "lib_perf_logger_strings: $perf_n"
        [ "$perf_n" -gt 0 ] || fail=1
        local e f want got
        for e in "${req_staged[@]}"; do
            f="${e%%:*}"; want="${e##*:}"
            if [ -f "$f" ]; then
                got=$(md5sum "$f" | awk '{print $1}')
                echo "staged $f md5=$got want=$want $([ "$got" = "$want" ] && echo OK || echo BAD)"
                [ "$got" = "$want" ] || fail=1
            else
                echo "staged $f MISSING (want $want)"; fail=1
            fi
        done
        for b in ./llama-bench ./gguf_types.py; do
            if [ -f "$b" ]; then echo "present: $b"; else echo "MISSING: $b"; fail=1; fi
        done
        local m
        for m in "$MODEL_Q4" "$MODEL_F8" "$MODEL_27B"; do
            if [ -n "$m" ] && [ -f "$m" ]; then echo "fixture: $m ($(stat -c %s "$m" 2>/dev/null || echo '?') B)"
            else echo "fixture MISSING (q4='$MODEL_Q4' f8='$MODEL_F8' 27b='$MODEL_27B')"; fail=1; fi
        done
        echo "--- END $arm rc=n/a (no tool launched) ---"
        echo "  faults: count=0"
        echo "  lib_perf_logger_strings: $perf_n"
        echo "  gate: $([ "$fail" = 0 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } >"$log" 2>&1
    cat "$log"
    [ "$fail" = 0 ]
}

# ---------------------------------------------------------------- 27B sanity
run_sanity27() {
    local arm=$1
    local log="$OUT/h1458_${arm}.${REV}.log"
    local pass=1 perf_n
    perf_n=$(perf_logger_count)
    [ -n "$MODEL_27B" ] || { echo "h1458: 27B model missing" >&2; exit 1; }
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1458: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    [ -f ./llama-bench ] || { echo "h1458: missing ./llama-bench in $TREE" >&2; exit 1; }
    [ "$perf_n" -gt 0 ] || { echo "h1458: $arm needs the profiling tree" >&2; exit 1; }
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_WEIGHT_ON_DEVICE=1
                   GGML_GAUDI_LAUNCH_TIMING=1)
    {
        echo "=== h1458 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "model: $MODEL_27B"
        echo "cmd: ./llama-bench -m $MODEL_27B -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v"
        for f in "${aenv[@]}"; do echo "  env $f"; done
        echo "--- BEGIN $arm ---"
    } >"$log" 2>&1
    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO_SAN" ./llama-bench -m "$MODEL_27B" -p 512 -n 256 -r 3 -ngl 99 -nkvo 0 -lm dio -v
    local rc=$RUN_RC
    collect_counts "$log"
    local tg pp
    tg=$(grep -aE '\| *tg256 *\|' "$log" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1)
    pp=$(grep -aE '\| *pp512 *\|' "$log" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | awk -F'|' '{print $(NF-1)}' | grep -oE '[0-9]+\.[0-9]+' | head -1)
    local ok_tg=0
    if [ -n "$tg" ] && awk -v v="$tg" 'BEGIN { exit !(v >= 21.0 && v <= 23.5) }'; then ok_tg=1; fi
    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$ok_tg" = 1 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ -n "$L10_LINE" ] || pass=0
    printf '%s' "$KNOBS" | grep -q 'GGML_GAUDI_PASS_CACHE=1' || pass=0
    echo "$KNOBS" | grep -ao 'GGML_GAUDI_PASS_CACHE=[^ ]*' | head -1 >>"$log"
    print_verdict "$arm" "$log" "" "$rc" "$pass" \
        "tg256=${tg:-missing} (gate 21.0..23.5) pp512=${pp:-missing}" \
        "l10_gate: cache-on (hits ${HITS}, PASS_CACHE knob checked)" \
        "lib_perf_logger_strings: $perf_n"
    exit $?
}

# ---------------------------------------------------------------- profile arms
run_profile_arm() { # <arm> <f8|q4> [extra env ...]
    local arm=$1 kind=$2; shift 2
    local model lm nkvo perf_n pass=1
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 "$@")
    case "$kind" in
        f8) model="$MODEL_F8"; lm=mmap; nkvo=0; aenv+=(GGML_GAUDI_WEIGHT_ON_DEVICE=1) ;;
        q4) model="$MODEL_Q4"; lm=dio;  nkvo=0 ;;
        *) echo "h1458: bad model kind '$kind'" >&2; exit 2 ;;
    esac
    [ -n "$model" ] || { echo "h1458: model missing for kind $kind" >&2; exit 1; }
    local log="$OUT/h1458_${arm}.${REV}.log"
    local csv="$OUT/h1458_prof_${arm}.${REV}.csv"
    local lpre="$OUT/h1458_lpre_${arm}.${REV}.csv"
    local census="$OUT/h1458_census_${arm}.${REV}.txt"
    local f
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1458: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    for b in ./llama-bench ./gguf_types.py; do
        [ -f "$b" ] || { echo "h1458: missing $b in $TREE" >&2; exit 1; }
    done
    perf_n=$(perf_logger_count)
    if [ "$perf_n" -le 0 ]; then
        echo "h1458: $arm needs the profiling tree (libggml-gaudi.so lacks PERF_LOGGER)" >&2
        exit 1
    fi
    aenv+=(
        "GGML_GAUDI_PROFILE=$csv"
        "GGML_GAUDI_OP_TRACE=1"
        "GGML_GAUDI_LAUNCH_TIMING=1"
        "GGML_GAUDI_LPRE_SPLIT=$lpre"
    )
    rm -f "$csv" "$lpre"

    {
        echo "=== h1458 census $arm model=$model rev=$REV $(date -u +%FT%TZ) ==="
        python3 -I ./gguf_types.py "$model" \
            --type iq4_xs --type iq4_nl --type q6_K --type q8_0 --type f8_e4m3 \
            --type q4_0 --type q4_K --type q5_K --type bf16 --type f16 2>&1
    } >"$census"

    {
        echo "=== h1458 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "model: $model"
        echo "cmd: ./llama-bench -m $model -p 0 -n 0 -pg 64,128 -r 1 -ngl 99 -nkvo $nkvo -lm $lm -v"
        for f in "${aenv[@]}"; do echo "  env $f"; done
        echo "census: $census ($(wc -l <"$census" 2>/dev/null || echo 0) lines)"
        echo "--- BEGIN $arm ---"
    } >"$log" 2>&1

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO_PROF" ./llama-bench -m "$model" -p 0 -n 0 -pg 64,128 -r 1 -ngl 99 -nkvo "$nkvo" -lm "$lm" -v
    local rc=$RUN_RC
    collect_counts "$log"

    local p_rows=0 g_rows=0 o_rows=0 t_rows=0 census_ok=0 lpre_ok=0
    [ -f "$csv" ] && p_rows=$(grep -ac '^pass,' "$csv" || true)
    [ -f "$csv" ] && g_rows=$(grep -ac '^graph,' "$csv" || true)
    [ -f "$csv" ] && o_rows=$(grep -ac '^op,' "$csv" || true)
    [ -f "$csv" ] && t_rows=$(grep -ac '^token,' "$csv" || true)
    [ -s "$census" ] && census_ok=1
    [ -s "$lpre" ] && grep -aq '^seg,ALL' "$lpre" && lpre_ok=1

    local pc_on=1 e
    for e in "${aenv[@]}"; do
        [ "$e" = "GGML_GAUDI_PASS_CACHE=0" ] && pc_on=0
    done
    local pc_knob
    pc_knob=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_PASS_CACHE=[^ ]*' | head -1)

    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    if [ "$pc_on" = 1 ]; then
        [ "$HITS" -gt 0 ] || pass=0
        [ -n "$L10_LINE" ] || pass=0
        [ "$pc_knob" = "GGML_GAUDI_PASS_CACHE=1" ] || pass=0
    else
        [ "$pc_knob" = "GGML_GAUDI_PASS_CACHE=0" ] || pass=0
        grep -aq 'L10 census:' "$log" || pass=0
        [ "$HITS" = 0 ] || pass=0
    fi
    [ "$p_rows" -gt 0 ] || pass=0
    [ "$g_rows" -ge 64 ] || pass=0
    [ "$t_rows" -ge 32 ] || pass=0
    [ "$census_ok" = 1 ] || pass=0
    [ "$lpre_ok" = 1 ] || pass=0
    [ "$perf_n" -gt 0 ] || pass=0

    if [ "$arm" = "l_q4" ]; then
        grep -aq 'batch: flush_each 1' "$log" || pass=0
        local l_n p_a l_one lp_n
        l_n=$(grep -ac '^ggml-gaudi: launch trace: .* entry$' "$log" || true)
        p_a=$(awk -F, '$1=="pass"{s+=$5} END{print s+0}' "$csv" 2>/dev/null || echo 0)
        l_one=$(awk -F, '$1=="pass" && $5!=1 {n++} END{print n+0}' "$csv" 2>/dev/null || echo 0)
        lp_n=$(grep -ac '^\[gaudi-pass\]' "$log" || true)
        [ "$l_one" = 0 ] || pass=0
        [ "$l_n" -gt 0 ] && [ "$p_a" = "$l_n" ] && [ "$lp_n" = "$p_rows" ] && [ "$l_n" = "$p_rows" ] || pass=0
        print_verdict "$arm" "$log" "$csv" "$rc" "$pass" \
            "launch_timed: launches=$l_n sum_pass_a=$p_a passes_with_a!=1=$l_one csv_pass=$p_rows gaudi_pass_lines=$lp_n" \
            "csv: pass=$p_rows graph=$g_rows op=$o_rows token=$t_rows" \
            "l10_gate: cache-off diagnostic (knob $pc_knob, hits $HITS)" \
            "census: ok=$census_ok lpre_all=$lpre_ok perf_strings=$perf_n"
        exit $?
    fi

    print_verdict "$arm" "$log" "$csv" "$rc" "$pass" \
        "csv: pass=$p_rows graph=$g_rows op=$o_rows token=$t_rows" \
        "census: ok=$census_ok lines=$(wc -l <"$census" 2>/dev/null || echo 0)" \
        "lpre_all: $lpre_ok" \
        "l10_gate: $([ "$pc_on" = 1 ] && echo cache-on || echo cache-off-twin) knob=$pc_knob hits=$HITS" \
        "lib_perf_logger_strings: $perf_n"
    exit $?
}

usage() {
    echo "usage: h1458_probe.sh smoke | sanity27 | p_q4 | p_q4_0 | o_q4 | o_q4_r2 | o_q4_0 | l_q4 | p_f8 | o_f8 | o_f8_0" >&2
    exit 2
}

ARM="${1:-}"
[ -n "$ARM" ] || usage
case "$ARM" in
    smoke)    run_smoke "$ARM"; exit $? ;;
    sanity27) run_sanity27 "$ARM" ;;
    p_q4)     run_profile_arm "$ARM" q4 ;;
    p_q4_0)   run_profile_arm "$ARM" q4 GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 ;;
    o_q4)     run_profile_arm "$ARM" q4 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ;;
    o_q4_r2)  run_profile_arm "$ARM" q4 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ;;
    o_q4_0)   run_profile_arm "$ARM" q4 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PASS_CACHE=0 ;;
    l_q4)     run_profile_arm "$ARM" q4 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_BATCH_FLUSH_EACH=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PASS_CACHE=0 ;;
    p_f8)     run_profile_arm "$ARM" f8 ;;
    p_f8_0)   run_profile_arm "$ARM" f8 GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 ;;
    o_f8)     run_profile_arm "$ARM" f8 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ;;
    o_f8_0)   run_profile_arm "$ARM" f8 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PASS_CACHE=0 ;;
    *)        usage ;;
esac
echo "[h1458 $ARM done @ rev=$REV]"
exit 0
