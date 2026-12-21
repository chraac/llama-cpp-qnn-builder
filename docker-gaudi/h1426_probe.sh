#!/bin/bash
# h1426 card driver -- phase-5 item-1 re-profile of the Qwen4-35B-A3B decode
# path at the current tip: the eleven h1419 profiling arms (Tables 1-4 of
# decode-optimization-phase5.md, same instruments, no PERF_LOGGER) plus two
# cheap graph-split census arms.
#
# Runs INSIDE the device container, ONE arm per invocation, ONE process/arm.
# The profile arms (p_*, o_*, h_f8) MUST run from a profiling tree
# (-DGGML_GAUDI_PROFILING=on, e.g. ../build_gaudi_h1426_prof):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1426_prof -- ./h1426_probe.sh <arm>
# (copy this driver into that build tree first: run_device.sh ships the build
# tree, not docker-gaudi/.) The smoke and split-census arms need no profiling
# knob but run unchanged from either tree.
#
# TREE selects the build tree the driver runs from (default /mnt/build_gaudi;
# override with H1426_TREE=/mnt/<tree> when another tree is mounted). The
# driver checks the tree's libggml-gaudi.so for the PERF_LOGGER string:
# profile arms require it.
#
# ARMS
#   smoke              canary, NO model load: build_rev, md5s of the binaries/
#                      libs/staged data, PERF_LOGGER string count, fixtures
#   p_f8  p_f8_0       full-F8 product carrier, caches on / twin (=0 Q8_TRACE)
#   p_q4  p_q4_0       Qwen4 Q4_0 product carrier, caches on / twin
#   p_q4h p_q4h_0      Qwen4 Q4_0 product carrier, HOST KV (-nkvo 1), caches
#                      on / twin — the host-KV side of table 1 vs p_q4
#   o_f8  o_f8_0       full-F8 one op per pass (BATCH_CHUNKS=1 Q8_TRACE=1) /
#                      twin (PASS_CACHE=0)
#   o_q4  o_q4_0       Qwen4 Q4_0 one op per pass / twin
#   h_f8               o_f8 + GGML_GAUDI_FP8_MOE_HOIST=1
#   sd_f8  sd_q4       graph-split census: short decode run (-p 0 -n 4) of the
#                      p_f8 / p_q4 carrier with GGML_SCHED_DEBUG=2 (no
#                      profiling knobs); feed the log to
#                      docker-gaudi/tools/sched_splits.py
#
# Regime (user decision 2026-12-21): every Qwen4 arm runs device KV (-nkvo 0)
# plus GGML_GAUDI_SET_ROWS_STRIDED=1; the one exception is the host-KV product
# pair p_q4h/p_q4h_0 (-nkvo 1, identical otherwise) for the table-1 difference.
# At this tip strided SET_ROWS is already default ON; the explicit =1 keeps the
# regime pinned in the log. Full-F8: -lm mmap +
# GGML_GAUDI_WEIGHT_ON_DEVICE=1. Q4: -lm dio.
# Knob spellings (read from the parse functions): PASS_CACHE ON=1/OFF=0;
# Q8_TRACE ON=1; BATCH_CHUNKS=1; FP8_MOE_HOIST (set_nonzero) ON=1/OFF=0;
# WIDE_ACT (not_zero) OFF=0; WEIGHT_ON_DEVICE (strict_on) =1;
# SET_ROWS_STRIDED (not_zero at this tip) =1.
# NEVER set GGML_GAUDI_TPC_LAUNCH_FORM=default, GGML_GAUDI_TPC_CMD*,
# vendor_init_pf; GGML_GAUDI_CLAIM_TRACE stays unset on every arm;
# never GGML_GAUDI_BATCH=0 (the one-op carrier is BATCH_CHUNKS=1).
set -u
TREE="${H1426_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1426: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1426"; mkdir -p "$OUT" || exit 1

MODEL_F8=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_Q4=models/Qwen4-35B-A3B-q4.gguf
MODEL_MIX=/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO_PROF="${H1426_PROF_TIMEOUT:-5400}"
TMO_SPLIT="${H1426_SPLIT_TIMEOUT:-5400}"

# Unset every inherited GGML_GAUDI_* / GAUDI_* first; each arm sets its own.
UNSET_ARGS=()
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

# tool exit code is the tool's own (out=$(cmd); rc=$? -- never a pipeline's)
RUN_RC=0
run_to_log() { # <log> <timeout> <cmd...>
    local log=$1 tmo=$2; shift 2
    local out rc
    out=$(timeout "$tmo" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "$@" </dev/null 2>&1); rc=$?
    printf '%s\n' "$out" >>"$log"
    unset out
    RUN_RC=$rc
}

perf_logger_count() { # count the PERF_LOGGER string occurrences in the tree's lib
    grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n'
}

collect_counts() { # <log>; sets ATT MOCK FAULT STOP ERRH L10_LINE HITS
    local log=$1
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true)
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true)
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true)
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true)
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true)
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    HITS=$(printf '%s\n' "$L10_LINE" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p')
    [ -n "$HITS" ] || HITS=0
}

print_verdict() { # <arm> <log> <csv|""> <rc> <pass> [extra lines...]
    local arm=$1 log=$2 csv=$3 rc=$4 pass=$5; shift 5
    local kinds="(none — untraced)"
    if [ -n "$csv" ] && [ -f "$csv" ]; then
        kinds=$(tail -n +2 "$csv" | cut -d, -f1 | sort | uniq -c | awk '{printf "%s=%s ", $2, $1}')
        [ -n "$kinds" ] || kinds="(none)"
    fi
    local at_ln fa_ln st_ln er_ln
    at_ln=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)
    fa_ln=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)
    st_ln=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)
    er_ln=$(grep -am1E "$ERR_RE" "$log" 2>/dev/null | cut -c1-200)
    {
        echo "--- END $arm rc=$rc ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT"
        echo "  attest: count=$ATT first=${at_ln:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=${fa_ln:-(none)}"
        echo "  stop: count=$STOP first=${st_ln:-(none)}"
        echo "  errors: count=$ERRH first=${er_ln:-(none)}"
        local x
        for x in "$@"; do echo "  $x" | cut -c1-200; done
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
    local log="$OUT/h1426_${arm}.${REV}.log"
    local fail=0 perf_n
    perf_n=$(perf_logger_count)
    local req_staged=(
        "kernels/tpc_func_lut.bin:f1af3039183cfc49dccd48fc14bea483"
        "kernels/tpc_func_lut32.bin:b5de768aa9e215d7f063d477a32e02a8"
        "libscal.so:c129c138ad9df07dd62014fc3d47c62b"
        "libhl_logger.so:0afab21ba68226c71d8489da66a609a4"
    )
    {
        echo "=== h1426 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "req_staged: 4 files with pinned md5"
        echo "--- BEGIN $arm (no model load) ---"
        ls -l build_rev.txt 2>/dev/null
        echo "build_rev.txt: $REV"
        md5sum ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./libggml-gaudi.so 2>/dev/null
        echo "lib_perf_logger_strings: $perf_n"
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
        local b
        for b in ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./gguf_types.py; do
            if [ -x "$b" ] || [ "$b" = ./gguf_types.py ] && [ -f "$b" ]; then
                echo "present: $b"
            elif [ -f "$b" ]; then
                echo "present: $b (not executable)"; fail=1
            else
                echo "MISSING: $b"; fail=1
            fi
        done
        local m
        for m in "$MODEL_F8" "$MODEL_Q4" "$MODEL_MIX"; do
            if [ -f "$m" ]; then
                echo "fixture: $m ($(stat -c %s "$m" 2>/dev/null || echo '?') B)"
            else
                echo "fixture MISSING: $m"; fail=1
            fi
        done
        echo "--- END $arm rc=n/a (no tool launched) ---"
        echo "  attest: count=0 first=(none)"
        echo "  mock: count=0"
        echo "  faults: count=0 first=(none)"
        echo "  stop: count=0 first=(none)"
        echo "  errors: count=0 first=(none)"
        echo "  lib_perf_logger_strings: $perf_n"
        echo "  L10: (none — smoke does not launch a model)"
        echo "  csv kinds: (none — smoke)"
        echo "  gate: $([ "$fail" = 0 ] && echo PASS || echo FAIL)"
        echo "  log: $log"
    } >"$log" 2>&1
    cat "$log"
    return "$fail"
}

# ---------------------------------------------------------------- profile arms
run_profile_arm() { # <arm> <f8|q4|q4h> [extra env ...]
    local arm=$1 kind=$2; shift 2
    local model lm nkvo perf_n pass=1
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 "$@")
    case "$kind" in
        f8)  model="$MODEL_F8"; lm=mmap; nkvo=0; aenv+=(GGML_GAUDI_WEIGHT_ON_DEVICE=1) ;;
        q4)  model="$MODEL_Q4"; lm=dio;  nkvo=0 ;;
        q4h) model="$MODEL_Q4"; lm=dio;  nkvo=1 ;;
        *) echo "h1426: bad model kind '$kind'" >&2; exit 2 ;;
    esac
    local log="$OUT/h1426_${arm}.${REV}.log"
    local csv="$OUT/h1426_prof_${arm}.${REV}.csv"
    local lpre="$OUT/h1426_lpre_${arm}.${REV}.csv"
    local census="$OUT/h1426_census_${arm}.${REV}.txt"
    [ -f "$model" ] || { echo "h1426: model missing: $model" >&2; exit 1; }
    local f
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1426: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    for b in ./llama-bench ./gguf_types.py; do
        [ -f "$b" ] || { echo "h1426: missing $b in $TREE" >&2; exit 1; }
    done
    perf_n=$(perf_logger_count)
    if [ "$perf_n" -le 0 ]; then
        echo "h1426: $arm needs the profiling tree (libggml-gaudi.so lacks PERF_LOGGER)" >&2
        exit 1
    fi
    aenv+=(
        "GGML_GAUDI_PROFILE=$csv"
        "GGML_GAUDI_OP_TRACE=1"
        "GGML_GAUDI_LAUNCH_TIMING=1"
        "GGML_GAUDI_LPRE_SPLIT=$lpre"
    )
    rm -f "$csv" "$lpre"

    # tensor-type census (GGUF tensor-info block only; no model load)
    {
        echo "=== h1426 census $arm model=$model rev=$REV $(date -u +%FT%TZ) ==="
        python3 -I ./gguf_types.py "$model" \
            --type iq4_xs --type iq4_nl --type q6_K --type q8_0 --type f8_e4m3 \
            --type q4_0 --type q4_K --type q5_K --type bf16 --type f16 2>&1
    } >"$census"

    {
        echo "=== h1426 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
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
    local bl
    bl=$(grep -aE 'pp64\+tg128' "$log" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | cut -c1-200)

    # Cache-on gate: the cache-ON arms need FINAL hits > 0. A PASS_CACHE=0
    # twin has no prepared-pass table at all, and the launcher prints no FINAL
    # line when pc_hits + pc_misses == 0 (gaudi-launch-hlthunk.cpp:269); for a
    # twin require the [gaudi-knobs] header to show PASS_CACHE=0, the L10
    # census line present, and no FINAL hits.
    local pc_on=1 e
    for e in "${aenv[@]}"; do
        [ "$e" = "GGML_GAUDI_PASS_CACHE=0" ] && pc_on=0
    done

    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    if [ "$pc_on" = 1 ]; then
        [ "$HITS" -gt 0 ] || pass=0
        [ -n "$L10_LINE" ] || pass=0
    else
        grep -a '\[gaudi-knobs\]' "$log" 2>/dev/null | tail -1 | grep -q 'GGML_GAUDI_PASS_CACHE=0' || pass=0
        grep -aq 'L10 census:' "$log" || pass=0
        [ "$HITS" = 0 ] || pass=0
    fi
    [ "$p_rows" -gt 0 ] || pass=0
    [ "$g_rows" -ge 64 ] || pass=0
    [ "$t_rows" -ge 32 ] || pass=0
    [ "$census_ok" = 1 ] || pass=0
    [ "$lpre_ok" = 1 ] || pass=0
    [ "$perf_n" -gt 0 ] || pass=0
    [ -n "$bl" ] || pass=0

    print_verdict "$arm" "$log" "$csv" "$rc" "$pass" \
        "bench: ${bl:-(none)}" \
        "csv: pass=$p_rows graph=$g_rows op=$o_rows token=$t_rows" \
        "census: ok=$census_ok lines=$(wc -l <"$census" 2>/dev/null || echo 0)" \
        "lpre_all: $lpre_ok" \
        "l10_gate: $([ "$pc_on" = 1 ] && echo cache-on || echo cache-off-twin)" \
        "lib_perf_logger_strings: $perf_n"
    exit $?
}

# ---------------------------------------------------------------- split census arms
run_split_arm() { # <arm> <f8|q4> [extra env ...]
    local arm=$1 kind=$2; shift 2
    local model lm nkvo perf_n pass=1
    local -a aenv=("${BASE_ENV[@]}" GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_SCHED_DEBUG=2 "$@")
    case "$kind" in
        f8)  model="$MODEL_F8"; lm=mmap; nkvo=0; aenv+=(GGML_GAUDI_WEIGHT_ON_DEVICE=1) ;;
        q4)  model="$MODEL_Q4"; lm=dio;  nkvo=0 ;;
        *) echo "h1426: bad model kind '$kind'" >&2; exit 2 ;;
    esac
    local log="$OUT/h1426_${arm}.${REV}.log"
    [ -f "$model" ] || { echo "h1426: model missing: $model" >&2; exit 1; }
    local f
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so; do
        [ -f "$f" ] || { echo "h1426: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    [ -f ./llama-bench ] || { echo "h1426: missing ./llama-bench in $TREE" >&2; exit 1; }
    perf_n=$(perf_logger_count)

    {
        echo "=== h1426 $arm @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "binary: $(md5sum ./llama-bench ./libggml-gaudi.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "model: $model"
        echo "cmd: ./llama-bench -m $model -p 0 -n 4 -r 1 -ngl 99 -nkvo $nkvo -lm $lm -v"
        for f in "${aenv[@]}"; do echo "  env $f"; done
        echo "--- BEGIN $arm ---"
    } >"$log" 2>&1

    GENV=("${aenv[@]}")
    run_to_log "$log" "$TMO_SPLIT" ./llama-bench -m "$model" -p 0 -n 4 -r 1 -ngl 99 -nkvo "$nkvo" -lm "$lm" -v
    local rc=$RUN_RC
    collect_counts "$log"

    local n_splits=0 n_nodes=0 reserve bl
    n_splits=$(grep -ac '## SPLIT #' "$log" || true)
    n_nodes=$(grep -aEc 'node #[ ]*[0-9]+' "$log" || true)
    reserve=$(grep -a 'sched_reserve: graph' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    bl=$(grep -aE '\| *tg4 *\|' "$log" 2>/dev/null | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | cut -c1-200)

    [ "$rc" = 0 ] || pass=0
    [ "$FAULT" = 0 ] || pass=0
    [ "$STOP" = 0 ] || pass=0
    [ "$MOCK" = 0 ] || pass=0
    [ "$ERRH" = 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$n_splits" -gt 0 ] || pass=0
    [ "$n_nodes" -gt 0 ] || pass=0
    [ -n "$reserve" ] || pass=0
    [ -n "$bl" ] || pass=0

    print_verdict "$arm" "$log" "" "$rc" "$pass" \
        "bench: ${bl:-(none)}" \
        "splits: markers=$n_splits nodes=$n_nodes" \
        "reserve: ${reserve:-(missing)}" \
        "lib_perf_logger_strings: $perf_n"
    exit $?
}

usage() {
    echo "usage: h1426_probe.sh smoke | p_f8 | p_f8_0 | p_q4 | p_q4_0 | p_q4h | p_q4h_0 | o_f8 | o_f8_0 | o_q4 | o_q4_0 | h_f8 | sd_f8 | sd_q4" >&2
    exit 2
}

ARM="${1:-}"
[ -n "$ARM" ] || usage

case "$ARM" in
    smoke)          run_smoke "$ARM"; exit $? ;;
    p_f8)           run_profile_arm "$ARM" f8 ;;
    p_f8_0)         run_profile_arm "$ARM" f8 GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 ;;
    p_q4)           run_profile_arm "$ARM" q4 ;;
    p_q4_0)         run_profile_arm "$ARM" q4 GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 ;;
    p_q4h)          run_profile_arm "$ARM" q4h ;;
    p_q4h_0)        run_profile_arm "$ARM" q4h GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 ;;
    o_f8)           run_profile_arm "$ARM" f8 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ;;
    o_f8_0)         run_profile_arm "$ARM" f8 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PASS_CACHE=0 ;;
    o_q4)           run_profile_arm "$ARM" q4 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 ;;
    o_q4_0)         run_profile_arm "$ARM" q4 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_PASS_CACHE=0 ;;
    h_f8)           run_profile_arm "$ARM" f8 GGML_GAUDI_BATCH_CHUNKS=1 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_FP8_MOE_HOIST=1 ;;
    sd_f8)          run_split_arm "$ARM" f8 ;;
    sd_q4)          run_split_arm "$ARM" q4 ;;
    *)              usage ;;
esac
echo "[h1426 $ARM done @ rev=$REV]"
exit 0
