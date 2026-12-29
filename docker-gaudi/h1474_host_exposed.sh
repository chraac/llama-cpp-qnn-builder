#!/bin/bash
# h1474 Phase-B card driver -- 27B Q4 decode exposed-host wall budget.
#
# Runs INSIDE the device container, from the PROFILING tree
# (-DGGML_GAUDI_PROFILING=on, e.g. build_gaudi_h1474_prof; the tree must carry
# the staged libscal.so / libhl_logger.so / kernels/tpc_func_lut*.bin):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1474_prof -- bash ./h1474_host_exposed.sh <arm>
# (copy this driver into that tree first: run_device.sh ships the build tree,
# not docker-gaudi/.)
#
# ARMS (ONE arm per invocation, ONE fresh llama-bench process per arm)
#   p_r1   product carrier, cache ON, device KV, CSV profiler ON (PROFILE=<csv>)
#   p_r2   same as p_r1, fresh process (A/A product repeat)
#   p_r3   same as p_r1, fresh process (h1475 third product repeat)
#   p_nop  same command/env with GGML_GAUDI_PROFILE unset (no CSV); own invocation
#
# Optional second argument: output tag (h1474 default | h1475). With h1475 the
# log and CSV are written under .../gaudi/h1475/ so h1474 artifacts are untouched.
#
# Recipe (plan h1474 / h1475): ./llama-bench -m models/Qwen3.8-27B-q4.gguf
#   -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v
# Regime: inherited GGML_GAUDI_*/GAUDI_*/GGML_SCHED_DEBUG unset first; BASE =
# LAUNCH=hlthunk, KERNEL_PATH=<tree>/kernels, REQUIRE_DEVICE=1, REQUIRE_LUTS=1,
# PASS_CACHE=1, SET_ROWS_STRIDED=1, BATCH=1 (explicit batch path, h1475). No
# in-tree timing knob (LAUNCH_TIMING, LPRE_SPLIT, SCAL_PASS_TIMING,
# HOST_CPU_TIMER, FOLD_TIME, OP_TRACE, Q8_TRACE) and never BATCH=0 /
# BATCH_CHUNKS. The profiling tree is required for every arm (PERF_LOGGER
# strings > 0); only the product arms write a CSV.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/<tag>/:
#   <tag>_<arm>.<rev>.log
#   <tag>_prof_<arm>.<rev>.csv   (product arms only)
set -u

ARM="${1:-}"
case "$ARM" in
    p_r1|p_r2|p_r3|p_nop) ;;
    *) echo "usage: $0 <p_r1|p_r2|p_r3|p_nop> [h1474|h1475]" >&2; exit 2 ;;
esac
TAG="${2:-h1474}"
case "$TAG" in
    h1474|h1475) ;;
    *) echo "usage: $0 <p_r1|p_r2|p_r3|p_nop> [h1474|h1475]" >&2; exit 2 ;;
esac

TREE="${H1474_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1474: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/${TAG}"
mkdir -p "$OUT" || exit 1

MODEL=""
for _c in models/Qwen3.8-27B-q4.gguf /mnt/models/Qwen3.8-27B-q4.gguf; do
    [ -f "$_c" ] && MODEL="$_c" && break
done
[ -n "$MODEL" ] || { echo "h1474: 27B Q4 model missing (models/Qwen3.8-27B-q4.gguf)" >&2; exit 1; }

for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so \
         libggml-gaudi.so llama-bench build_rev.txt; do
    [ -f "$f" ] || { echo "h1474: missing $f in $TREE -- refusing to run" >&2; exit 1; }
done

ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1474_TIMEOUT:-3600}"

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
    "GGML_GAUDI_SET_ROWS_STRIDED=1"
    "GGML_GAUDI_BATCH=1"
)

LOG="$OUT/${TAG}_${ARM}.${REV}.log"
CSV="$OUT/${TAG}_prof_${ARM}.${REV}.csv"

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
    local kinds="(none — profiler off)"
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

perf_n=$(perf_logger_count)
if [ "$perf_n" -le 0 ]; then
    echo "h1474: $ARM needs the profiling tree (libggml-gaudi.so lacks PERF_LOGGER)" >&2
    exit 1
fi

GENV=("${BASE_ENV[@]}")
if [ "$ARM" = "p_nop" ]; then
    # profiler OFF: GGML_GAUDI_PROFILE must be absent from the child env
    PROF_STATE="OFF (GGML_GAUDI_PROFILE unset)"
else
    rm -f "$CSV"
    GENV+=("GGML_GAUDI_PROFILE=$CSV")
    PROF_STATE="ON ($CSV)"
fi

{
    echo "=== ${TAG} $ARM @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "build_rev.txt: $REV (read from tree; not gated)"
    echo "binary_md5: $(md5sum ./llama-bench ./libggml-gaudi.so ./libscal.so ./libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\n' ' ')"
    echo "lib_perf_logger_strings: $perf_n"
    echo "model: $MODEL ($(stat -c %s "$MODEL" 2>/dev/null || echo '?') B)"
    echo "cmd: ./llama-bench -m $MODEL -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v"
    echo "profiler: $PROF_STATE"
    for f in "${GENV[@]}"; do echo "  env $f"; done
    echo "policy: ONE arm per invocation; ONE fresh process per arm; inherited GGML_GAUDI_*/GAUDI_*/GGML_SCHED_DEBUG unset; cache ON; device KV; no in-tree timing knobs; profiling tree required; profiled wall is diagnostic, never a timing gate"
    echo "--- BEGIN $ARM ---"
} >"$LOG" 2>&1

GENV_CMD=(./llama-bench -m "$MODEL" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
run_to_log "$LOG" "$TMO" "${GENV_CMD[@]}"
rc=$RUN_RC
collect_counts "$LOG"

p_rows=0 g_rows=0 o_rows=0 t_rows=0 gap_rows=0 copy_rows=0
if [ "$ARM" != "p_nop" ] && [ -f "$CSV" ]; then
    p_rows=$(grep -ac '^pass,' "$CSV" || true)
    g_rows=$(grep -ac '^graph,' "$CSV" || true)
    o_rows=$(grep -ac '^op,' "$CSV" || true)
    t_rows=$(grep -ac '^token,' "$CSV" || true)
    gap_rows=$(grep -ac '^gap,' "$CSV" || true)
    copy_rows=$(grep -ac '^copy,' "$CSV" || true)
fi
pc_knob=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_PASS_CACHE=[^ ]*' | head -1)
batch_knob=$(printf '%s' "$KNOBS" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)

pass=1
[ "$rc" = 0 ] || pass=0
[ "$FAULT" = 0 ] || pass=0
[ "$STOP" = 0 ] || pass=0
[ "$MOCK" = 0 ] || pass=0
[ "$ERRH" = 0 ] || pass=0
[ "$ATT" -gt 0 ] || pass=0
[ "$HITS" -gt 0 ] || pass=0
[ -n "$L10_LINE" ] || pass=0
[ "$pc_knob" = "GGML_GAUDI_PASS_CACHE=1" ] || pass=0
[ "$batch_knob" = "GGML_GAUDI_BATCH=1" ] || pass=0
[ "$perf_n" -gt 0 ] || pass=0
if [ "$ARM" = "p_nop" ]; then
    grep -aq '^profiler: OFF' "$LOG" || pass=0
    grep -aq '^  env GGML_GAUDI_PROFILE=' "$LOG" && pass=0
else
    [ "$p_rows" -gt 0 ] || pass=0
    [ "$g_rows" -gt 0 ] || pass=0
    [ "$o_rows" -gt 0 ] || pass=0
    [ "$t_rows" -ge 257 ] || pass=0
    [ "$gap_rows" -gt 0 ] || pass=0
    [ "$copy_rows" -gt 0 ] || pass=0
fi

if [ "$ARM" = "p_nop" ]; then
    print_verdict "$ARM" "$LOG" "" "$rc" "$pass" \
        "profiler: $PROF_STATE" \
        "l10_gate: cache-on knob=$pc_knob batch=$batch_knob hits=$HITS" \
        "lib_perf_logger_strings: $perf_n"
else
    print_verdict "$ARM" "$LOG" "$CSV" "$rc" "$pass" \
        "profiler: $PROF_STATE" \
        "csv: pass=$p_rows graph=$g_rows op=$o_rows token=$t_rows gap=$gap_rows copy=$copy_rows" \
        "l10_gate: cache-on knob=$pc_knob batch=$batch_knob hits=$HITS" \
        "lib_perf_logger_strings: $perf_n"
fi
exit $?
