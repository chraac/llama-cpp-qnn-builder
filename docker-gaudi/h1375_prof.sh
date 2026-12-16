#!/bin/bash
# h1375 -- host whole-process profiling of Gaudi2 27B decode and the model-free
# pass path, with clean tool detection and a recorded fallback chain.
#
# Run INSIDE the device container from the mounted build tree (copy this script
# into the build tree first; run_device.sh only syncs the tree, compose,
# run_in_container.sh and p1_race.sh):
#
#   ./h1375_prof.sh <arm> [run-label]        ONE arm per invocation
#
# Arms:
#   toolcheck   read-only container tool/permission/symbol check (no model/device job)
#   p1_base     unprofiled 27B cache-on wall baseline (in-tree instruments only)
#   p1_stat     P1: perf stat on 27B -p 512 -n 256 -r 1 (fallback: in-tree)
#   p2_record   P2: perf record -F 999 -g --call-graph dwarf|fp on 27B short decode
#               (lp 0 -n 256 -r 1); fallback chain recorded:
#               perf record -> strace -c -> valgrind callgrind (reduced probe)
#               -> in-tree timers
#   p3_ops1     P3: same profile on ./gaudi-pass21-probe --ops 1 --k 5120
#               --rows 1 --iters 1000 --warmup 10 (cache ON)
#   p3_ops8     P3: same profile on --ops 8 (cache ON)
#   p4_strace   P4: strace -c -f on 27B -p 0 -n 32 -r 1 (fallback perf trace
#               -s -> in-tree timers; strace wall is diagnostic only)
#   p5_nkvo1    P5: same short profile as P2 with -nkvo 1 (CPU-attention regime)
#
# Safety:
#  * one arm per invocation; every child is a fresh process (the backend knobs
#    are process-lifetime constructor reads);
#  * all inherited GGML_GAUDI_* and GAUDI_SUBMIT are removed before every run;
#    the arm sets only existing knobs, all already forwarded by
#    docker-gaudi/docker-compose-run.yml -- no compose change or new knob;
#  * cache ON (GGML_GAUDI_PASS_CACHE=1); every non-toolcheck arm is gated on
#    L10 hits > 0, rc=0, card attestation, and no device-fault signature;
#  * the C1 state is flagless (no CLOSER_FUSED / CLOSER_SKIP_1Q assignment);
#    the tree's exact rev/md5s and the C1/SKIP_1Q default state are written in
#    every log header.  Profiled wall time is diagnostic, NEVER a timing gate.
#
# Outputs under $H_OUT (default /mnt/run_logs/gaudi/phase4r_hostprof, fetched to
# run_logs/gaudi/device/phase4r_hostprof/):
#   h1375prof_<arm>_<run>.<rev>.log / .out / .csv
#   .perf.data, .perf.script.txt, .perf.report_self.txt,
#   .perf.report_children.txt, .perf.report_dso.txt,
#   .perf.report_callgraph.txt, .perf_stat.txt, .strace_c.txt,
#   .callgrind.out, .refusal.txt, .toolcheck.txt
#   attestation_placeholder.<rev>.txt
#
# Seams: H_TREE (default /mnt/build_gaudi), H_OUT, H_TIMEOUT (default 300 s;
# tool preflights are 20 s).
set -u

PFX=h1375prof
TREE="${H_TREE:-/mnt/build_gaudi}"
OUT="${H_OUT:-/mnt/run_logs/gaudi/phase4r_hostprof}"
TMO="${H_TIMEOUT:-300}"
M27=models/Qwen3.8-27B-q4.gguf
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'

# The tree state handed to this session (item 0, 2026-12-16): a dirty-worktree
# build of dev 7fef9ae22e with the C1 flip + h1373 skip-1q edits.  Recorded in
# every log; a mismatch is flagged, never hidden.
EXPECT_REV=7fef9ae22e
EXPECT_LIB_MD5=23bdde5137bad071d8a3e3758f6a87cf
STATE_NOTE='C1 GGML_GAUDI_BATCH_CLOSER_FUSED default ON (flagless, unset/empty); GGML_GAUDI_BATCH_CLOSER_SKIP_1Q default OFF (empty); binary carries uncommitted h1373 edits on dev 7fef9ae22e'

ARM="${1:-}"
RUN="${2:-p1}"

die() { echo "$PFX: $*" >&2; exit 1; }

case "$ARM" in
    toolcheck|p1_base|p1_stat|p2_record|p3_ops1|p3_ops8|p4_strace|p5_nkvo1) ;;
    *)
        echo "usage: $0 <toolcheck|p1_base|p1_stat|p2_record|p3_ops1|p3_ops8|p4_strace|p5_nkvo1> [run-label]" >&2
        exit 2 ;;
esac

[ -d "$TREE" ] || die "no such tree: $TREE (run inside the device container)"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
mkdir -p "$OUT" || die "cannot create $OUT"

BASE="$OUT/${PFX}_${ARM}_${RUN}.${REV}"
LOG="$BASE.log"
OUTFILE="$BASE.out"
CSV="$BASE.csv"
REFUSAL="$BASE.refusal.txt"
: > "$LOG"; : > "$OUTFILE"; rm -f "$CSV" "$REFUSAL"

say() { echo "$@" | tee -a "$LOG"; }

# Never inherit a knob.  GAUDI_SUBMIT is also cleared; only this arm's RUN_ENV
# reaches the backend.  (Existing knobs only; no new knob anywhere.)
UNSET_ARGS=(-u GAUDI_SUBMIT)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
export LD_LIBRARY_PATH="$TREE_ABS:/usr/local/lib"

# Common arm environment: cache ON, profiling build CSV, in-tree host/timing
# timers on every arm (the fallback evidence and the perf cross-check).
RUN_ENV=(
    "GGML_GAUDI_KERNEL_PATH=$TREE_ABS/kernels"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_PASS_CACHE=1"
    "GGML_GAUDI_PROFILE=$CSV"
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_SCAL_PASS_TIMING=1"
    "GGML_GAUDI_HOST_CPU_TIMER=1"
    "GGML_GAUDI_FOLD_TIME=1"
)

write_header() {
    local lib_md5
    lib_md5="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}')"
    {
        echo "=== $PFX $ARM/$RUN @ rev=$REV $(date -u +%FT%TZ) container=$(hostname 2>/dev/null) ==="
        echo "tree=$TREE_ABS"
        echo "binary_md5: $(md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./gaudi-pass21-probe ./kernels/closer_fused_gaudi2.o ./kernels/tpc_func_lut.bin ./kernels/tpc_func_lut32.bin ./libscal.so ./libhl_logger.so 2>/dev/null | tr '\n' ' ')"
        echo "state_expected: rev=$EXPECT_REV libggml-gaudi.so=$EXPECT_LIB_MD5 ; $STATE_NOTE"
        if [ "$REV" = "$EXPECT_REV" ] && [ "$lib_md5" = "$EXPECT_LIB_MD5" ]; then
            echo "state_match: MATCH (build_rev and libggml-gaudi.so md5 equal the item-0 tree state; flagless C1 ON / SKIP_1Q OFF)"
        else
            echo "state_match: MISMATCH (actual rev=$REV lib=$lib_md5; expected rev=$EXPECT_REV lib=$EXPECT_LIB_MD5) -- record actual state, do not compare across trees"
        fi
        echo "env_policy: inherited GGML_GAUDI_*/GAUDI_SUBMIT unset per arm; arm env: ${RUN_ENV[*]}"
        echo "profiling_policy: ONE arm per invocation; cache ON; L10 hits>0 gate; profiled wall is diagnostic, not a timing gate"
    } >> "$LOG" 2>&1
}

ensure_attest_placeholder() {
    local att="$OUT/attestation_placeholder.$REV.txt"
    if [ ! -e "$att" ]; then
        cat > "$att" <<EOF
=== $PFX attestation placeholder rev=$REV ===
card host: chraac@192.168.1.115 (host-side journalctl -k + docker ps + pgrep; NOT visible from inside the container)
expected baseline: resets=38; containers=0; procs=0; since-window fault lines=0
TODO at card phase (host-side, read-only):
  journalctl -k --since <window start> | grep -Ec 'Successfully finished resetting'   # resets unchanged
  journalctl -k --since <window start> | grep -Ec 'tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'  # 0
  docker ps -q | wc -l ; pgrep -af 'llama-bench|gaudi-pass21-probe' | wc -l           # 0 / 0
arm log (one line per invocation):
EOF
    fi
    echo "arm=$ARM run=$RUN start=$(date -u +%FT%TZ) rev=$REV lib_md5=$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}')" >> "$att"
}
ATT_PLACEHOLDER="$OUT/attestation_placeholder.$REV.txt"
ensure_attest_placeholder

record_refusal() { # <tool> <rc> <description> [file-with-raw-output]
    local tool="$1" rc="$2" desc="$3" src="${4:-}"
    {
        echo "=== REFUSAL $tool rc=$rc @ $(date -u +%FT%TZ) arm=$ARM run=$RUN ==="
        echo "what: $desc"
        if [ -n "$src" ] && [ -f "$src" ]; then
            echo "--- raw output (tail) ---"
            tail -n 80 "$src"
        fi
        echo "=== END REFUSAL $tool ==="
    } >> "$REFUSAL"
    say "REFUSAL tool=$tool rc=$rc desc=$desc"
}

TMP_PRE="${TMPDIR:-/tmp}/h1375_pre.$$"
cleanup() { rm -f "$TMP_PRE".*; }
trap cleanup EXIT

# ---------------------------------------------------------------------------
# toolcheck arm: read-only container tool/permission/symbol inventory
# ---------------------------------------------------------------------------
if [ "$ARM" = "toolcheck" ]; then
    TC="$BASE.toolcheck.txt"
    : > "$TC"
    write_header
    {
        echo "== h1375 container toolcheck $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
        echo "host: $(hostname 2>/dev/null) user: $(id -un 2>/dev/null) uid=$(id -u 2>/dev/null)"
        echo "kernel: $(uname -a 2>&1)"
        echo "--- perf ---"
        if command -v perf >/dev/null 2>&1; then
            perf --version 2>&1
        else
            echo "perf: NOT FOUND in container"
        fi
        echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>&1)"
        echo "kptr_restrict: $(cat /proc/sys/kernel/kptr_restrict 2>&1)"
        echo "--- /proc/self/status caps ---"
        grep -E '^(Uid|Gid|Cap(Inh|Prm|Eff|Bnd|Amb)|NoNewPrivs|Seccomp)' /proc/self/status 2>&1
        echo "--- capsh ---"
        if command -v capsh >/dev/null 2>&1; then timeout 5 capsh --print 2>&1; else echo "capsh: NOT FOUND"; fi
        echo "--- tools ---"
        for t in perf gdb valgrind callgrind_control strace gprof addr2line readelf nm objdump file gcc g++ make; do
            printf '%-18s ' "$t"; command -v "$t" || echo "NOT FOUND"
        done
        echo "--- ldconfig profile/malloc libs ---"
        ldconfig -p 2>/dev/null | grep -Ei 'profiler|tcmalloc|jemalloc|gperftools|libunwind|libdw|libbfd' || echo "none matched"
        echo "--- perf stat preflight (cycles,instructions,task-clock,context-switches,page-faults) ---"
        if command -v perf >/dev/null 2>&1; then
            timeout 10 perf stat -e cycles,instructions,task-clock,context-switches,page-faults true >"$TMP_PRE.tcstat" 2>&1
            echo "perf_stat_preflight_rc=$?"
            cat "$TMP_PRE.tcstat"
            echo "--- perf record preflight dwarf ---"
            timeout 10 perf record -F 999 -g --call-graph dwarf -o "$TMP_PRE.tcrec_d" true >"$TMP_PRE.tcrec_d.out" 2>&1
            echo "perf_record_dwarf_preflight_rc=$? data_bytes=$(wc -c < "$TMP_PRE.tcrec_d" 2>/dev/null || echo 0)"
            cat "$TMP_PRE.tcrec_d.out"
            echo "--- perf record preflight fp ---"
            timeout 10 perf record -F 999 -g --call-graph fp -o "$TMP_PRE.tcrec_f" true >"$TMP_PRE.tcrec_f.out" 2>&1
            echo "perf_record_fp_preflight_rc=$? data_bytes=$(wc -c < "$TMP_PRE.tcrec_f" 2>/dev/null || echo 0)"
            cat "$TMP_PRE.tcrec_f.out"
        else
            echo "perf_stat_preflight_rc=127 (perf absent)"
            echo "perf_record_dwarf_preflight_rc=127 (perf absent)"
            echo "perf_record_fp_preflight_rc=127 (perf absent)"
        fi
        echo "--- binary symbol/debug sections (binutils) ---"
        for f in libggml-gaudi.so gaudi-pass21-probe llama-bench llama-cli; do
            echo "== $f =="
            if command -v file >/dev/null 2>&1; then file "$f" 2>&1; fi
            if command -v readelf >/dev/null 2>&1; then
                readelf -S "$f" 2>/dev/null | grep -E '\.symtab|\.debug_info|\.debug_line|\.debug_frame|\.eh_frame|\.text'
            else
                echo "readelf: NOT FOUND"
            fi
        done
        echo "--- nproc/mem/ulimit ---"
        echo "nproc=$(nproc 2>/dev/null) memlock=$(ulimit -l 2>/dev/null)"
        free -h 2>/dev/null | head -3
        echo "== end toolcheck =="
    } > "$TC" 2>&1
    # also put the inventory in the arm log and summary
    cat "$TC" >> "$LOG"
    say "== $PFX toolcheck rev=$REV done ($(wc -l < "$TC") lines in $TC) =="
    grep -E '^(perf:|perf version|perf_event_paranoid|perf_stat_preflight_rc|perf_record_(dwarf|fp)_preflight_rc|/usr/bin/|/bin/)' "$TC" | sed 's/^/  /' | tee -a "$LOG"
    exit 0
fi

# Validate the tree artifacts needed by this arm.
[ -f build_rev.txt ] || die "no build_rev.txt"
for _f in tpc_func_lut.bin tpc_func_lut32.bin closer_fused_gaudi2.o; do
    [ -s "$TREE_ABS/kernels/$_f" ] || die "kernel artifact missing: kernels/$_f"
done
case "$ARM" in
    p1_base|p1_stat|p2_record|p4_strace|p5_nkvo1)
        [ -x ./llama-bench ] || die "llama-bench missing/not executable"
        [ -f "$M27" ] || die "27B model missing: $TREE_ABS/$M27"
        ;;
    p3_ops1|p3_ops8)
        [ -x ./gaudi-pass21-probe ] || die "gaudi-pass21-probe missing/not executable"
        ;;
esac

write_header

# ---------------------------------------------------------------------------
# common helpers: perf preflight, report extraction, fallbacks
# ---------------------------------------------------------------------------
PERF_STAT_OK=0
PERF_STAT_CACHE_OK=0
PERF_RECORD_OK=0
PERF_RECORD_CG=""

preflight_perf_stat() {
    if ! command -v perf >/dev/null 2>&1; then
        record_refusal perf 127 "perf not installed in the device container; no perf stat counters" ""
        return
    fi
    timeout 20 perf stat -e cycles,instructions,task-clock,context-switches,page-faults true >"$TMP_PRE.pstat" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ] && grep -q 'Performance counter stats' "$TMP_PRE.pstat" 2>/dev/null; then
        PERF_STAT_OK=1
    else
        record_refusal perf_stat_preflight "$rc" "perf stat -e cycles,instructions,task-clock,context-switches,page-faults true failed" "$TMP_PRE.pstat"
    fi
    timeout 20 perf stat -e cache-misses true >"$TMP_PRE.pcache" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
        PERF_STAT_CACHE_OK=1
    else
        echo "[note] cache-misses event refused rc=$rc (not fatal; omitted from P1 event list)" >> "$LOG"
    fi
}

preflight_perf_record() {
    if ! command -v perf >/dev/null 2>&1; then
        record_refusal perf 127 "perf not installed in the device container; no perf record samples" ""
        return
    fi
    local cg out data rc
    for cg in dwarf fp; do
        out="$TMP_PRE.prec.$cg"
        data="$TMP_PRE.pdata.$cg"
        rm -f "$data"
        timeout 20 perf record -F 999 -g --call-graph "$cg" -o "$data" true >"$out" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ] && [ -s "$data" ]; then
            PERF_RECORD_OK=1
            PERF_RECORD_CG="$cg"
            echo "[perf] record preflight OK with --call-graph $cg" >> "$LOG"
            return
        fi
        record_refusal "perf_record_preflight_${cg}" "$rc" "perf record -F 999 -g --call-graph $cg -o TMP true failed" "$out"
    done
}

# generate the raw report set from perf.data; non-fatal on individual report errors
generate_perf_reports() {
    local pdata="$1" err="$BASE.perf.report.err"
    : > "$err"
    perf script -i "$pdata" --max-stack 127 > "$BASE.perf.script.txt" 2>> "$err" || \
        echo "perf script failed rc=$?" >> "$err"
    perf report --stdio --no-children --sort symbol,dso --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_self.txt" 2>> "$err" || echo "perf report self failed rc=$?" >> "$err"
    perf report --stdio --children --sort symbol,dso --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_children.txt" 2>> "$err" || echo "perf report children failed rc=$?" >> "$err"
    perf report --stdio --no-children --sort dso --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_dso.txt" 2>> "$err" || echo "perf report dso failed rc=$?" >> "$err"
    perf report --stdio --no-children --sort symbol,dso --call-graph graph,0.5,caller --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_callgraph.txt" 2>> "$err" || echo "perf report callgraph failed rc=$?" >> "$err"
    # best-effort annotation of the top self symbols (simple symbol names only)
    local top="$BASE.perf.annotate.txt" sym n=0
    : > "$top"
    while IFS= read -r sym; do
        [ -n "$sym" ] || continue
        n=$((n + 1))
        [ "$n" -le 8 ] || break
        echo "=== annotate $sym ===" >> "$top"
        timeout 30 perf annotate --stdio -i "$pdata" -s "$sym" >> "$top" 2>> "$err" || true
    done < <(awk '/^[ ]*[0-9]+\.[0-9]+%/{print $2; if(++c==8) exit}' "$BASE.perf.report_self.txt" 2>/dev/null)
}

run_in_tree() { # runs target with common profiling env; stdout->OUTFILE, stderr->LOG
    timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} "$@" \
        > "$OUTFILE" 2>> "$LOG"
}

try_strace_fallback() { # <outfile> <cmd...>  -> returns 0 if strace produced a summary
    local sfile="$1"; shift
    if ! command -v strace >/dev/null 2>&1; then
        record_refusal strace 127 "strace not installed in the device container" ""
        return 1
    fi
    rm -f "$sfile"
    timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        strace -c -f -o "$sfile" -- "$@" > "$OUTFILE" 2>> "$LOG"
    local rc=$?
    if [ "$rc" -eq 0 ] && [ -s "$sfile" ]; then
        echo "[fallback] strace -c -f rc=0 summary=$sfile target_out=$OUTFILE (strace wall diagnostic only)" >> "$LOG"
        return 0
    fi
    record_refusal strace_run "$rc" "strace -c -f on fallback command failed" "$OUTFILE"
    return 1
}

try_valgrind_fallback() { # reduced model-free probe under callgrind
    if ! command -v valgrind >/dev/null 2>&1; then
        record_refusal valgrind 127 "valgrind/callgrind not installed in the device container" ""
        return 1
    fi
    local cgout="$BASE.callgrind.out" vout="$BASE.callgrind.stdout"
    rm -f "$cgout" "$vout"
    timeout 120 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        valgrind --tool=callgrind --callgrind-out-file="$cgout" -- \
        ./gaudi-pass21-probe --ops 1 --k 5120 --rows 1 --iters 50 --warmup 5 \
        > "$vout" 2>> "$LOG"
    local rc=$?
    if [ "$rc" -eq 0 ] && [ -s "$cgout" ]; then
        echo "[fallback] valgrind callgrind rc=0 output=$cgout (reduced probe iters=50; diagnostic)" >> "$LOG"
        return 0
    fi
    record_refusal valgrind_run "$rc" "valgrind --tool=callgrind reduced probe failed" "$vout"
    return 1
}

# Pattern for P2/P3/P5: perf record -> strace -c -> callgrind -> in-tree timers
profile_with_fallbacks() { # <outcome-var-file-prefix> <cmd...>
    local pdata="$BASE.perf.data"
    local rc tool outcome
    preflight_perf_record
    if [ "$PERF_RECORD_OK" = 1 ]; then
        rm -f "$pdata"
        timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
            perf record -F 999 -g --call-graph "$PERF_RECORD_CG" -o "$pdata" -- "$@" \
            > "$OUTFILE" 2>> "$LOG"
        rc=$?
        if [ "$rc" -eq 0 ] && [ -s "$pdata" ]; then
            generate_perf_reports "$pdata"
            echo "[perf] record rc=0 data=$pdata cg=$PERF_RECORD_CG" >> "$LOG"
            TOOL="perf_record_$PERF_RECORD_CG"; OUTCOME="perf_record"; LAST_RC=0
            return 0
        fi
        record_refusal perf_record_run "$rc" "perf record run failed or produced no perf.data" "$LOG"
    fi

    # fallback 1: strace -c -f on a shortened target if the caller supplied one
    if [ "${#STRACE_CMD[@]}" -gt 0 ]; then
        if try_strace_fallback "$BASE.strace_c.txt" "${STRACE_CMD[@]}"; then
            TOOL="strace"; OUTCOME="fallback_strace"; LAST_RC=0
            return 0
        fi
    else
        if try_strace_fallback "$BASE.strace_c.txt" "$@"; then
            TOOL="strace"; OUTCOME="fallback_strace"; LAST_RC=0
            return 0
        fi
    fi

    # fallback 2: valgrind callgrind on a reduced model-free probe
    try_valgrind_fallback >/dev/null 2>&1 || true

    # fallback 3: in-tree timers on the intended target
    : > "$OUTFILE"
    run_in_tree "$@"
    rc=$?
    TOOL="in_tree_timers"; OUTCOME="fallback_intree"; LAST_RC="$rc"
    echo "[fallback] in-tree timers target rc=$rc env has PROFILE/LAUNCH_TIMING/SCAL_PASS_TIMING/HOST_CPU_TIMER/FOLD_TIME" >> "$LOG"
    return "$rc"
}

TOOL=""; OUTCOME=""; LAST_RC=0
declare -a STRACE_CMD=()

# ---------------------------------------------------------------------------
# arm dispatch
# ---------------------------------------------------------------------------
case "$ARM" in
    p1_base)
        CMD=(./llama-bench -m "$M27" -p 512 -n 256 -r 1 -ngl 99 -lm dio)
        : > "$OUTFILE"
        run_in_tree "${CMD[@]}"
        LAST_RC=$?
        TOOL="in_tree_baseline"; OUTCOME="baseline_unprofiled"; ;;
    p1_stat)
        CMD=(./llama-bench -m "$M27" -p 512 -n 256 -r 1 -ngl 99 -lm dio)
        preflight_perf_stat
        if [ "$PERF_STAT_OK" = 1 ]; then
            PSTAT="$BASE.perf_stat.txt"
            events="cycles,instructions,task-clock,context-switches,page-faults"
            [ "$PERF_STAT_CACHE_OK" = 1 ] && events="$events,cache-misses"
            timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                perf stat -e "$events" -o "$PSTAT" -- "${CMD[@]}" > "$OUTFILE" 2>> "$LOG"
            LAST_RC=$?
            if [ "$LAST_RC" -eq 0 ] && [ -s "$PSTAT" ] && grep -q 'Performance counter stats' "$PSTAT" 2>/dev/null; then
                TOOL="perf_stat"; OUTCOME="perf_stat"
            else
                record_refusal perf_stat_run "$LAST_RC" "perf stat run failed or produced no counters" "$PSTAT"
                : > "$OUTFILE"
                run_in_tree "${CMD[@]}"
                LAST_RC=$?
                TOOL="in_tree_timers"; OUTCOME="fallback_intree"
            fi
        else
            : > "$OUTFILE"
            run_in_tree "${CMD[@]}"
            LAST_RC=$?
            TOOL="in_tree_timers"; OUTCOME="fallback_intree"
        fi ;;
    p2_record)
        CMD=(./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -lm dio)
        STRACE_CMD=(./llama-bench -m "$M27" -p 0 -n 32 -r 1 -ngl 99 -lm dio)
        profile_with_fallbacks "${CMD[@]}"
        LAST_RC=$? ;;
    p3_ops1)
        CMD=(./gaudi-pass21-probe --ops 1 --k 5120 --rows 1 --iters 1000 --warmup 10)
        profile_with_fallbacks "${CMD[@]}"
        LAST_RC=$? ;;
    p3_ops8)
        CMD=(./gaudi-pass21-probe --ops 8 --k 5120 --rows 1 --iters 1000 --warmup 10)
        profile_with_fallbacks "${CMD[@]}"
        LAST_RC=$? ;;
    p4_strace)
        CMD=(./llama-bench -m "$M27" -p 0 -n 32 -r 1 -ngl 99 -lm dio)
        if try_strace_fallback "$BASE.strace_c.txt" "${CMD[@]}"; then
            TOOL="strace"; OUTCOME="strace"; LAST_RC=0
        else
            # try perf trace summary as the second option (plan P4)
            PT_FILE="$BASE.perf_trace.txt"
            if command -v perf >/dev/null 2>&1; then
                timeout 15 perf trace -s true >"$TMP_PRE.ptrace" 2>&1
                prc=$?
                if [ "$prc" -eq 0 ]; then
                    timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                        perf trace -s -o "$PT_FILE" -- "${CMD[@]}" > "$OUTFILE" 2>> "$LOG"
                    LAST_RC=$?
                    if [ "$LAST_RC" -eq 0 ] && [ -s "$PT_FILE" ]; then
                        TOOL="perf_trace"; OUTCOME="perf_trace"
                    else
                        record_refusal perf_trace_run "$LAST_RC" "perf trace -s run failed" "$LOG"
                        : > "$OUTFILE"; run_in_tree "${CMD[@]}"; LAST_RC=$?
                        TOOL="in_tree_timers"; OUTCOME="fallback_intree"
                    fi
                else
                    record_refusal perf_trace_preflight "$prc" "perf trace -s true failed" "$TMP_PRE.ptrace"
                    : > "$OUTFILE"; run_in_tree "${CMD[@]}"; LAST_RC=$?
                    TOOL="in_tree_timers"; OUTCOME="fallback_intree"
                fi
            else
                record_refusal perf 127 "perf not installed (perf trace fallback unavailable)" ""
                : > "$OUTFILE"; run_in_tree "${CMD[@]}"; LAST_RC=$?
                TOOL="in_tree_timers"; OUTCOME="fallback_intree"
            fi
        fi ;;
    p5_nkvo1)
        CMD=(./llama-bench -m "$M27" -p 0 -n 256 -r 1 -ngl 99 -nkvo 1 -lm dio)
        STRACE_CMD=(./llama-bench -m "$M27" -p 0 -n 32 -r 1 -ngl 99 -nkvo 1 -lm dio)
        profile_with_fallbacks "${CMD[@]}"
        LAST_RC=$? ;;
esac

# ---------------------------------------------------------------------------
# parse, gates, summary, attestation placeholder line
# ---------------------------------------------------------------------------
attr="$(grep -am1 "$ATTR" "$LOG" 2>/dev/null || true)"
mock="$(grep -am1 'MOCK launcher' "$LOG" 2>/dev/null || true)"
knobsline="$(grep -a '^\[gaudi-knobs\]' "$LOG" | tail -1 || true)"
fused_knob="$(printf '%s' "$knobsline" | grep -o 'GGML_GAUDI_BATCH_CLOSER_FUSED=[^ ]*' | tail -1 || true)"
skip_knob="$(printf '%s' "$knobsline" | grep -o 'GGML_GAUDI_BATCH_CLOSER_SKIP_1Q=[^ ]*' | tail -1 || true)"
cache_knob="$(printf '%s' "$knobsline" | grep -o 'GGML_GAUDI_PASS_CACHE=[^ ]*' | tail -1 || true)"
fused_hits=$(grep -a -c 'closer uses the fused wait+publish kernel' "$LOG" 2>/dev/null || true); fused_hits=${fused_hits:-0}
skip_armed=$(grep -a -c 'closer single-queue wait skip armed' "$LOG" 2>/dev/null || true); skip_armed=${skip_armed:-0}
skip_ignored=$(grep -a -c 'CLOSER_SKIP_1Q ignored' "$LOG" 2>/dev/null || true); skip_ignored=${skip_ignored:-0}
l10="$(grep -a 'L10 pass cache FINAL:' "$LOG" | tail -1 | sed 's/^\[gaudi-timing\] --- //' || true)"
l10_hits=$(printf '%s' "$l10" | sed -n 's/.*FINAL: \([0-9][0-9]*\) hits.*/\1/p')
[ -n "${l10_hits:-}" ] || l10_hits=0
l10_census="$(grep -a 'L10 census:' "$LOG" | tail -1 | sed 's/^\[gaudi-timing\] --- //' || true)"
hostcpu="$(grep -a '^\[gaudi-host-cpu\]' "$LOG" | tail -1 || true)"
fold="$(grep -a '^\[gaudi-fold\]' "$LOG" | tail -1 || true)"
spt="$(grep -a '^\[scal-pass-timing\]' "$LOG" | tail -1 || true)"
mail="$(grep -a 'mailbox host:' "$LOG" | tail -1 | sed 's/^\[gaudi-timing\] --- //' || true)"
chunks="$(grep -a -e '--- chunks:' "$LOG" | tail -1 | sed 's/^\[gaudi-timing\] --- //' || true)"
npass=$(grep -a -c '^pass,' "$CSV" 2>/dev/null || true); npass=${npass:-0}
ngraph=$(grep -a -c '^graph,' "$CSV" 2>/dev/null || true); ngraph=${ngraph:-0}
probe_cfg="$(grep -ah '^\[H1370 CFG\]' "$LOG" "$OUTFILE" 2>/dev/null | tail -1 || true)"
probe_chk="$(grep -ah '^\[H1370 CHECK\]' "$LOG" "$OUTFILE" 2>/dev/null | tail -1 || true)"
probe_p21="$(grep -ah '^\[H1370 PASS21\]' "$LOG" "$OUTFILE" 2>/dev/null | tail -1 || true)"
bench_rows="$(sed -E 's/\x1b\[[0-9;]*m//g' "$OUTFILE" 2>/dev/null | grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' | tr '\n' ';' || true)"

bad=0
[ "${LAST_RC:-1}" -eq 0 ] || bad=1
[ -n "$attr" ] || bad=1
[ -z "$mock" ] || bad=1
grep -Eq "$FAULT_RE" "$LOG" && bad=1
[ -n "$knobsline" ] || bad=1
[ "$l10_hits" -gt 0 ] || bad=1
case "$ARM" in
    p3_ops1|p3_ops8)
        printf '%s\n' "$probe_chk" | grep -q 'ok=1$' || bad=1
        printf '%s\n' "$probe_p21" | grep -q 'ok=1$' || bad=1
        ;;
    p2_record|p3_ops1|p3_ops8|p5_nkvo1)
        if [ "$OUTCOME" = "perf_record" ]; then
            [ -s "$BASE.perf.data" ] || bad=1
            [ -s "$BASE.perf.report_self.txt" ] || bad=1
            [ -s "$BASE.perf.script.txt" ] || bad=1
        fi ;;
esac
hostmap=$(grep -a -c 'host map failed' "$LOG" 2>/dev/null || true); hostmap=${hostmap:-0}

say "ARM $ARM/$RUN rev=$REV rc=${LAST_RC:-?} outcome=$OUTCOME tool=$TOOL result=$([ "$bad" -eq 0 ] && echo ok || echo fault)"
say "  STATE $STATE_NOTE"
say "  ATTR  ${attr:-none}"
say "  KNOBS $fused_knob $skip_knob $cache_knob (fused_engaged_lines=$fused_hits skip1q_armed_lines=$skip_armed skip1q_ignored_lines=$skip_ignored)"
say "  L10   ${l10:-none} (hits=$l10_hits)"
say "  CEN   ${l10_census:-none}"
say "  HOSTCPU ${hostcpu:-none}"
say "  FOLD  ${fold:-none}"
say "  SPT   ${spt:-none}"
say "  MAIL  ${mail:-none}"
say "  CHUNKS ${chunks:-none}"
say "  CSV   pass_rows=$npass graph_rows=$ngraph"
say "  CFG   ${probe_cfg:-none}"
say "  CHECK ${probe_chk:-none}"
say "  PASS21 ${probe_p21:-none}"
say "  BENCH ${bench_rows:-none}"
if [ -s "${BASE}.perf_stat.txt" ]; then
    say "  PERFSTAT $(tr '\n' ' ' < "${BASE}.perf_stat.txt" | sed 's/  */ /g')"
fi
if [ "$OUTCOME" = "perf_record" ]; then
    say "  PERF  data=$(stat -c %s "$BASE.perf.data" 2>/dev/null || echo 0)B script=$(stat -c %s "$BASE.perf.script.txt" 2>/dev/null || echo 0)B self=$(stat -c %s "$BASE.perf.report_self.txt" 2>/dev/null || echo 0)B children=$(stat -c %s "$BASE.perf.report_children.txt" 2>/dev/null || echo 0)B dso=$(stat -c %s "$BASE.perf.report_dso.txt" 2>/dev/null || echo 0)B callgraph=$(stat -c %s "$BASE.perf.report_callgraph.txt" 2>/dev/null || echo 0)B"
fi
if [ -s "$BASE.strace_c.txt" ]; then
    say "  STRACE $(tr '\n' ' ' < "$BASE.strace_c.txt" | sed 's/  */ /g' | cut -c1-400)"
fi
if [ -s "$REFUSAL" ]; then
    say "  REFUSALS file=$REFUSAL lines=$(wc -l < "$REFUSAL") tools=$(grep -o 'REFUSAL [^ ]*' "$REFUSAL" | awk '{print $2}' | tr '\n' ',' | sed 's/,$//')"
fi
[ "$hostmap" -eq 0 ] || say "  NOTE  transient 'host map failed' lines=$hostmap (record, do not treat as reset; check host journal)"
if grep -aq 'host map failed' "$LOG"; then
    say "  !! host map failure present"
fi

echo "arm=$ARM run=$RUN end=$(date -u +%FT%TZ) rc=${LAST_RC:-?} outcome=$OUTCOME tool=$TOOL result=$([ "$bad" -eq 0 ] && echo ok || echo fault) l10_hits=$l10_hits fused_engaged=$fused_hits perf_data=$( [ -s "$BASE.perf.data" ] && echo yes || echo no ) refusals=$( [ -s "$REFUSAL" ] && grep -c '^=== REFUSAL' "$REFUSAL" || echo 0 )" >> "$ATT_PLACEHOLDER"
exit "$bad"
