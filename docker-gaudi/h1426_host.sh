#!/bin/bash
# h1426 host-budget card driver -- end-to-end HOST time of one Qwen4-35B-A3B
# "full-F8" decode token on the shipped carrier, in the shape of the phase-4
# 27B host profile (gaudi-host-profile-h1375.md: section P2 + function table).
#
# Runs INSIDE the device container, from a PROFILING tree
# (-DGGML_GAUDI_PROFILING=on, synced as /mnt/build_gaudi; copy this driver into
# that tree first -- run_device.sh ships the build tree, not docker-gaudi/):
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 \
#       --build-dir ../build_gaudi_h1426_prof -- bash ./h1426_host.sh <arm>
# The perf arms (r_*, s_*) additionally need the profiling compose override:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 --profiling \
#       --build-dir ../build_gaudi_h1426_prof -- bash ./h1426_host.sh <arm>
#
# ARMS: toolcheck, b_f8, b_q4, r_f8, r_q4, s_f8, s_q4
#   ONE arm per invocation; ONE model load (fresh process) per arm:
#   toolcheck   container tool/permission check: CAP_PERFMON bit, host perf kit
#               presence/version/ldd, perf stat + perf record preflight. No model.
#   b_f8 b_q4   in-tree-timer host budget: llama-bench -p 0 -n 64 -r 1 ...
#               -v with GGML_GAUDI_PROFILE / LAUNCH_TIMING / LPRE_SPLIT plus
#               SCAL_PASS_TIMING / HOST_CPU_TIMER / FOLD_TIME (the §P2 table
#               rows). No external profiler.
#   r_f8 r_q4   same bench command under the host perf kit's `perf record
#               -F 999 -g`, REGIME env + GGML_GAUDI_PROFILE only (the CSV
#               supplies the token rows for the steady-decode window; no
#               in-tree timers, so the function table is of the shipped
#               carrier); whole-run + steady-decode window perf reports.
#   s_f8 s_q4   same bench command under `perf stat -e cycles,instructions,
#               task-clock,context-switches,page-faults`, same REGIME +
#               GGML_GAUDI_PROFILE env as r_*.
#   A perf refusal on r_*/s_* is RECORDED; the arm then runs the command with
#   the full b_ in-tree budget env so it still returns the in-tree budget.
#
# Regime (matches docker-gaudi/h1426_probe.sh arms p_f8 / p_q4): inherited
# GGML_GAUDI_* / GAUDI_* unset first; LAUNCH=hlthunk, KERNEL_PATH=<tree>/kernels,
# REQUIRE_DEVICE=1, REQUIRE_LUTS=1, PASS_CACHE=1, SET_ROWS_STRIDED=1, -nkvo 0,
# CLAIM_TRACE unset, never GGML_GAUDI_BATCH=0. Full-F8: -lm mmap +
# GGML_GAUDI_WEIGHT_ON_DEVICE=1. Q4: -lm dio. Profiled wall is diagnostic,
# NEVER a timing gate. Tree rev/md5s are read and printed, not gated.
#
# Outputs under ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1426/host/, every file
# carrying the arm and the tree's build_rev.txt rev:
#   h1426_host_<arm>.<rev>.log / .out (stdout bench table) / .refusal.txt
#   h1426_host_prof_<arm>.<rev>.csv  (GGML_GAUDI_PROFILE, every model arm)
#   h1426_host_lpre_<arm>.<rev>.csv  (GGML_GAUDI_LPRE_SPLIT, b_* and fallbacks)
#   r_*: .perf.data, .perf.script.txt, .perf.report_{self,children,dso,callgraph,self_extra}.txt,
#        .perf.header.txt, .perf.report.err, .perf.window.txt,
#        .perf.window.{script,report_self,report_children,report_dso,report_callgraph}.txt
#   s_*: .perf_stat.txt
#   toolcheck: h1426_host_toolcheck.<rev>.log
set -u

ARM="${1:-}"
case "$ARM" in
    toolcheck|b_f8|b_q4|r_f8|r_q4|s_f8|s_q4) ;;
    *) echo "usage: $0 <toolcheck|b_f8|b_q4|r_f8|r_q4|s_f8|s_q4>" >&2; exit 2 ;;
esac

TREE="${H1426_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1426_host: tree missing: $TREE (not in the device container?)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1426/host"
mkdir -p "$OUT" || exit 1

HOSTPERF="${H1426_HOSTPERF:-/mnt/run_logs/hostperf}"
PERF="$HOSTPERF/perf"
MODEL_F8=/mnt/models/h1409_qwen4_lossless_l0_39_f8.gguf
MODEL_Q4=models/Qwen4-35B-A3B-q4.gguf
ATTR_RE='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort'
STOP_RE='MOCK launcher|no usable device|ctx_init failed|REQUIRE_DEVICE: .*refus|error loading model|failed to load model'
ERR_RE='Compute error|op not supported|host map failed|error loading model|failed to load model|failed to run|GGML_ASSERT|llama-bench: error|prepared pass submission failed'
TMO="${H1426_HOST_TIMEOUT:-5400}"
INHERIT_LDLP="${LD_LIBRARY_PATH:-}"
PERF_LDLP="${TREE}:/usr/local/lib:${HOSTPERF}/lib${INHERIT_LDLP:+:$INHERIT_LDLP}"
BASE_LDLP="${TREE}${INHERIT_LDLP:+:$INHERIT_LDLP}"

BASE="$OUT/h1426_host_${ARM}.${REV}"

# Unset every inherited GGML_GAUDI_* / GAUDI_* first; each arm sets its own.
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
    unset "$_k"
done

pref_ok() { # -> 1 if CAP_PERFMON bit 38 (0x4000000000) is set in CapEff
    local cap eff
    cap="$(awk '/^CapEff:/{print $2}' /proc/self/status)"
    [ -n "$cap" ] || { echo 0; return; }
    eff=$((0x$cap))
    [ $(( eff & 0x4000000000 )) -ne 0 ] && echo 1 || echo 0
}

# ---------------------------------------------------------------------------
# toolcheck arm: read-only container tool/permission check (no model load)
# ---------------------------------------------------------------------------
if [ "$ARM" = "toolcheck" ]; then
    TCLOG="$BASE.log"
    PRE="$OUT/.h1426_host_${ARM}.${REV}.pre"
    rm -f "$PRE".*
    : > "$TCLOG"
    {
        echo "== h1426_host toolcheck @ rev=$REV $(date -u +%FT%TZ) =="
        echo "host=$(hostname 2>/dev/null) uid=$(id -u 2>/dev/null) user=$(id -un 2>/dev/null) kernel=$(uname -a 2>&1)"
        echo "tree=$TREE build_rev.txt=$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
        echo "tree_binaries: $(md5sum ./libggml-gaudi.so ./llama-bench 2>/dev/null | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')"
        echo "--- /proc/self/status caps ---"
        grep -E '^(Uid|Gid|Cap(Inh|Prm|Eff|Bnd|Amb)|NoNewPrivs|Seccomp)' /proc/self/status 2>&1
        cap="$(awk '/^CapEff:/{print $2}' /proc/self/status)"
        echo "CapEff_hex=${cap:-?}"
        if [ -n "$cap" ]; then
            eff=$((0x$cap))
            echo "CAP_PERFMON_bit38=$([ $(( eff & 0x4000000000 )) -ne 0 ] && echo 1 || echo 0) (0x4000000000)"
            echo "CAP_SYS_PTRACE_bit19=$([ $(( eff & 0x80000 )) -ne 0 ] && echo 1 || echo 0) (0x80000)"
        fi
        echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>&1) kptr_restrict=$(cat /proc/sys/kernel/kptr_restrict 2>&1)"
        echo "--- host perf kit ($HOSTPERF) ---"
        ls -la "$HOSTPERF" "$HOSTPERF/lib" 2>&1
        if [ -x "$PERF" ]; then
            echo "perf_md5: $(md5sum "$PERF" 2>&1)"
            echo "perf_version: $(timeout 10 env "LD_LIBRARY_PATH=$PERF_LDLP" "$PERF" --version 2>&1 | tr '\n' ' ')"
            echo "--- ldd perf ---"
            timeout 10 env "LD_LIBRARY_PATH=$PERF_LDLP" ldd "$PERF" 2>&1
            echo "--- perf stat preflight ---"
            timeout 20 env "LD_LIBRARY_PATH=$PERF_LDLP" "$PERF" stat -e cycles,instructions,task-clock,context-switches,page-faults true >"$PRE.stat" 2>&1
            echo "perf_stat_preflight_rc=$?"
            cat "$PRE.stat"
            for cg in fp dwarf; do
                rm -f "$PRE.data"
                timeout 20 env "LD_LIBRARY_PATH=$PERF_LDLP" "$PERF" record -F 999 -g --call-graph "$cg" -o "$PRE.data" true >"$PRE.rec" 2>&1
                echo "perf_record_${cg}_preflight_rc=$? data_bytes=$(stat -c %s "$PRE.data" 2>/dev/null || echo 0)"
                cat "$PRE.rec"
            done
        else
            echo "perf: NOT FOUND at $PERF"
            echo "perf_stat_preflight_rc=127 (perf absent)"
            echo "perf_record_fp_preflight_rc=127 (perf absent)"
            echo "perf_record_dwarf_preflight_rc=127 (perf absent)"
        fi
        echo "--- container tools ---"
        for t in perf gdb valgrind strace file readelf nm objdump addr2line python3; do
            printf '%-12s ' "$t"; command -v "$t" || echo "NOT FOUND"
        done
        echo "nproc=$(nproc 2>/dev/null) memlock=$(ulimit -l 2>/dev/null)"
        free -h 2>/dev/null | head -3
        echo "== end toolcheck =="
    } > "$TCLOG" 2>&1
    rm -f "$PRE".*
    cat "$TCLOG"
    exit 0
fi

# ---------------------------------------------------------------------------
# model arms: common state
# ---------------------------------------------------------------------------
LOG="$BASE.log"
OUTFILE="$BASE.out"
REFUSAL="$BASE.refusal.txt"
PROF_CSV="$OUT/h1426_host_prof_${ARM}.${REV}.csv"
LPRE_CSV="$OUT/h1426_host_lpre_${ARM}.${REV}.csv"
PERF_ERR="$BASE.perf.report.err"
PRE="$OUT/.h1426_host_${ARM}.${REV}.pre"
: > "$LOG"; : > "$OUTFILE"
rm -f "$REFUSAL" "$PROF_CSV" "$LPRE_CSV" "$PRE".*

run_cmd() { # <stdout-file> <timeout> <cmd...>; stderr appended to $LOG; sets RUN_RC
    local of=$1 tmo=$2; shift 2
    timeout "$tmo" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${GENV[@]}" "$@" >"$of" 2>>"$LOG"
    RUN_RC=$?
}

perf_run() { # <timeout> <perf args...>; stderr to $PERF_ERR
    local tmo=$1; shift
    timeout "$tmo" env "LD_LIBRARY_PATH=$PERF_LDLP" "$PERF" "$@" 2>>"$PERF_ERR"
}

record_refusal() { # <tool> <rc> <description> [raw-output-file]
    local tool=$1 rc=$2 desc=$3 src="${4:-}"
    {
        echo "=== REFUSAL $tool rc=$rc @ $(date -u +%FT%TZ) arm=$ARM ==="
        echo "what: $desc"
        if [ -n "$src" ] && [ -f "$src" ]; then
            echo "--- raw output (tail) ---"
            tail -n 40 "$src"
        fi
        echo "=== END REFUSAL $tool ==="
    } >> "$REFUSAL"
    echo "REFUSAL tool=$tool rc=$rc desc=$desc" >> "$LOG"
}

collect_counts() { # <log(stderr)> <out(stdout)>; sets ATT MOCK FAULT STOP ERRH HITS ... BENCH_ROW
    local log=$1 out=$2
    ATT=$(grep -ac "$ATTR_RE" "$log" 2>/dev/null || true); ATT=${ATT:-0}
    MOCK=$(grep -ac 'MOCK launcher' "$log" 2>/dev/null || true); MOCK=${MOCK:-0}
    FAULT=$(grep -acE "$FAULT_RE" "$log" 2>/dev/null || true); FAULT=${FAULT:-0}
    STOP=$(grep -acE "$STOP_RE" "$log" 2>/dev/null || true); STOP=${STOP:-0}
    ERRH=$(grep -acE "$ERR_RE" "$log" 2>/dev/null || true); ERRH=${ERRH:-0}
    ATTR_LINE=$(grep -am1 "$ATTR_RE" "$log" 2>/dev/null | cut -c1-200)
    FAULT_LINE=$(grep -am1E "$FAULT_RE" "$log" 2>/dev/null | cut -c1-200)
    STOP_LINE=$(grep -am1E "$STOP_RE" "$log" 2>/dev/null | cut -c1-200)
    L10_LINE=$(grep -a 'L10 pass cache FINAL' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    HITS=$(printf '%s\n' "$L10_LINE" | sed -nE 's/.*FINAL: ([0-9]+) hits.*/\1/p'); [ -n "$HITS" ] || HITS=0
    L10_CEN=$(grep -a 'L10 census:' "$log" 2>/dev/null | tail -1 | cut -c1-220)
    HOSTCPU=$(grep -a '^\[gaudi-host-cpu\]' "$log" 2>/dev/null | tail -1 | cut -c1-400)
    FOLD=$(grep -a '^\[gaudi-fold\]' "$log" 2>/dev/null | tail -1 | cut -c1-200)
    SPT=$(grep -a '^\[scal-pass-timing\]' "$log" 2>/dev/null | tail -1 | cut -c1-300)
    MAIL=$(grep -a 'mailbox host:' "$log" 2>/dev/null | tail -1 | cut -c1-220)
    CHUNKS=$(grep -a -e '--- chunks:' "$log" 2>/dev/null | tail -1 | cut -c1-220)
    KNOBS=$(grep -a '^\[gaudi-knobs\]' "$log" 2>/dev/null | tail -1 | cut -c1-260)
    BENCH_ROW=$(sed -E 's/\x1b\[[0-9;]*m//g' "$out" 2>/dev/null | grep -E '^\|.*(pp[0-9]+|tg[0-9]+)' | tail -1 | tr -d '\r')
}

csv_rows() { # row counts of the in-tree budget CSVs
    P_ROWS=0; G_ROWS=0; O_ROWS=0; T_ROWS=0; GP_ROWS=0; CP_ROWS=0; S_ROWS=0; LPRE_OK=0
    if [ -f "$PROF_CSV" ]; then
        P_ROWS=$(grep -ac '^pass,' "$PROF_CSV" || true)
        G_ROWS=$(grep -ac '^graph,' "$PROF_CSV" || true)
        O_ROWS=$(grep -ac '^op,' "$PROF_CSV" || true)
        T_ROWS=$(grep -ac '^token,' "$PROF_CSV" || true)
        GP_ROWS=$(grep -ac '^gap,' "$PROF_CSV" || true)
        CP_ROWS=$(grep -ac '^copy,' "$PROF_CSV" || true)
        S_ROWS=$(grep -ac '^sync,' "$PROF_CSV" || true)
    fi
    [ -s "$LPRE_CSV" ] && grep -aq '^seg,ALL' "$LPRE_CSV" && LPRE_OK=1
    return 0
}

preflight_perf() { # sets PERF_STAT_OK / PERF_REC_OK / PERF_REC_CG; records every refusal
    PERF_STAT_OK=0; PERF_REC_OK=0; PERF_REC_CG=""
    local cap rc cg
    cap="$(awk '/^CapEff:/{print $2}' /proc/self/status)"
    if [ ! -x "$PERF" ]; then
        record_refusal perf 127 "host perf kit binary missing: $PERF (expects the hostperf kit under /mnt/run_logs/hostperf)" ""
        return 0
    fi
    if [ "$(pref_ok)" != 1 ]; then
        record_refusal perf_cap 1 "CAP_PERFMON bit 38 not set in container (CapEff=${cap:-?}); run under run_device.sh --profiling" ""
    fi
    timeout 20 env "LD_LIBRARY_PATH=$PERF_LDLP" "$PERF" stat -e cycles,instructions,task-clock,context-switches,page-faults true >"$PRE.stat" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && grep -q 'Performance counter stats' "$PRE.stat" 2>/dev/null; then
        PERF_STAT_OK=1
    else
        record_refusal perf_stat_preflight "$rc" "perf stat -e cycles,... true failed (CapEff=${cap:-?})" "$PRE.stat"
    fi
    for cg in fp dwarf; do
        rm -f "$PRE.data"
        timeout 20 env "LD_LIBRARY_PATH=$PERF_LDLP" "$PERF" record -F 999 -g --call-graph "$cg" -o "$PRE.data" true >"$PRE.rec.$cg" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ] && [ -s "$PRE.data" ]; then
            PERF_REC_OK=1; PERF_REC_CG="$cg"
            break
        fi
        record_refusal "perf_record_preflight_${cg}" "$rc" "perf record -F 999 -g --call-graph $cg preflight failed (CapEff=${cap:-?})" "$PRE.rec.$cg"
    done
    rm -f "$PRE".*
    return 0
}

gen_perf_reports() { # <perf.data> <base>  (whole run; mirrors prof_arm.sh gen_reports)
    local data=$1 base=$2
    : > "$PERF_ERR"
    perf_run 600 script -i "$data" --max-stack 127 > "$base.perf.script.txt"
    perf_run 600 report --stdio --no-children --call-graph none --sort symbol,dso --percent-limit 0 --show-nr-samples -i "$data" > "$base.perf.report_self.txt"
    perf_run 600 report --stdio --children --call-graph none --sort symbol,dso --percent-limit 0 --show-nr-samples -i "$data" > "$base.perf.report_children.txt"
    perf_run 600 report --stdio --no-children --call-graph none --sort dso --percent-limit 0 --show-nr-samples -i "$data" > "$base.perf.report_dso.txt"
    perf_run 600 report --stdio --no-children --sort symbol,dso --call-graph graph,0.5,caller --percent-limit 0 -i "$data" > "$base.perf.report_callgraph.txt"
    perf_run 600 report --stdio --no-children --call-graph none --sort symbol,dso --percent-limit 0 --show-nr-samples --fields overhead,sample,overhead_children,symbol,dso -i "$data" > "$base.perf.report_self_extra.txt" || true
    perf_run 60 report --header-only -i "$data" > "$base.perf.header.txt" || true
    chmod a+r "$data" "$base".perf.* "$PERF_ERR" 2>/dev/null || true
}

derive_window() { # <csv> <perf-header.txt> <window-info.txt>; sets WIN ("" if none)
    # Steady trailing run of CSV `token` rows (the P2 rule: drop the warm-up /
    # setup gap by walking back from the stride-regular tail). The CSV clock is
    # relative to the profiler start; map it to the perf monotonic clock by
    # t_first + linear scale over [csv_min,csv_max] -> [t_first,t_last].
    # The 27B follow-up chose its slice by hand (window_reports.sh H_WIN =
    # t_first+96.0 .. t_first+107.6); override exactly with H1426_WIN=lo,hi.
    local csv=$1 hdr=$2 wf=$3 margin="${H1426_WIN_MARGIN:-1.0}"
    WIN=""
    if [ -n "${H1426_WIN:-}" ]; then
        WIN="$H1426_WIN"
        { echo "source=H1426_WIN override"; echo "WIN=$WIN"; } > "$wf" 2>/dev/null
        return 0
    fi
    local tfirst tlast vals cmin cmax clo cend stride nsteady ntok win
    tfirst=$(awk -F: '/^# time of first sample/{gsub(/ /,"",$2); print $2; exit}' "$hdr" 2>/dev/null)
    tlast=$(awk -F: '/^# time of last sample/{gsub(/ /,"",$2); print $2; exit}' "$hdr" 2>/dev/null)
    vals=$(awk -F, -v margin="$margin" '
        NR == 1 { next }
        {
            t0 = $3 + 0; dur = $4 + 0
            if (n == 0 || t0 < cmin) cmin = t0
            if (n == 0 || t0 + dur > cmax) cmax = t0 + dur
            n++
            if ($1 == "token") { nt++; tok[nt] = t0 }
        }
        END {
            if (nt < 4 || n == 0) { print "0 0 0 0 0 0 " nt; exit }
            k = (nt - 1 < 8) ? nt - 1 : 8
            for (i = 1; i <= k; i++) d[i] = tok[nt - k + i] - tok[nt - k + i - 1]
            for (i = 1; i <= k; i++) for (j = i + 1; j <= k; j++) if (d[j] < d[i]) { tmp = d[i]; d[i] = d[j]; d[j] = tmp }
            stride = (k % 2 == 1) ? d[(k + 1) / 2] : (d[k / 2] + d[k / 2 + 1]) / 2
            if (stride <= 0) stride = 1
            s = nt
            while (s - 1 >= 1 && (tok[s] - tok[s - 1]) <= 4 * stride) s--
            lo = tok[s] + margin * 1e6
            se = tok[nt] + stride
            if (lo >= se) lo = tok[s]
            printf "%.1f %.1f %.1f %.1f %.1f %d %d\n", cmin, cmax, lo, se, stride, nt - s + 1, nt
        }' "$csv" 2>/dev/null)
    read -r cmin cmax clo cend stride nsteady ntok <<< "$vals"
    win=""
    if [ -n "$tfirst" ] && [ -n "$tlast" ] && [ "${ntok:-0}" -ge 4 ] 2>/dev/null; then
        win=$(awk -v f="$tfirst" -v l="$tlast" -v cmin="$cmin" -v cmax="$cmax" -v lo="$clo" -v hi="$cend" 'BEGIN {
            span = (cmax - cmin) / 1e6
            if (span <= 0 || l <= f) exit 1
            scale = (l - f) / span
            wlo = f + (lo - cmin) / 1e6 * scale
            whi = f + (hi - cmin) / 1e6 * scale
            if (wlo < f) wlo = f
            if (whi > l) whi = l
            if (whi <= wlo) exit 1
            printf "%.6f,%.6f", wlo, whi
        }' 2>/dev/null) || win=""
    fi
    {
        echo "=== h1426_host steady decode window arm=$ARM rev=$REV ==="
        echo "method: perf.data --time slice; bounds mapped from the same run's CSV token rows (trailing steady run, margin=${margin} s) onto the perf clock by t_first + linear scale over [csv_min,csv_max] -> [t_first,t_last]; the 27B follow-up chose its slice by hand (window_reports.sh H_WIN); override H1426_WIN=lo,hi"
        echo "perf_t_first=${tfirst:-?} perf_t_last=${tlast:-?}"
        echo "csv_min=${cmin:-?} csv_max=${cmax:-?} stride_us=${stride:-?} csv_lo=${clo:-?} csv_end=${cend:-?} steady_tokens=${nsteady:-?} token_rows=${ntok:-?}"
        echo "WIN=${win:-NONE}"
    } > "$wf" 2>/dev/null
    WIN="$win"
}

gen_window_reports() { # <perf.data> <base> <win>  (mirrors window_reports.sh)
    local data=$1 base=$2 win=$3
    perf_run 600 script --time "$win" -i "$data" --max-stack 127 > "$base.perf.window.script.txt"
    perf_run 600 report --stdio --no-children --call-graph none --sort symbol,dso --percent-limit 0 --show-nr-samples --time "$win" -i "$data" > "$base.perf.window.report_self.txt"
    perf_run 600 report --stdio --children --call-graph none --sort symbol,dso --percent-limit 0 --show-nr-samples --time "$win" -i "$data" > "$base.perf.window.report_children.txt"
    perf_run 600 report --stdio --no-children --call-graph none --sort dso --percent-limit 0 --show-nr-samples --time "$win" -i "$data" > "$base.perf.window.report_dso.txt"
    perf_run 600 report --stdio --no-children --sort symbol,dso --call-graph graph,0.5,caller --percent-limit 0 --time "$win" -i "$data" > "$base.perf.window.report_callgraph.txt"
}

run_model_arm() { # <f8|q4> <b|r|s>
    local kind=$1 mode=$2 model lm perf_n f ldlp
    local -a aenv=()
    case "$kind" in
        f8) model="$MODEL_F8"; lm=mmap; aenv+=("GGML_GAUDI_WEIGHT_ON_DEVICE=1") ;;
        q4) model="$MODEL_Q4"; lm=dio ;;
        *) echo "h1426_host: bad model kind '$kind'" >&2; exit 2 ;;
    esac
    [ -f "$model" ] || { echo "h1426_host: model missing: $model" >&2; exit 1; }
    for f in kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin libscal.so libhl_logger.so build_rev.txt; do
        [ -f "$f" ] || { echo "h1426_host: missing $f in $TREE -- refusing to run" >&2; exit 1; }
    done
    [ -x ./llama-bench ] || { echo "h1426_host: missing ./llama-bench in $TREE" >&2; exit 1; }
    perf_n=$(grep -ao 'PERF_LOGGER' ./libggml-gaudi.so 2>/dev/null | wc -l | tr -d ' \r\n')
    if [ "$perf_n" -le 0 ]; then
        echo "h1426_host: $ARM needs the profiling tree (libggml-gaudi.so lacks PERF_LOGGER)" >&2
        exit 1
    fi
    if [ "$mode" = b ]; then ldlp="$BASE_LDLP"; else ldlp="$PERF_LDLP"; fi
    BENCH=(./llama-bench -m "$model" -p 0 -n 64 -r 1 -ngl 99 -nkvo 0 -lm "$lm" -v)
    # Regime env + GGML_GAUDI_PROFILE (every model arm; the CSV carries the
    # token/gap/graph/pass/copy rows the §P2 budget and the window need).
    local -a base_env=(
        "LD_LIBRARY_PATH=$ldlp"
        "GGML_GAUDI_LAUNCH=hlthunk"
        "GGML_GAUDI_KERNEL_PATH=${TREE}/kernels"
        "GGML_GAUDI_REQUIRE_DEVICE=1"
        "GGML_GAUDI_REQUIRE_LUTS=1"
        "GGML_GAUDI_PASS_CACHE=1"
        "GGML_GAUDI_SET_ROWS_STRIDED=1"
        ${aenv[@]+"${aenv[@]}"}
        "GGML_GAUDI_PROFILE=$PROF_CSV"
    )
    # The remaining in-tree instruments are b_ only; r_/s_ add them solely on
    # a perf refusal/failure fallback so the arm still returns the budget.
    local -a full_instr=(
        "GGML_GAUDI_LAUNCH_TIMING=1"
        "GGML_GAUDI_LPRE_SPLIT=$LPRE_CSV"
        "GGML_GAUDI_SCAL_PASS_TIMING=1"
        "GGML_GAUDI_HOST_CPU_TIMER=1"
        "GGML_GAUDI_FOLD_TIME=1"
    )
    if [ "$mode" = b ]; then GENV=("${base_env[@]}" "${full_instr[@]}"); else GENV=("${base_env[@]}"); fi

    {
        echo "=== h1426_host $ARM @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "build_rev.txt: $REV (read from tree; not gated)"
        echo "binary_md5: $(md5sum ./llama-bench ./libggml-gaudi.so ./libscal.so ./libhl_logger.so kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr '\n' ' ')"
        echo "lib_perf_logger_strings: $perf_n"
        echo "model: $model ($(stat -c %s "$model" 2>/dev/null || echo '?') B)"
        echo "cmd: ${BENCH[*]}"
        if [ "$mode" = b ]; then
            echo "instrumentation: full in-tree (PROFILE, LAUNCH_TIMING, LPRE_SPLIT, SCAL_PASS_TIMING, HOST_CPU_TIMER, FOLD_TIME)"
        else
            echo "instrumentation: REGIME + GGML_GAUDI_PROFILE only (steady-window CSV; no in-tree timers; fallback switches to the full in-tree env)"
        fi
        local e
        for e in "${GENV[@]}"; do echo "  env $e"; done
        if [ "$mode" != b ]; then
            local cap eff pver
            cap="$(awk '/^CapEff:/{print $2}' /proc/self/status)"
            eff=$((0x${cap:-0}))
            pver=$(timeout 10 env "LD_LIBRARY_PATH=$PERF_LDLP" "$PERF" --version 2>&1 | tr '\n' ' ')
            echo "perf_kit: $PERF md5=$(md5sum "$PERF" 2>/dev/null | awk '{print $1}') version=${pver:-unavailable}"
            echo "perf_libs: $(md5sum "$HOSTPERF/lib"/* 2>/dev/null | tr '\n' ' ')"
            echo "caps: CapEff=${cap:-?} CAP_PERFMON_bit38=$([ $(( eff & 0x4000000000 )) -ne 0 ] && echo 1 || echo 0) Seccomp=$(awk '/^Seccomp:/{print $2}' /proc/self/status) perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>&1) kptr_restrict=$(cat /proc/sys/kernel/kptr_restrict 2>&1)"
        fi
        echo "policy: ONE arm per invocation; ONE fresh model process per arm; inherited GGML_GAUDI_*/GAUDI_* unset; cache ON; L10 hits>0 gate; profiled wall is diagnostic, never a timing gate"
        echo "--- BEGIN $ARM ---"
    } >> "$LOG" 2>&1

    local rc=0 MODE="" LPRE_REQ=0 STAT_RC="n/a"
    if [ "$mode" = b ]; then
        MODE="in_tree_budget"; LPRE_REQ=1
        run_cmd "$OUTFILE" "$TMO" "${BENCH[@]}"
        rc=$RUN_RC
    else
        preflight_perf
        if [ "$mode" = r ]; then
            if [ "$PERF_REC_OK" != 1 ]; then
                MODE="perf_refused_intree_budget"; LPRE_REQ=1
                GENV=("LD_LIBRARY_PATH=$BASE_LDLP" "${base_env[@]:1}" "${full_instr[@]}")
                echo "fallback: perf record refused; env switched to the full in-tree budget env" >> "$LOG"
                run_cmd "$OUTFILE" "$TMO" "${BENCH[@]}"
                rc=$RUN_RC
            else
                MODE="perf_record($PERF_REC_CG)"
                local pdata="$BASE.perf.data"
                rm -f "$pdata"
                run_cmd "$OUTFILE" "$TMO" "$PERF" record -F 999 -g --call-graph "$PERF_REC_CG" -o "$pdata" -- "${BENCH[@]}"
                rc=$RUN_RC
                if [ "$rc" -ne 0 ] || [ ! -s "$pdata" ]; then
                    record_refusal perf_record_run "$rc" "perf record run failed or produced no perf.data" "$LOG"
                    if ! grep -aqE "$FAULT_RE" "$LOG" 2>/dev/null && ! grep -aqE "$STOP_RE" "$LOG" 2>/dev/null && ! grep -aqE "$ERR_RE" "$LOG" 2>/dev/null; then
                        MODE="perf_record_failed_intree_budget"; LPRE_REQ=1
                        GENV=("LD_LIBRARY_PATH=$BASE_LDLP" "${base_env[@]:1}" "${full_instr[@]}")
                        echo "fallback: perf record failed clean; env switched to the full in-tree budget env" >> "$LOG"
                        : > "$OUTFILE"
                        run_cmd "$OUTFILE" "$TMO" "${BENCH[@]}"
                        rc=$RUN_RC
                    fi
                else
                    gen_perf_reports "$pdata" "$BASE"
                    derive_window "$PROF_CSV" "$BASE.perf.header.txt" "$BASE.perf.window.txt"
                    if [ -n "${WIN:-}" ]; then
                        gen_window_reports "$pdata" "$BASE" "$WIN"
                    fi
                fi
            fi
        else
            if [ "$PERF_STAT_OK" != 1 ]; then
                MODE="perf_refused_intree_budget"; LPRE_REQ=1
                GENV=("LD_LIBRARY_PATH=$BASE_LDLP" "${base_env[@]:1}" "${full_instr[@]}")
                echo "fallback: perf stat refused; env switched to the full in-tree budget env" >> "$LOG"
                run_cmd "$OUTFILE" "$TMO" "${BENCH[@]}"
                rc=$RUN_RC
            else
                MODE="perf_stat"
                local pstat="$BASE.perf_stat.txt"
                rm -f "$pstat"
                run_cmd "$OUTFILE" "$TMO" "$PERF" stat -e cycles,instructions,task-clock,context-switches,page-faults -o "$pstat" -- "${BENCH[@]}"
                rc=$RUN_RC
                STAT_RC=$rc
                if [ "$rc" -ne 0 ] || [ ! -s "$pstat" ] || ! grep -q 'Performance counter stats' "$pstat" 2>/dev/null; then
                    record_refusal perf_stat_run "$rc" "perf stat run failed or produced no counters" "$LOG"
                    if ! grep -aqE "$FAULT_RE" "$LOG" 2>/dev/null && ! grep -aqE "$STOP_RE" "$LOG" 2>/dev/null && ! grep -aqE "$ERR_RE" "$LOG" 2>/dev/null && { [ ! -s "$PROF_CSV" ] || ! grep -aq "$ATTR_RE" "$LOG"; }; then
                        MODE="perf_stat_failed_intree_budget"; LPRE_REQ=1
                        GENV=("LD_LIBRARY_PATH=$BASE_LDLP" "${base_env[@]:1}" "${full_instr[@]}")
                        echo "fallback: perf stat ran no model; env switched to the full in-tree budget env" >> "$LOG"
                        : > "$OUTFILE"
                        run_cmd "$OUTFILE" "$TMO" "${BENCH[@]}"
                        rc=$RUN_RC
                    fi
                fi
            fi
        fi
    fi

    collect_counts "$LOG" "$OUTFILE"
    csv_rows
    local pass=1 nref=0
    if [ -s "$REFUSAL" ]; then nref=$(grep -ac '^=== REFUSAL' "$REFUSAL" || true); fi
    [ "$rc" -eq 0 ] || pass=0
    [ "$ATT" -gt 0 ] || pass=0
    [ "$MOCK" -eq 0 ] || pass=0
    [ "$FAULT" -eq 0 ] || pass=0
    [ "$STOP" -eq 0 ] || pass=0
    [ "$ERRH" -eq 0 ] || pass=0
    [ "$HITS" -gt 0 ] || pass=0
    [ -n "$BENCH_ROW" ] || pass=0
    [ "$P_ROWS" -gt 0 ] && [ "$G_ROWS" -gt 0 ] && [ "$O_ROWS" -gt 0 ] && [ "$T_ROWS" -gt 0 ] || pass=0
    if [ "$LPRE_REQ" = 1 ]; then [ "$LPRE_OK" -eq 1 ] || pass=0; fi

    {
        echo "--- END $ARM rc=$rc mode=$MODE ---"
        [ "$rc" = 124 ] && echo "  !! TIMED OUT"
        echo "  attest: count=$ATT first=${ATTR_LINE:-(none)}"
        echo "  mock: count=$MOCK"
        echo "  faults: count=$FAULT first=${FAULT_LINE:-(none)}"
        echo "  stop: count=$STOP first=${STOP_LINE:-(none)}"
        echo "  errors: count=$ERRH"
        echo "  knobs: ${KNOBS:-(missing)}"
        echo "  L10: ${L10_LINE:-(missing)} (hits=$HITS)"
        echo "  L10CEN: ${L10_CEN:-(none)}"
        echo "  HOSTCPU: ${HOSTCPU:-(none)}"
        echo "  FOLD: ${FOLD:-(none)}"
        echo "  SPT: ${SPT:-(none)}"
        echo "  MAIL: ${MAIL:-(none)}"
        echo "  CHUNKS: ${CHUNKS:-(none)}"
        echo "  bench: ${BENCH_ROW:-(none)}"
        echo "  csv: pass=$P_ROWS graph=$G_ROWS op=$O_ROWS token=$T_ROWS gap=$GP_ROWS copy=$CP_ROWS sync=$S_ROWS lpre_req=$LPRE_REQ lpre_all=$LPRE_OK"
        echo "  perf: kit=$PERF stat_rc=$STAT_RC data=$(stat -c %s "$BASE.perf.data" 2>/dev/null || echo 0)B stat=$(stat -c %s "$BASE.perf_stat.txt" 2>/dev/null || echo 0)B window=$(sed -n 's/^WIN=//p' "$BASE.perf.window.txt" 2>/dev/null | head -1)"
        echo "  refusals: $nref file=$REFUSAL"
        echo "  gate: $([ "$pass" = 1 ] && echo PASS || echo FAIL)"
        echo "  log: $LOG"
        echo "  prof_csv: $PROF_CSV"
        [ "$LPRE_REQ" = 1 ] && echo "  lpre_csv: $LPRE_CSV"
    } | tee -a "$LOG"
    rm -f "$PRE".* 2>/dev/null || true
    if [ "$pass" = 1 ]; then return 0; else return 1; fi
}

case "$ARM" in
    b_f8) run_model_arm f8 b; exit $? ;;
    b_q4) run_model_arm q4 b; exit $? ;;
    r_f8) run_model_arm f8 r; exit $? ;;
    r_q4) run_model_arm q4 r; exit $? ;;
    s_f8) run_model_arm f8 s; exit $? ;;
    s_q4) run_model_arm q4 s; exit $? ;;
esac
echo "[h1426_host $ARM done @ rev=$REV]"
exit 0
