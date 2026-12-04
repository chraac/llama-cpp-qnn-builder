#!/bin/bash
# h1241 -- the tip's 27B decode token attributed per family (plan h1241).
#
# SUPERSEDED by h1253 (2026-12-04): arms tx0 / c / d select the RETIRED plain
# body (GGML_GAUDI_Q4_XD_IN_PLANE=0) and the old fused-body knob
# (GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0). Both now REFUSE (D3: ERROR naming h1253,
# non-zero exit at the first decode dispatch). The remaining arms still run;
# run tx0/c/d only against a pre-h1253 build. The h1241 logs are the record.
#
# Runs INSIDE the device container (cwd /mnt/build_gaudi) from the PROFILING tree
# (build_gaudi_prof: -DGGML_GAUDI_PROFILING=on).  A release binary carries no
# profiler (0 GGML_GAUDI_PERF_LOGGER strings in libggml-gaudi.so) and this script
# REFUSES it before any model load.  Every number this script produces is "on the
# profiling artefact at <rev>" -- never compare it with a release build's token.
#
# Arms (one arm = ONE process = ONE 27B load; at most 2 arms per invocation: the
# card host has 14 GB RAM and the 27B is 14.63 GiB):
#   trace  item 0, the launch census.  llama-cli -v -n 8, flagless shipped
#          regime, GGML_GAUDI_PASS_CACHE=0 Q8_TRACE=1 OP_TRACE=1 -- every graph
#          BUILDS, so every dispatch prints (a cache-ON trace replays graphs and
#          prints nothing for them: the h1237 log the plan cites has 2 LM heads
#          and every class at 2x).  No CSV.      -> h1241_trace.<rev>.log
#   tx0    the same trace under GGML_GAUDI_Q4_XD_IN_PLANE=0 -- the only log-line
#          proof of arm c's regime (llama-bench drops every INFO line).
#                                                   -> h1241_trace_xd0.<rev>.log
#   a      llama-bench -p 512 -n 64 -r 3 -ngl 99 -lm dio under GGML_GAUDI_PROFILE,
#          PASS_CACHE=1 (the product token)      -> h1241_a_pc1.<rev>.{log,csv}
#   b      the same, PASS_CACHE=0 (attribution)  -> h1241_b_pc0.<rev>.{log,csv}
#   c      the same, PASS_CACHE=0 + GGML_GAUDI_Q4_XD_IN_PLANE=0 (the pre-h1234
#          body, same binary)                    -> h1241_c_pc0_xd0.<rev>.{log,csv}
#   d      the same, PASS_CACHE=0 + GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0 -- only if
#          h1239 shipped: the knob must exist in libggml-gaudi.so, else REFUSED
#          (never run as a silent duplicate of b).
#                                                   -> h1241_d_pc0_bias0.<rev>.{log,csv}
#
# Regime proof, per arm (what a log CAN show):
#   PASS_CACHE   `[gaudi-pass-cache]` lines + the `L10 pass cache FINAL` line
#                exist iff the cache is ON (fprintf, survives llama-bench).
#   XD_IN_PLANE  printed only as GGML_LOG_INFO -> absent from every llama-bench
#                log by construction.  Proof = the ENV line below (the driver
#                sets it itself) + the knob string in the binary (PRE) + arm tx0.
#   LUT arena    the two kernels/tpc_func_lut*.bin files (PRE, md5) +
#                GGML_GAUDI_REQUIRE_LUTS=1 on every arm: a missing arena then
#                REFUSES the first launch that needs it instead of faulting the
#                card (h59 tpc_hbw_rresp_err); the positive `TPC function LUT
#                arena` INFO line is in the trace logs.
#
# Transport (the h1229 form: the profiling tree is synced under the remote name
# build_gaudi/).  run_device.sh does not ship docker-gaudi/, so copy the script
# into the tree before EACH invocation (the sync replaces the remote tree):
#   cp docker-gaudi/h1241_probe.sh build_gaudi_prof/
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_prof -- ./h1241_probe.sh <rev> trace,a
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_prof -- ./h1241_probe.sh <rev> b,c
#   ./docker-gaudi/run_device.sh --host <h> --build-dir ../build_gaudi_prof -- ./h1241_probe.sh <rev> tx0
# (--build-dir is relative to docker-gaudi/.  The card's build_gaudi/ is swapped
# to this tree for the run; the next default-dir run re-syncs the card lane's.)
# Before the go: `hl-smi` numeric on the card host and no foreign container.
#
# Card-free (dev box): re-census a fetched artefact with the same awk the run used
#   bash docker-gaudi/h1241_probe.sh census trace run_logs/gaudi/device/h1241_trace.<rev>.log [tokens]
#   bash docker-gaudi/h1241_probe.sh census csv   run_logs/gaudi/device/h1241_b_pc0.<rev>.csv [tokens] [graphs]
#
# Outputs (/mnt/run_logs/gaudi = run_logs/gaudi/device/ after the fetch):
#   h1241_summary.<rev>.log            APPENDED, one block per invocation, never
#                                     truncated: three containers -> one file
#   h1241_<arm>.<rev>.log              the process's own stdout + stderr
#   h1241_<arm>.<rev>.csv              the GGML_GAUDI_PROFILE csv (bench arms)
#   h1241_smoke.<rev>.log              gaudi-bringup smoke (model-free card gate)
#
# Usage (in container):  ./h1241_probe.sh <rev> <arm>[,<arm>...]      arms: trace tx0 a b c d
#        (card-free):     ./h1241_probe.sh census trace <log> [tokens=3]
#                         ./h1241_probe.sh census csv <csv> [tokens=6] [graphs=353]
set -u

PFX=h1241
LM=248320                       # the 27B LM head's N: one GEMV dispatch per token
M27=models/Qwen3.8-27B-q4.gguf
BENCH_ARGS='-p 512 -n 64 -r 3 -ngl 99 -lm dio'
# knobs no arm inherits: each arm sets its own, everything else is unset so a
# stray --env (compose forwards it) cannot contaminate a regime.  Unset == the
# source default for every one of these (the readers treat "" and unset alike).
UNSET_KNOBS='GGML_GAUDI_PROFILE GGML_GAUDI_PERF_LOGGER GGML_GAUDI_PERF_LOGGER_FREQUENCY GGML_GAUDI_Q8_TRACE GGML_GAUDI_OP_TRACE GGML_GAUDI_BATCH_TRACE GGML_GAUDI_LAUNCH_TIMING GGML_GAUDI_FOLD_TIME GGML_GAUDI_PC_DIFF GGML_GAUDI_PASS_CACHE_MULTI GGML_GAUDI_PASS_CACHE_FILL GGML_GAUDI_Q4_DECODE_PARTS GGML_GAUDI_DECODE_PARTS GGML_GAUDI_TPC_PARTS GGML_GAUDI_MIN_ITEMS_PER_PART GGML_GAUDI_Q4_XD_IN_PLANE GGML_GAUDI_Q4_XD_IN_PLANE_BIAS GGML_GAUDI_GEMV_SP GGML_GAUDI_GEMV_BIAS GGML_GAUDI_GEMV_BIAS_BLK128 GGML_GAUDI_Q4_ROT GGML_GAUDI_D4 GGML_GAUDI_D4_Q4 GGML_GAUDI_D6 GGML_GAUDI_CLAIM_EXTRA GGML_GAUDI_CLAIM_SOFTPLUS GGML_GAUDI_CLAIM_OFF'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'

AWKD="$(mktemp -d /tmp/h1241.XXXXXX)" || exit 1
trap 'rm -rf "$AWKD"' EXIT

# ---------------------------------------------------------------------------
# awk programs (POSIX awk: no match(s,r,a), no gensub, no length(arr), no {n}).
# ---------------------------------------------------------------------------
cat > "$AWKD/csv.awk" <<'CSV_EOF'
# h1241 CSV census (second pass; lo/hi come from the shell's first pass).
# Window: rows with t0 in [lo, hi) = the last T `token` rows' span.  A `token`
# row (ggml-gaudi.cpp split_gap_state::on_token_boundary) is emitted at the
# logits read and its t0 is the exit of the token's FIRST graph, so the window
# is one graph late and holds T tokens' worth of graph/op/pass rows -- every
# per-token COUNT is exact, the per-token SUM is a steady-state average.
# Row columns: kind,name,t0_us,dur_us,a,b,c.  pass: a = ops, b = chunks.  The op
# name is the op TYPE only (ggml_op_name).  The fused residual family (the held
# GEMV launched inside the ADD's dispatch, gaudi-ops.cpp ADD case) is booked to
# op,ADD; its host span carries the GEMV launch, so dur >= 20 us separates it
# from a plain ADD (the plan's split).
BEGIN { FS = "," }
NR == 1 { next }
{
    kind[$1]++
    t0 = $3 + 0
    if (t0 < lo || t0 >= hi) next
    w[$1]++
    d = $4 + 0
    if ($1 == "graph") { g++; gd += d }
    else if ($1 == "pass") { p++; pd += d; if (($5 + 0) <= 1) p1++; else pm++ }
    else if ($1 == "op") {
        o++; od += d; opn[$2]++
        if ($2 == "ADD") { if (d >= 20) a20++; else alt++ }
    }
    else if ($1 == "copy") { c++; cd += d }
    else if ($1 == "sync") { s++; sd += d }
    else if ($1 == "gap") { gp++; gpd += d }
    else if ($1 == "stage") { st++; std += d }
}
END {
    printf "CSVWINDOW rows graph=%d op=%d pass=%d copy=%d sync=%d gap=%d stage=%d\n", g, o, p, c, s, gp, st
    printf "CSVTOKEN graphs_per_token=%.1f op_rows_per_token=%.0f op_host_ms_per_token=%.2f\n", g / T, o / T, od / T / 1e3
    printf "CSVTOKEN pass_rows_per_token=%.0f pass_ms_per_token=%.2f single_op_passes_per_token=%.1f multi_op_passes_per_token=%.1f\n", p / T, pd / T / 1e3, p1 / T, pm / T
    printf "CSVTOKEN graph_ms_per_token=%.2f copy_rows_per_token=%.0f copy_ms_per_token=%.2f sync_ms_per_token=%.2f gap_ms_per_token=%.2f stage_ms_per_token=%.2f\n", gd / T / 1e3, c / T, cd / T / 1e3, sd / T / 1e3, gpd / T / 1e3, std / T / 1e3
    printf "CSVADD add_ge20us_per_token=%.1f add_lt20us_per_token=%.1f\n", a20 / T, alt / T
    for (k in kind) printf "CSVKIND %s %d\n", k, kind[k]
    for (k in opn) printf "CSVOP %.1f %s\n", opn[k] / T, k
}
CSV_EOF

cat > "$AWKD/trace.awk" <<'TRACE_EOF'
# h1241 trace census.  Input: a llama-cli -v log under GGML_GAUDI_Q8_TRACE=1 +
# GGML_GAUDI_OP_TRACE=1 with GGML_GAUDI_PASS_CACHE=0 (every graph builds).
# Window: the last T decode tokens, a token ending at its LM-head GEMV dispatch
# (`launching gemv` whose N == LM) -- tools/decode_gemv_census.py's rule.
# Held -> fused mapping: for every `launching gemv (items I, kernel X)` dispatch
# line the NEXT `launch trace: <Y> entry` line names the kernel that ran:
#   Y == X                     plain: launched as itself (now, or flushed plain at
#                              a later dispatch / graph end -- the hold expired)
#   Y == ggml_gemv_q4_0_blk128bias   the h1005 fused residual body: the MUL_MAT
#                              held (gaudi-ops.cpp, gemv_bias_shape, n == 5120 &&
#                              k in {6144, 17408}) and the paired ADD launched it
#                              under bias_fused_kernel() with tensors[4] = bias,
#                              tensors[5] = the ADD's dst
#   Y == ggml_gemv_q4_0_bias        the h481 natural-plane bias body (n == 48)
#   Y == ggml_gemv_q4_0_bias_splp   the h971/h1216 softplus x scale body (the
#                              launch moves to the scaling MUL; SOFTPLUS claimed)
#   anything else              ANOMALY (printed; the census is then not trusted)
# The descriptor line (`trace: K N N_pad`) prints BEFORE the hold and the next
# launch trace after IT is the producer (ggml_quantize_q8_1_pack_xp) when the
# activation is a D6 miss -- which is why the pairing anchors on the HELD line,
# not the descriptor: a D6 hit prints no producer at all.
function classify(y, x) {
    if (y == x) return "plain"
    if (y == "ggml_gemv_q4_0_blk128bias") return "blk128bias"
    if (y == "ggml_gemv_q4_0_bias") return "bias"
    if (y == "ggml_gemv_q4_0_bias_splp") return "splp"
    return "anomaly"
}
/graph_compute: node [0-9]+ .*\([A-Z_]+\)$/ {
    s = $0
    sub(/.*graph_compute: node [0-9]+ /, "", s)
    op = s; sub(/^.*\(/, "", op); sub(/\)$/, "", op)
    nm = s; sub(/ \([A-Z_]+\)$/, "", nm)
    nn++; NOP[nn] = op; NNAME[nn] = nm
    next
}
/graph_compute: [0-9]+ node\(s\)/ { ng++; GL[ng] = NR; next }
/trace: K [0-9]+ N [0-9]+ N_pad [0-9]+/ {
    s = $0; sub(/.*trace: K /, "", s); split(s, a, " ")
    kn_K = a[1] + 0; kn_N = a[3] + 0
    next
}
/launching gemv \(items [0-9]+, kernel [A-Za-z0-9_]+\)/ {
    s = $0; sub(/.*launching gemv \(items /, "", s); split(s, a, /[^A-Za-z0-9_]+/)
    nd++; DL[nd] = NR; DI[nd] = a[1] + 0; DK[nd] = a[3]; DKN[nd] = kn_K; DNN[nd] = kn_N
    DN[nd] = (nn > 0 && NOP[nn] == "MUL_MAT") ? NNAME[nn] : "?"
    kn_K = 0; kn_N = 0
    next
}
/launch trace: [A-Za-z0-9_]+ entry/ {
    s = $0; sub(/.*launch trace: /, "", s); sub(/ entry.*/, "", s)
    nl++; LL[nl] = NR; LK[nl] = s
    next
}
END {
    ne = 0
    for (d = 1; d <= nd; d++) if (DNN[d] == LM) { ne++; E[ne] = d }
    printf "TRACELINES lines=%d gemv_dispatches=%d launch_traces=%d device_graphs=%d lm_heads=%d\n", NR, nd, nl, ng, ne
    if (ne < 2) { printf "TRACEWINDOW NONE: fewer than two LM heads (N=%d) in the log\n", LM; exit 0 }
    tt = T; if (tt > ne - 1) tt = ne - 1
    first = DL[E[ne - tt]]; last = DL[E[ne]]
    printf "TRACEWINDOW tokens=%d dispatch_lines=%d..%d\n", tt, first, last
    l = 1; nwin = 0
    for (d = 1; d <= nd; d++) {
        if (DL[d] <= first || DL[d] > last) continue
        nwin++
        key = DK[d] " K=" DKN[d] " N=" DNN[d] " items=" DI[d]
        cnt[key]++
        bw = 0.5; if (DNN[d] == LM) bw = 0.82
        mb[key] = DKN[d] * DNN[d] * bw / 1e6
        while (l <= nl && LL[l] <= DL[d]) l++
        y = "NONE"; if (l <= nl) y = LK[l]
        cls = classify(y, DK[d])
        tot[cls]++
        base = DN[d]; sub(/-[0-9]+$/, "", base)
        if (base ~ /^node_[0-9]+$/) base = "node_*"    # unnamed tensors: one class
        hk = "base=" base " K=" DKN[d] " N=" DNN[d] " items=" DI[d]
        htot[hk]++
        hcls[hk SUBSEP cls]++
        if (cls == "anomaly") anom[y]++
        if (DI[d] == 10 && DNN[d] == 5120) { fam++; famcls[cls]++ }
    }
    for (k in cnt) printf "TRACEDISP %.1f %s MB_per_token=%.1f\n", cnt[k] / tt, k, mb[k] * cnt[k] / tt
    for (k in htot) printf "TRACEHELD %.1f %s plain=%.1f blk128bias=%.1f bias=%.1f splp=%.1f anomaly=%.1f\n", htot[k] / tt, k, hcls[k SUBSEP "plain"] / tt, hcls[k SUBSEP "blk128bias"] / tt, hcls[k SUBSEP "bias"] / tt, hcls[k SUBSEP "splp"] / tt, hcls[k SUBSEP "anomaly"] / tt
    for (i = 1; i <= nl; i++) if (LL[i] > first && LL[i] <= last) lc[LK[i]]++
    for (k in lc) printf "TRACELAUNCH %.1f %s\n", lc[k] / tt, k
    gw = 0; for (i = 1; i <= ng; i++) if (GL[i] > first && GL[i] <= last) gw++
    printf "TRACEGRAPH device_graphs_per_token=%.1f (token_profile.py --graphs takes THIS)\n", gw / tt
    printf "TRACEFAMILY items=10 N=5120 dispatches_per_token=%.1f fused_blk128bias=%.1f plain=%.1f anomaly=%.1f\n", fam / tt, famcls["blk128bias"] / tt, famcls["plain"] / tt, famcls["anomaly"] / tt
    v = nwin / tt
    printf "TRACESUM gemv_dispatches_per_token=%.1f vs_plan_gate_497=%+.1f%% plain=%.1f fused_blk128bias=%.1f fused_bias=%.1f fused_splp=%.1f anomaly=%.1f\n", v, (v - 497.0) / 497.0 * 100.0, tot["plain"] / tt, tot["blk128bias"] / tt, tot["bias"] / tt, tot["splp"] / tt, tot["anomaly"] / tt
    for (k in anom) printf "TRACEANOMALY next_launch=%s count_in_window=%d\n", k, anom[k]
}
TRACE_EOF

# ---------------------------------------------------------------------------
# card-free censuses (also what the run mode prints per arm)
# ---------------------------------------------------------------------------
csv_census() {   # <csv> <tokens> [graphs]
    local csv=$1 T=$2 G=${3:-353} b lo hi n fallback=0 out
    [ -s "$csv" ] || { echo "  CSV missing or empty: $csv"; return 1; }
    head -n 1 "$csv" | grep -q '^kind,name,t0_us,dur_us,a,b,c' || { echo "  CSVHDR BAD: $(head -n 1 "$csv" | cut -c1-80)"; return 1; }
    b=$(awk -F, -v T="$T" '$1=="token"{n++; t[n]=$3+0} END{ if (n > T) printf "%.1f %.1f %d\n", t[n-T], t[n], n; else printf "NONE NONE %d\n", n }' "$csv")
    read -r lo hi n <<< "$b"
    if [ "$lo" = NONE ]; then    # no token rows: the S-consecutive-graph-row window
        fallback=1
        lo=$(awk -F, -v N=$((T * G)) '$1=="graph"{n++; t[n]=$3+0} END{ if (n > N) printf "%.1f\n", t[n-N]; else print "NONE" }' "$csv")
        hi=$(awk -F, '$1=="graph"{e=$3+$4} END{ printf "%.1f\n", e }' "$csv")
        [ "$lo" != NONE ] || { echo "  CSVWINDOW NONE: token rows=$n, graph rows < $((T * G))"; return 1; }
    fi
    echo "  CSV rows=$(wc -l < "$csv") bytes=$(stat -c %s "$csv") window_tokens=$T token_rows=$n lo=$lo hi=$hi$( [ $fallback = 1 ] && echo " (FALLBACK: graph-row window at --graphs $G assumed)" )"
    out=$(awk -v T="$T" -v lo="$lo" -v hi="$hi" -f "$AWKD/csv.awk" "$csv")
    printf '%s\n' "$out" | grep -v -E '^CSVOP |^CSVKIND ' | sed 's/^/  /'
    printf '%s\n' "$out" | grep '^CSVKIND ' | awk '{print $2, $3}' | sort | tr '\n' ';' | sed 's/^/  CSVKINDS (whole file): /; s/;$/\n/'
    printf '%s\n' "$out" | grep '^CSVOP ' | sort -k2,2nr | head -16 | sed 's/^/  /'
    return 0
}

trace_census() {   # <log> <tokens>
    local log=$1 T=$2 out
    [ -s "$log" ] || { echo "  trace log missing or empty: $log"; return 1; }
    out=$(awk -v T="$T" -v LM="$LM" -f "$AWKD/trace.awk" "$log")
    printf '%s\n' "$out" | grep -v -E '^TRACEDISP |^TRACELAUNCH |^TRACEHELD ' | sed 's/^/  /'
    echo "  TRACEHELD (per dispatch class; held -> the kernel that ran):"
    printf '%s\n' "$out" | grep '^TRACEHELD ' | sort -k2,2nr | sed 's/^TRACEHELD /    /'
    echo "  TRACEDISP (per kernel x K x N x items):"
    printf '%s\n' "$out" | grep '^TRACEDISP ' | sort -k2,2nr | sed 's/^TRACEDISP /    /'
    echo "  TRACELAUNCH (every launch trace in the window, per token):"
    printf '%s\n' "$out" | grep '^TRACELAUNCH ' | sort -k2,2nr | head -28 | sed 's/^TRACELAUNCH /    /'
    return 0
}

if [ "${1:-}" = census ]; then   # card-free: identical awk, dev box, a fetched file
    case "${2:-}" in
        trace) [ -n "${3:-}" ] || { echo "usage: $0 census trace <log> [tokens=3]" >&2; exit 1; }
               trace_census "$3" "${4:-3}" ;;
        csv)   [ -n "${3:-}" ] || { echo "usage: $0 census csv <csv> [tokens=6] [graphs=353]" >&2; exit 1; }
               csv_census "$3" "${4:-6}" "${5:-353}" ;;
        *) echo "usage: $0 census trace <log> [tokens] | census csv <csv> [tokens] [graphs]" >&2; exit 1 ;;
    esac
    exit $?
fi

# ---------------------------------------------------------------------------
# run mode (in the device container)
# ---------------------------------------------------------------------------
WANT_REV="${1:-}"
ARMS="${2:-}"
[ -n "$WANT_REV" ] && [ -n "$ARMS" ] || { echo "usage: $0 <rev> <arm>[,<arm>...]   arms: trace tx0 a b c d   (<= 2 arms = 2 x 27B loads per invocation)" >&2; exit 1; }
[ -d /mnt/build_gaudi ] || { echo "$PFX: not in the device container (no /mnt/build_gaudi); card-free use: $0 census trace|csv <file>" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$WANT_REV"*) ;;
    *) echo "$PFX: build_rev.txt='$REV' does not start with '$WANT_REV' -- refusing to run (re-sync the tree first)" >&2; exit 1 ;;
esac

# arms -> at most 2 (each is a 27B load)
NLOADS=0
for a in ${ARMS//,/ }; do
    case "$a" in trace|tx0|a|b|c|d) NLOADS=$((NLOADS + 1)) ;;
        *) echo "$PFX: unknown arm '$a' (trace tx0 a b c d)" >&2; exit 1 ;;
    esac
done
[ "$NLOADS" -le 2 ] || { echo "$PFX: $NLOADS arms = $NLOADS x 27B loads in ONE container; the host has 14 GB RAM (<= 2 per invocation)" >&2; exit 1; }

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
LOG="$OUT/${PFX}_summary.$REV.log"          # APPENDED: never truncate a peer container's block
KD=/mnt/build_gaudi/kernels
export GGML_GAUDI_KERNEL_PATH="$KD"         # the dir the LUT gate below checks
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"

N=0; FAULTS=0; HARDSTOP=0; GATE_BAD=0
say() { echo "$@" | tee -a "$LOG"; }
arm_tag() { case "$1" in trace) echo trace ;; tx0) echo trace_xd0 ;; a) echo a_pc1 ;; b) echo b_pc0 ;; c) echo c_pc0_xd0 ;; d) echo d_pc0_bias0 ;; esac; }
unset_args() { local k s=''; for k in $UNSET_KNOBS; do s="$s -u $k"; done; echo "$s"; }
strip_ansi() { sed -E 's/\x1b\[[0-9;]*m//g' "$1"; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
kbstr() { local c; c=$(grep -a -c -F -- "$1" libggml-gaudi.so 2>/dev/null); echo "${c:-0}"; }   # grep -c prints 0 AND exits 1 on zero matches

say "== $PFX $(date -u +%Y-%m-%dT%H:%M:%SZ) rev=$REV (want ^$WANT_REV) container=$(hostname) arms=$ARMS -- PROFILING artefact: every number below is on the profiling build at $REV =="
say "== PRE (card-free gates; any failure stops before a model load) =="
_n=$(kbstr GGML_GAUDI_PERF_LOGGER)
say "  profiling build: GGML_GAUDI_PERF_LOGGER strings in libggml-gaudi.so = $_n (>= 1 required)"
[ "$_n" -ge 1 ] || { say "  !! not a profiling build -- refusing"; exit 2; }
say "  knob strings in libggml-gaudi.so: Q4_XD_IN_PLANE=$(kbstr GGML_GAUDI_Q4_XD_IN_PLANE) Q4_XD_IN_PLANE_BIAS=$(kbstr GGML_GAUDI_Q4_XD_IN_PLANE_BIAS) GEMV_SP=$(kbstr GGML_GAUDI_GEMV_SP) GEMV_BIAS_BLK128=$(kbstr GGML_GAUDI_GEMV_BIAS_BLK128) PASS_CACHE=$(kbstr GGML_GAUDI_PASS_CACHE) REQUIRE_LUTS=$(kbstr GGML_GAUDI_REQUIRE_LUTS)"
case "$ARMS" in *d*)
    [ "$(kbstr GGML_GAUDI_Q4_XD_IN_PLANE_BIAS)" -ge 1 ] || { say "  !! arm d: GGML_GAUDI_Q4_XD_IN_PLANE_BIAS has no reader in this libggml-gaudi.so (h1239 not shipped at $REV) -- REFUSING arm d (it would be a silent duplicate of b)"; exit 2; } ;;
esac
for f in tpc_func_lut.bin tpc_func_lut32.bin; do
    if [ -s "$KD/$f" ]; then say "  LUT $KD/$f $(stat -c %s "$KD/$f") B md5=$(md5of "$KD/$f")"; else say "  !! LUT MISSING $KD/$f (h525: a fresh tree faults the card) -- refusing"; exit 1; fi
done
[ "$(stat -c %s "$KD/tpc_func_lut.bin")" -ge 868352 ] || { say "  !! tpc_func_lut.bin < 0xD4000 B -- refusing"; exit 1; }
[ -f "$M27" ] || { say "  !! missing $M27"; exit 1; }
say "  md5 llama-bench=$(md5of ./llama-bench) llama-cli=$(md5of ./llama-cli) libggml-gaudi.so=$(md5of ./libggml-gaudi.so) libggml_gaudi_kernels_glue.so=$(md5of "$KD/libggml_gaudi_kernels_glue.so" 2>/dev/null)"
say "  kernel objects: blk128shuf_xp=$(md5of "$KD/gemv_q4_0_blk128shuf_xp_gaudi2.o") blk128bias=$(md5of "$KD/gemv_q4_0_blk128bias_gaudi2.o") blk128shuf=$(md5of "$KD/gemv_q4_0_blk128shuf_gaudi2.o") quantize_q8_1_pack_xp=$(md5of "$KD/quantize_q8_1_pack_xp_gaudi2.o")"
say "  model $M27 $(stat -c %s "$M27") B"
# what the container already carries: everything GGML_GAUDI_* is printed so a stray
# --env is visible before it is unset (the arms unset everything in UNSET_KNOBS)
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-900)"
UNSET_ARGS="$(unset_args)"

# model-free card gate (no TPC launch, no LUT line here)
./gaudi-bringup smoke > "$OUT/${PFX}_smoke.$REV.log" 2>&1
if ! grep -aqE 'card: HL2' "$OUT/${PFX}_smoke.$REV.log"; then
    say "  !! smoke: no HL2 card ($(grep -aoE 'card: [A-Za-z0-9]+|RUNG 1 FAIL.*' "$OUT/${PFX}_smoke.$REV.log" | head -1)) -- stopping before any load"
    exit 2
fi
say "  SMOKE $(grep -am1 -E 'card: HL2' "$OUT/${PFX}_smoke.$REV.log")"

# ---------------------------------------------------------------------------
# one arm
# ---------------------------------------------------------------------------
judge() {   # <arm> <log> <csv or -> <rc> <wall_s> <want_pc 1|0> <want_rows 1|0>
    local arm=$1 log=$2 csv=$3 rc=$4 wall=$5 wpc=$6 wrows=$7 flag=OK
    local attest npc nfin rows
    attest=$(grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$log")
    if [ -z "$attest" ]; then flag=NOATTEST; FAULTS=$((FAULTS + 1)); fi
    if grep -aq 'MOCK launcher' "$log"; then flag=MOCK; FAULTS=$((FAULTS + 1)); fi
    if [ "$rc" != 0 ]; then flag="${flag}(rc=$rc)"; fi
    say "  RUN rc=$rc wall=${wall}s log=$(basename "$log")"
    say "  ATTEST ${attest:-NONE}"
    if grep -aEq "$HARD_RE" "$log"; then
        flag=HARD-FAULT; FAULTS=$((FAULTS + 1)); HARDSTOP=1
        say "  FAULT $(grep -am2 -E "$HARD_RE" "$log" | cut -c1-200 | tr '\n' '|')"
    else
        say "  FAULT none (regex: $HARD_RE)"
    fi
    say "  LUT $(grep -am1 -E 'TPC function LUT arena|no TPC function LUTs' "$log" || echo '(no LUT line: llama-bench drops INFO/WARN; see PRE + REQUIRE_LUTS)')"
    npc=$(grep -ac '\[gaudi-pass-cache\]' "$log"); nfin=$(grep -ac 'L10 pass cache FINAL' "$log")
    say "  REGIME pass-cache: [gaudi-pass-cache] lines=$npc FINAL lines=$nfin $(grep -am1 'L10 pass cache FINAL' "$log" | cut -c1-140)"
    case "$wpc" in
        1) [ "$nfin" -ge 1 ] || { flag="${flag}(pc-not-on)"; GATE_BAD=1; } ;;
        0) { [ "$npc" -eq 0 ] && [ "$nfin" -eq 0 ]; } || { flag="${flag}(pc-not-off)"; GATE_BAD=1; } ;;
    esac
    say "  XD-IN-PLANE $(grep -am1 -E 'Q4 xd-in-plane (ON|OFF|XR)' "$log" | cut -c1-220)$( [ "$wrows" = 1 ] && echo '  (expected EMPTY: llama-bench drops INFO; the regime is the ENV line + PRE knob string)')"
    say "  TIMING (read the LAST census block: the summary prints twice, the first is zeros)"
    grep -a -n -E '\[gaudi-timing\] --- (L10 census|L10 multicache|L10 pass cache)' "$log" | sed 's/^/    /'
    rows=$(strip_ansi "$log" | grep -E '^\| [A-Za-z0-9]' | grep -v -E '^\| model')
    if [ "$wrows" = 1 ]; then
        if [ -n "$rows" ]; then printf '%s\n' "$rows" | sed 's/^/  ROW /'; else flag="${flag}(no-row)"; FAULTS=$((FAULTS + 1)); fi
    fi
    say "  BUILD $(grep -am1 -E '^build: ' "$log" || echo 'NONE')"
    if [ "$csv" != - ]; then
        if csv_census "$csv" 6; then :; else flag="${flag}(csv)"; FAULTS=$((FAULTS + 1)); fi
    fi
    say "VERDICT $arm: $flag"
    if [ "$HARDSTOP" = 1 ]; then
        say "!! HARD FAULT -- stopping this container (do not retry the arm; fault cap 0)"
        say "[$PFX $ARMS] STOPPED arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
        exit 3
    fi
}

run_trace() {   # <arm>
    local arm=$1 tag log rc t0 t1
    tag=$(arm_tag "$arm"); log="$OUT/${PFX}_${tag}.$REV.log"
    local -a E=(GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 GGML_GAUDI_REQUIRE_LUTS=1)
    if [ "$arm" = tx0 ]; then E+=(GGML_GAUDI_Q4_XD_IN_PLANE=0); fi
    N=$((N + 1))
    say "-- arm $arm: item 0 launch census, llama-cli -v -n 8, flagless shipped regime, PASS_CACHE=0 (every graph builds)$( [ "$arm" = tx0 ] && echo ' + Q4_XD_IN_PLANE=0 (arm c regime proof)' ) --"
    say "CMD: env (unset: $(echo $UNSET_KNOBS | tr ' ' '\n' | wc -w) knobs) ${E[*]} ./llama-cli -m $M27 -c 512 -p \"The capital of France is\" -n 8 --ignore-eos -ngl 99 --temp 0 -st -v"
    t0=$(date +%s)
    env $UNSET_ARGS "${E[@]}" ./llama-cli -m "$M27" -c 512 -p "The capital of France is" -n 8 --ignore-eos -ngl 99 --temp 0 -st -v > "$log" 2>&1
    rc=$?; t1=$(date +%s)
    judge "$arm" "$log" - "$rc" "$((t1 - t0))" 0 0
    say "  SOFTPLUS/CLAIM lines: $(grep -a -c -E 'SOFTPLUS|softplus' "$log") (first: $(grep -am1 -i -E 'claim.*softplus|softplus.*claim' "$log" | cut -c1-160))"
    say "  OP_TRACE [gaudi-op] lines=$(grep -ac '^\[gaudi-op\]' "$log") Q8_TRACE dispatch lines=$(grep -ac 'launching gemv' "$log") launch-trace lines=$(grep -ac 'launch trace:' "$log") device-graph lines=$(grep -ac -E 'graph_compute: [0-9]+ node\(s\)' "$log") generated=$(grep -ac -E 'LMA\]|decoded' "$log")"
    trace_census "$log" 3 || GATE_BAD=1
    say "LOGF $log"
}

run_bench() {   # <arm>
    local arm=$1 tag log csv rc t0 t1 wpc desc
    tag=$(arm_tag "$arm"); log="$OUT/${PFX}_${tag}.$REV.log"; csv="$OUT/${PFX}_${tag}.$REV.csv"
    local -a E=(GGML_GAUDI_PROFILE="$csv" GGML_GAUDI_REQUIRE_LUTS=1)
    case "$arm" in
        a) E+=(GGML_GAUDI_PASS_CACHE=1); wpc=1; desc="PASS_CACHE=1 (the product token)" ;;
        b) E+=(GGML_GAUDI_PASS_CACHE=0); wpc=0; desc="PASS_CACHE=0 (attribution)" ;;
        c) E+=(GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q4_XD_IN_PLANE=0); wpc=0; desc="PASS_CACHE=0 + Q4_XD_IN_PLANE=0 (the pre-h1234 body, same binary)" ;;
        d) E+=(GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0); wpc=0; desc="PASS_CACHE=0 + Q4_XD_IN_PLANE_BIAS=0" ;;
    esac
    N=$((N + 1))
    rm -f "$csv"
    say "-- arm $arm: llama-bench $BENCH_ARGS, GGML_GAUDI_PROFILE, $desc --"
    say "CMD: env (unset: $(echo $UNSET_KNOBS | tr ' ' '\n' | wc -w) knobs) ${E[*]} ./llama-bench -m $M27 $BENCH_ARGS"
    t0=$(date +%s)
    env $UNSET_ARGS "${E[@]}" ./llama-bench -m "$M27" $BENCH_ARGS > "$log" 2>&1
    rc=$?; t1=$(date +%s)
    if [ ! -s "$csv" ]; then
        judge "$arm" "$log" - "$rc" "$((t1 - t0))" "$wpc" 1
        say "  !! CSV $csv missing or empty -- the profiler wrote nothing (not a profiling build? GGML_GAUDI_PROFILE not set?)"
        FAULTS=$((FAULTS + 1)); GATE_BAD=1
    else
        judge "$arm" "$log" "$csv" "$rc" "$((t1 - t0))" "$wpc" 1
    fi
    say "LOGF $log"
    [ -s "$csv" ] && say "CSVF $csv"
}

for arm in ${ARMS//,/ }; do
    case "$arm" in
        trace|tx0) run_trace "$arm" ;;
        a|b|c|d)   run_bench "$arm" ;;
    esac
done

say "[$PFX $ARMS] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
