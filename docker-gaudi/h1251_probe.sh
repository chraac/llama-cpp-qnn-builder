#!/bin/bash
# h1251 -- decode-map re-base driver (plan h1251 items 1 and 2).  CARD-FREE
# AUTHORING: this file builds nothing and runs nothing on its own; it is moved
# into a build tree and run INSIDE the device container by the card worker.
#
# SUPERSEDED arms by h1253 (2026-12-04): A1 (GGML_GAUDI_Q4_XD_IN_PLANE=0, the
# retired plain body) and A2 (GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0, the retired old
# fused-body knob) both REFUSE now (D3: ERROR naming h1253, non-zero exit at the
# first decode dispatch). Run those two only against a pre-h1253 build.
#
# Two subcommands, one tree per invocation (the caller batches arms across
# container invocations -- the 14 GB host allows <= 2 x 27B loads per call and
# each arm is its OWN process, never two at once):
#
#   account <tree> <arm>[,<arm>...]   item 1, the token account
#     A0  llama-bench under GGML_GAUDI_PROFILE=<csv>, PASS_CACHE=0 (attribution)
#     A1  the same, PASS_CACHE=1 (product)                 -> h1251_prof_cacheon.<rev>.csv
#     A2  llama-cli -v -n 8, PASS_CACHE=0 + Q8_TRACE + OP_TRACE (ordinal pairing)
#     A3  llama-bench, GGML_GAUDI_LAUNCH_TIMING=1, PASS_CACHE=1 (h878 host bill)
#     A4  the same, PASS_CACHE=0
#     A0-A2 need the PROFILING tree (/mnt/build_gaudi_prof); A3/A4 need the
#     RELEASE tree (/mnt/build_gaudi).  The tree gate below REFUSES a
#     profiling tree for A3/A4 and a release tree for A0-A2 (never mix the
#     product token with the profiling artefact).
#
#   ladder <tree> <arm>[,<arm>...]     item 2, the ablation ladder
#     The caller supplies this order (<= 2 arms per invocation):
#       D0 A1 A2 A3 A4 A5 A6 A7 A8 A9 A10 D1 A11 A12 A13 A14 A15 A16 A17 A18
#       A19 A20 D2 B1 B2 B3 B4 B5 B6 B7 B8 B9 B10 B11 B12 B13 B14 D3
#     D0..D3 = flagless default (no arm knob).  Every arm is
#       llama-bench -m models/Qwen3.8-27B-q4.gguf -n 64 -r 5 -ngl 99 -lm dio
#     with exactly ONE knob at its off spelling; every inherited GGML_GAUDI_*
#     is removed and the harness re-adds only KERNEL_PATH / REQUIRE_LUTS /
#     LAUNCH plus the compose default PASS_CACHE=1 (see REGIME below).
#     No arm ever runs with OP_TRACE, Q8_TRACE or GGML_GAUDI_PROFILE.
#
# REGIME (why PASS_CACHE=1 is in the ladder baseline): compose forwards
# `GGML_GAUDI_PASS_CACHE: ${GGML_GAUDI_PASS_CACHE-1}` -- the ONLY non-empty
# compose default among the ladder knobs (all others are `${X:-}`, i.e. empty).
# "Every other knob as the compose default delivers it" therefore means
# PASS_CACHE=1 + every other GGML_GAUDI_* unset.  A18's off arm is that
# baseline's off spelling (host EMPTY / "0"); it is NOT a no-op.
#
# Off spellings (all verified against ggml/src/ggml-gaudi at dev 6811c6316b):
#   A1  GGML_GAUDI_Q4_XD_IN_PLANE=0
#   A2  GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0
#   A3  GGML_GAUDI_GEMV_BIAS_BLK128=0
#   A4  GGML_GAUDI_GEMV_BIAS=0
#   A5  GGML_GAUDI_GEMV_SP=0
#   A6  GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp          (COUPLED: in-plane too)
#   A7  GGML_GAUDI_RMS_NORM_SCALE=0
#   A8  GGML_GAUDI_RMS_NORM_SCALE_S=0
#   A9  GGML_GAUDI_D6=0
#   A10 GGML_GAUDI_ADD_TAIL=0
#   A11 GGML_GAUDI_ATTN=0
#   A12 GGML_GAUDI_ATTN_D256=0
#   A13 GGML_GAUDI_CLAIM_DELTA=0
#   A14 GGML_GAUDI_HOST_BUFT=0
#   A15 GGML_GAUDI_Q6_K=0
#   A16 GGML_GAUDI_CPY_PACKED=0
#   A17 GGML_GAUDI_L9=0
#   A18 GGML_GAUDI_PASS_CACHE=<empty>
#   A19 GGML_GAUDI_FA_KERNEL=ggml_flash_attn_ext_f32
#   A20 GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32
#   B1  GGML_GAUDI_BATCH=0              (COUPLED: pass cache off too)
#   B2  GGML_GAUDI_CS_SINGLE=0
#   B3  GGML_GAUDI_IMG_ARENA=0          (COUPLED: pass cache off too)
#   B4  GGML_GAUDI_BATCH_WAR=0          (off arm may be an invalid configuration)
#   B5  GGML_GAUDI_BATCH_RAWIN=0        (off arm may be an invalid configuration)
#   B6  GGML_GAUDI_BATCH_PREVDEP=0
#   B7  GGML_GAUDI_BATCH_PIPE=0
#   B8  GGML_GAUDI_CROSS_GRAPH=0
#   B9  GGML_GAUDI_KERNEL_CACHE=0
#   B10 GGML_GAUDI_PASS_CACHE_MULTI=0
#   B11 GGML_GAUDI_PASS_CACHE_FILL=0
#   B12 GGML_GAUDI_BATCH_PUB=signal
#   B13 GGML_GAUDI_PUB_OP=0
#   B14 GGML_GAUDI_MIN_ITEMS_PER_PART=0
#
# Stop rules (item 2): any fault string or MOCK line stops the block and
# records the arm; a bracketing default outside H1251_BASELINE (default 17.63)
# +/- 0.7 % stops the block for re-attestation (hl-smi numeric, no foreign
# container). H1251_BASELINE re-bases ONLY the stop gate -- the charted deltas
# are always vs the in-session bracketing defaults, so an absolute offset
# cancels; H1251_TOL_PCT (default 0.7) widens the band when it is below the
# observed cross-run spread (two clean D0s at 17.63 / 17.76 = 0.73 %); B4/B5 with
# no timing row are recorded "not a valid configuration" and the block
# continues.  The formal delta is item 3's: the summary line carries tg64, the
# last L10 census, the LAST pass-cache FINAL line, the build stamp and rev, so
# the join is offline.  A best-effort vs-last-default delta is printed too.
#
# Harness (cloned from h1241_probe.sh): set -u, tree/LUT gates before any
# model load, per-arm attestation (hlthunk card, 0 MOCK, 0 fault), logs named
# after build_rev.txt, one appended summary block per invocation.
#
# Outputs ($RUN_LOG_PATH/gaudi, default /mnt/run_logs/gaudi):
#   h1251_account_summary.<rev>.log    APPENDED, one block per invocation
#   h1251_ladder_summary.<rev>.log     APPENDED, one parseable ARM line per arm
#   h1251_prof_cache{off,on}.<rev>.{log,csv}
#   h1251_trace.<rev>.log
#   h1251_timing_cache{off,on}.<rev>.log
#   h1251_lad_<arm>.<rev>.log
#
# Usage (in the device container):
#   ./h1251_probe.sh account /mnt/build_gaudi_prof A0,A1
#   ./h1251_probe.sh account /mnt/build_gaudi_prof A2
#   ./h1251_probe.sh account /mnt/build_gaudi A3,A4
#   ./h1251_probe.sh ladder  /mnt/build_gaudi D0,A1
#   ./h1251_probe.sh                     # help + the arm order (no model load)
set -u

PFX=h1251
M27=models/Qwen3.8-27B-q4.gguf
LM=248320                                  # the 27B LM head's N (h1241)
BASELINE="${H1251_BASELINE:-17.63}"          # h1249 flagless 27B tg64 mean; H1251_BASELINE re-bases the STOP gate only (deltas stay vs in-session defaults)
TOL_PCT="${H1251_TOL_PCT:-0.7}"            # the plan's re-attest band; H1251_TOL_PCT widens it when the band is below the cross-run spread
ACCOUNT_BENCH_ARGS='-p 512 -n 64 -r 3 -ngl 99 -lm dio'
LADDER_BENCH_ARGS='-n 64 -r 5 -ngl 99 -lm dio'
CLI_PROMPT='The capital of France is'
HARD_RE='tpc_hbw_rresp_err|CS [0-9]+ not completed|completion STALLED|no pass snapshot|exceeds LUT cache|no usable device|device reset|repack: reading the weight back failed|upload failed|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|hlthunk_device_memory_alloc failed|needs a TPC LUT payload|std::bad_alloc|Segmentation fault|Aborted \(core'

AWKD="$(mktemp -d /tmp/h1251.XXXXXX)" || exit 1
trap 'rm -rf "$AWKD"' EXIT

# ---------------------------------------------------------------------------
# awk census programs (cloned from h1241_probe.sh; POSIX awk only)
# ---------------------------------------------------------------------------
cat > "$AWKD/csv.awk" <<'CSV_EOF'
# h1251 CSV census (same program as h1241). Window: the last T `token` rows.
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
# h1251 trace census (same program as h1241). Input: llama-cli -v under
# Q8_TRACE + OP_TRACE with PASS_CACHE=0. Window: the last T decode tokens,
# a token ending at its LM-head GEMV dispatch (N == LM).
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
        if (base ~ /^node_[0-9]+$/) base = "node_*"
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
    printf "TRACEGRAPH device_graphs_per_token=%.1f\n", gw / tt
    printf "TRACEFAMILY items=10 N=5120 dispatches_per_token=%.1f fused_blk128bias=%.1f plain=%.1f anomaly=%.1f\n", fam / tt, famcls["blk128bias"] / tt, famcls["plain"] / tt, famcls["anomaly"] / tt
    v = nwin / tt
    printf "TRACESUM gemv_dispatches_per_token=%.1f vs_plan_gate_497=%+.1f%% plain=%.1f fused_blk128bias=%.1f fused_bias=%.1f fused_splp=%.1f anomaly=%.1f\n", v, (v - 497.0) / 497.0 * 100.0, tot["plain"] / tt, tot["blk128bias"] / tt, tot["bias"] / tt, tot["splp"] / tt, tot["anomaly"] / tt
    for (k in anom) printf "TRACEANOMALY next_launch=%s count_in_window=%d\n", k, anom[k]
}
TRACE_EOF

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
usage() {
    sed -n '2,/^set -u/p' "$0" | sed -n 's/^# \{0,1\}//p'
    echo
    echo "arm order (ladder): D0 A1 A2 A3 A4 A5 A6 A7 A8 A9 A10 D1 A11 A12 A13 A14 A15 A16 A17 A18 A19 A20 D2 B1 B2 B3 B4 B5 B6 B7 B8 B9 B10 B11 B12 B13 B14 D3"
    echo "account arms: A0 A1 A2 (profiling tree) | A3 A4 (release tree)"
    echo "<= 2 arms per invocation (2 x 27B loads); one process per arm."
}

die() { echo "$PFX: $*" >&2; exit 1; }

strip_ansi() { sed -E 's/\x1b\[[0-9;]*m//g' "$1"; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
kbstr() { local c; c=$(grep -a -c -F -- "$1" libggml-gaudi.so 2>/dev/null); echo "${c:-0}"; }

# exact tg64 cell from the last llama-bench row (e.g. 17.63+/-0.06)
tg64_of() {
    strip_ansi "$1" | awk -F'|' '/ tg64 / { v = $(NF-1); gsub(/ /, "", v); last = v } END { if (last != "") print last }'
}
tg_num() { printf '%s' "$1" | sed 's/[^0-9.].*//'; }
last_line() { grep -a -F -- "$2" "$1" | tail -1; }

in_band() {   # <tg number>
    awk -v v="$1" -v b="$BASELINE" -v t="$TOL_PCT" 'BEGIN { lo=b*(1-t/100); hi=b*(1+t/100); exit !(v+0 >= lo && v+0 <= hi) }'
}

# The baseline env for EVERY arm: every inherited GGML_GAUDI_* (and the
# transport override) is removed; the harness re-adds only its own knobs and
# the compose default PASS_CACHE=1.  Rebuilt once, before any arm runs.
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
UNSET_ARGS+=(-u GAUDI_SUBMIT)

BASE_ENV=()      # filled after the tree is known (KERNEL_PATH is tree-relative)
EXTRA=()         # the arm's one knob (empty for D arms)
RUN_ENV=()

merge_env() {
    local kv k e skip
    RUN_ENV=()
    for kv in "${BASE_ENV[@]}"; do
        k=${kv%%=*}; skip=0
        for e in ${EXTRA[@]+"${EXTRA[@]}"}; do
            [ "${e%%=*}" = "$k" ] && skip=1
        done
        [ "$skip" -eq 0 ] && RUN_ENV+=("$kv")
    done
    for e in ${EXTRA[@]+"${EXTRA[@]}"}; do RUN_ENV+=("$e"); done
}

run_cmd() {   # <log> <cmd...>
    local log=$1; shift
    env "${UNSET_ARGS[@]}" ${RUN_ENV[@]+"${RUN_ENV[@]}"} "$@" > "$log" 2>&1
}

# Attestation / fault gate (h1241/h1249 form).  Both return 0 when clean.
attest() {
    local log=$1 line
    line=$(grep -a -m1 '\[gaudi-device\] hlthunk launcher: card' "$log")
    [ -n "$line" ] || { echo "  !! NO ATTESTATION (hlthunk card line absent) in $(basename "$log")" >&2; return 1; }
    grep -aq 'MOCK launcher' "$log" && { echo "  !! MOCK launcher in $(basename "$log")" >&2; return 1; }
    echo "  ATTEST $line"
    return 0
}
fault_gate() {
    local log=$1
    if grep -aEq "$HARD_RE" "$log"; then
        echo "  !! FAULT in $(basename "$log"):" >&2
        grep -am3 -E "$HARD_RE" "$log" >&2
        return 1
    fi
    return 0
}

lut_gate() {   # <tree>
    local kd="$1/kernels"
    [ -s "$kd/tpc_func_lut.bin" ]   || { echo "  !! LUT MISSING $kd/tpc_func_lut.bin (h525: a fresh tree faults the card) -- refusing any model load" >&2; return 1; }
    [ -s "$kd/tpc_func_lut32.bin" ] || { echo "  !! LUT MISSING $kd/tpc_func_lut32.bin -- refusing any model load" >&2; return 1; }
    [ "$(stat -c %s "$kd/tpc_func_lut.bin")" -ge 868352 ] || { echo "  !! tpc_func_lut.bin < 0xD4000 B -- refusing" >&2; return 1; }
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
    printf '%s\n' "$out" | grep -q 'TRACEWINDOW NONE' && return 1
    return 0
}

csv_census() {   # <csv> <tokens> [graphs]
    local csv=$1 T=$2 G=${3:-353} b lo hi n fallback=0 out
    [ -s "$csv" ] || { echo "  CSV missing or empty: $csv"; return 1; }
    head -n 1 "$csv" | grep -q '^kind,name,t0_us,dur_us,a,b,c' || { echo "  CSVHDR BAD"; return 1; }
    b=$(awk -F, -v T="$T" '$1=="token"{n++; t[n]=$3+0} END{ if (n > T) printf "%.1f %.1f %d\n", t[n-T], t[n], n; else printf "NONE NONE %d\n", n }' "$csv")
    read -r lo hi n <<< "$b"
    if [ "$lo" = NONE ]; then
        fallback=1
        lo=$(awk -F, -v N=$((T * G)) '$1=="graph"{n++; t[n]=$3+0} END{ if (n > N) printf "%.1f\n", t[n-N]; else print "NONE" }' "$csv")
        hi=$(awk -F, '$1=="graph"{e=$3+$4} END{ printf "%.1f\n", e }' "$csv")
        [ "$lo" != NONE ] || { echo "  CSVWINDOW NONE: token rows=$n, graph rows < $((T * G))"; return 1; }
    fi
    echo "  CSV rows=$(wc -l < "$csv") bytes=$(stat -c %s "$csv") window_tokens=$T token_rows=$n lo=$lo hi=$hi$( [ "$fallback" = 1 ] && echo " (FALLBACK graph-row window)")"
    out=$(awk -v T="$T" -v lo="$lo" -v hi="$hi" -f "$AWKD/csv.awk" "$csv")
    printf '%s\n' "$out" | grep -v -E '^CSVOP |^CSVKIND ' | sed 's/^/  /'
    printf '%s\n' "$out" | grep '^CSVOP ' | sort -k2,2nr | head -12 | sed 's/^/  /'
    return 0
}

# ladder arm -> its one off spelling (empty for D arms).  The second word is
# the label ("COUPLED" / "INVALID-OK").
ladder_knob() {
    case "$1" in
        D0|D1|D2|D3) printf '\n' ;;
        A1)  printf '%s\n' 'GGML_GAUDI_Q4_XD_IN_PLANE=0' ;;
        A2)  printf '%s\n' 'GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0' ;;
        A3)  printf '%s\n' 'GGML_GAUDI_GEMV_BIAS_BLK128=0' ;;
        A4)  printf '%s\n' 'GGML_GAUDI_GEMV_BIAS=0' ;;
        A5)  printf '%s\n' 'GGML_GAUDI_GEMV_SP=0' ;;
        A6)  printf '%s\n' 'GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp' ;;
        A7)  printf '%s\n' 'GGML_GAUDI_RMS_NORM_SCALE=0' ;;
        A8)  printf '%s\n' 'GGML_GAUDI_RMS_NORM_SCALE_S=0' ;;
        A9)  printf '%s\n' 'GGML_GAUDI_D6=0' ;;
        A10) printf '%s\n' 'GGML_GAUDI_ADD_TAIL=0' ;;
        A11) printf '%s\n' 'GGML_GAUDI_ATTN=0' ;;
        A12) printf '%s\n' 'GGML_GAUDI_ATTN_D256=0' ;;
        A13) printf '%s\n' 'GGML_GAUDI_CLAIM_DELTA=0' ;;
        A14) printf '%s\n' 'GGML_GAUDI_HOST_BUFT=0' ;;
        A15) printf '%s\n' 'GGML_GAUDI_Q6_K=0' ;;
        A16) printf '%s\n' 'GGML_GAUDI_CPY_PACKED=0' ;;
        A17) printf '%s\n' 'GGML_GAUDI_L9=0' ;;
        A18) printf '%s\n' 'GGML_GAUDI_PASS_CACHE=' ;;
        A19) printf '%s\n' 'GGML_GAUDI_FA_KERNEL=ggml_flash_attn_ext_f32' ;;
        A20) printf '%s\n' 'GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32' ;;
        B1)  printf '%s\n' 'GGML_GAUDI_BATCH=0' ;;
        B2)  printf '%s\n' 'GGML_GAUDI_CS_SINGLE=0' ;;
        B3)  printf '%s\n' 'GGML_GAUDI_IMG_ARENA=0' ;;
        B4)  printf '%s\n' 'GGML_GAUDI_BATCH_WAR=0' ;;
        B5)  printf '%s\n' 'GGML_GAUDI_BATCH_RAWIN=0' ;;
        B6)  printf '%s\n' 'GGML_GAUDI_BATCH_PREVDEP=0' ;;
        B7)  printf '%s\n' 'GGML_GAUDI_BATCH_PIPE=0' ;;
        B8)  printf '%s\n' 'GGML_GAUDI_CROSS_GRAPH=0' ;;
        B9)  printf '%s\n' 'GGML_GAUDI_KERNEL_CACHE=0' ;;
        B10) printf '%s\n' 'GGML_GAUDI_PASS_CACHE_MULTI=0' ;;
        B11) printf '%s\n' 'GGML_GAUDI_PASS_CACHE_FILL=0' ;;
        B12) printf '%s\n' 'GGML_GAUDI_BATCH_PUB=signal' ;;
        B13) printf '%s\n' 'GGML_GAUDI_PUB_OP=0' ;;
        B14) printf '%s\n' 'GGML_GAUDI_MIN_ITEMS_PER_PART=0' ;;
        *)   return 1 ;;
    esac
}

ladder_label() {
    case "$1" in
        A6)  echo 'COUPLED: needs the blk128 plane (A1 is inside A6)' ;;
        B1)  echo 'COUPLED: pass cache off too' ;;
        B3)  echo 'COUPLED: pass cache off too' ;;
        B4|B5) echo 'off arm may be an invalid configuration' ;;
        *)   echo '' ;;
    esac
}

is_d_arm() { case "$1" in D0|D1|D2|D3) return 0 ;; *) return 1 ;; esac; }

# ===========================================================================
# dispatch
# ===========================================================================
CMD="${1:-}"
TREE="${2:-}"
ARMS="${3:-}"

case "$CMD" in
    account|ladder) ;;
    ""|help|-h|--help) usage; exit 2 ;;
    *) echo "$PFX: unknown subcommand '$CMD'" >&2; usage; exit 2 ;;
esac

[ -n "$TREE" ] || { echo "$PFX: need a build tree" >&2; usage; exit 2; }
[ -n "$ARMS" ] || { echo "$PFX: need an arm list (<= 2 x 27B loads per invocation)" >&2; usage; exit 2; }

# ---- arm list: validate, count, cap -------------------------------------
NLOADS=0
for _a in ${ARMS//,/ }; do
    NLOADS=$((NLOADS + 1))
    if [ "$CMD" = account ]; then
        case "$_a" in A0|A1|A2|A3|A4) ;; *) die "account: unknown arm '$_a' (A0 A1 A2 A3 A4)" ;; esac
    else
        ladder_knob "$_a" >/dev/null || die "ladder: unknown arm '$_a'"
    fi
done
[ "$NLOADS" -le 2 ] || die "$NLOADS arms = $NLOADS x 27B loads in ONE container; the host has 14 GB RAM (<= 2 per invocation). Split the list."

# ---- tree gate (container + build tree) --------------------------------
[ -d "$TREE" ] || die "no such build tree: $TREE"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt (is this a build tree?)"
[ -x ./llama-bench ] || die "$TREE_ABS/llama-bench missing or not executable"
[ -f "$M27" ] || die "$TREE_ABS/$M27 missing"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
REVFILE="$(head -n 1 build_rev.txt 2>/dev/null)"

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT" || exit 1
export LD_LIBRARY_PATH="$TREE_ABS:${LD_LIBRARY_PATH:-}"
unset GGML_GAUDI_KERNEL_PATH 2>/dev/null || true
BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE_ABS/kernels" GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1)

PROF=$( [ "$(kbstr GGML_GAUDI_PERF_LOGGER)" -ge 1 ] && echo 1 || echo 0 )
if [ "$CMD" = account ]; then
    case "$ARMS" in
        *A0*|*A1*|*A2*) [ "$PROF" = 1 ] || die "A0-A2 are profiling arms but $TREE_ABS is not a profiling build (0 GGML_GAUDI_PERF_LOGGER strings in libggml-gaudi.so)" ;;
    esac
    case "$ARMS" in
        *A3*|*A4*) [ "$PROF" = 0 ] || die "A3/A4 are release timing arms but $TREE_ABS is a PROFILING build -- never mix the product token with the profiling artefact; use /mnt/build_gaudi" ;;
    esac
    SUMLOG="$OUT/${PFX}_account_summary.$REV.log"
else
    [ "$PROF" = 0 ] || die "ladder arms time the RELEASE build, but $TREE_ABS is a PROFILING build -- use /mnt/build_gaudi"
    SUMLOG="$OUT/${PFX}_ladder_summary.$REV.log"
fi

say() { echo "$@" | tee -a "$SUMLOG"; }
emit_header() {   # <log>  -- every arm log carries the rev and the build stamp
    {
        echo
        echo "[h1251] tree=$TREE_ABS revfile=\"$REVFILE\" rev=$REV"
        echo "[h1251] build_stamp=\"$(grep -a -m1 '^build: ' "$1")\""
    } >> "$1"
}

say "== $PFX $CMD $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV (build_rev.txt) container=$(hostname) arms=$ARMS =="
say "  build type: $([ "$PROF" = 1 ] && echo 'PROFILING (GGML_GAUDI_PROFILING)' || echo 'release')"
say "  harness env (not an arm diff): KERNEL_PATH=$TREE_ABS/kernels REQUIRE_LUTS=1 LAUNCH=hlthunk PASS_CACHE=1 (compose default ${GGML_GAUDI_PASS_CACHE-1})"
say "  inherited GGML_GAUDI_* removed: $(echo "${UNSET_ARGS[@]}" | tr ' ' '\n' | grep -c '^-u$' || true)"
say "  binaries: llama-bench=$(md5of ./llama-bench) llama-cli=$(md5of ./llama-cli) libggml-gaudi.so=$(md5of ./libggml-gaudi.so)"
say "  model $M27 $(stat -c %s "$M27") B"
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    say "  LUT $TREE_ABS/kernels/$_f $(stat -c %s "$TREE_ABS/kernels/$_f" 2>/dev/null || echo MISSING) B md5=$(md5of "$TREE_ABS/kernels/$_f")"
done
lut_gate "$TREE_ABS" || { say "!! LUT gate failed -- no model load"; exit 1; }
say "  env at entry: $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-700)"

N=0; FAULTS=0; GATE_BAD=0

# ===========================================================================
# account (item 1)
# ===========================================================================
last_default_tg() {
    [ -s "$SUMLOG" ] || return 1
    grep -a '^ARM D[0-9] ' "$SUMLOG" | tail -1 | sed -n 's/.* tg64=\([0-9][0-9.]*\).*/\1/p'
}

account_arm() {
    local a=$1 KIND=bench WPC=0 LOG CSV='' DESC='' rc=-1 tg64 census pcf build npc nfin
    case "$a" in
        A0) LOG="$OUT/${PFX}_prof_cacheoff.$REV.log"; CSV="$OUT/${PFX}_prof_cacheoff.$REV.csv"; EXTRA=(GGML_GAUDI_PROFILE="$CSV" GGML_GAUDI_PASS_CACHE=0); WPC=0; DESC='profile PASS_CACHE=0 (attribution)' ;;
        A1) LOG="$OUT/${PFX}_prof_cacheon.$REV.log";  CSV="$OUT/${PFX}_prof_cacheon.$REV.csv";  EXTRA=(GGML_GAUDI_PROFILE="$CSV" GGML_GAUDI_PASS_CACHE=1); WPC=1; DESC='profile PASS_CACHE=1 (product)' ;;
        A2) LOG="$OUT/${PFX}_trace.$REV.log"; KIND=cli; EXTRA=(GGML_GAUDI_PASS_CACHE=0 GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1); WPC=0; DESC='trace PASS_CACHE=0 Q8_TRACE=1 OP_TRACE=1 (ordinal pairing)' ;;
        A3) LOG="$OUT/${PFX}_timing_cacheon.$REV.log";  EXTRA=(GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_PASS_CACHE=1); WPC=1; DESC='launch timing PASS_CACHE=1 (h878 host bill)' ;;
        A4) LOG="$OUT/${PFX}_timing_cacheoff.$REV.log"; EXTRA=(GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_PASS_CACHE=0); WPC=0; DESC='launch timing PASS_CACHE=0' ;;
    esac
    N=$((N + 1))
    rm -f "$LOG"; [ -n "$CSV" ] && rm -f "$CSV"
    merge_env
    say "-- account $a: $DESC --"
    say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} $([ "$KIND" = cli ] && echo ./llama-cli || echo ./llama-bench)"
    if [ "$KIND" = cli ]; then
        run_cmd "$LOG" ./llama-cli -m "$M27" -c 512 -p "$CLI_PROMPT" -n 8 --ignore-eos -ngl 99 --temp 0 -st -v
    else
        run_cmd "$LOG" ./llama-bench -m "$M27" $ACCOUNT_BENCH_ARGS
    fi
    rc=$?
    emit_header "$LOG"
    say "  RUN rc=$rc log=$(basename "$LOG")"
    if ! attest "$LOG"; then FAULTS=$((FAULTS + 1)); fi
    if ! fault_gate "$LOG"; then FAULTS=$((FAULTS + 1)); fi
    npc=$(grep -a -c '\[gaudi-pass-cache\]' "$LOG"); nfin=$(grep -a -c 'L10 pass cache FINAL' "$LOG")
    say "  REGIME pass-cache: lines=$npc FINAL=$nfin $(last_line "$LOG" 'L10 pass cache FINAL' | cut -c1-160)"
    case "$WPC" in
        1) [ "$nfin" -ge 1 ] || { say "  !! pass cache was requested ON but no FINAL line"; GATE_BAD=1; } ;;
        0) { [ "$npc" -eq 0 ] && [ "$nfin" -eq 0 ]; } || { say "  !! pass cache was requested OFF but cache lines exist"; GATE_BAD=1; } ;;
    esac
    gather_arm_fields "$LOG"
    if [ "$KIND" = bench ]; then
        [ -n "$tg64" ] && say "  tg64=$tg64" || say "  tg64=NONE"
        [ -n "$CSV" ] && { csv_census "$CSV" 6 || FAULTS=$((FAULTS + 1)); }
        case "$a" in A3|A4) say "  TIMING lines=$(grep -a -c '\[gaudi-timing\]' "$LOG") (read the LAST census block: the summary prints twice, the first is zeros)" ;; esac
    else
        say "  OP_TRACE [gaudi-op] lines=$(grep -a -c '^\[gaudi-op\]' "$LOG") dispatch lines=$(grep -a -c 'launching gemv' "$LOG") launch-trace lines=$(grep -a -c 'launch trace:' "$LOG")"
        trace_census "$LOG" 3 || GATE_BAD=1
    fi
    say "ARM $a acct rev=$REV envdiff=\"$(env_diff_of "$a")\" tg64=${tg64:-NONE} census=\"${census:-(none)}\" pcfinal=\"${pcf:-(none)}\" build=\"${build:-(none)}\" rc=$rc"
    if [ "$FAULTS" -gt 0 ]; then
        say "[$PFX $CMD $ARMS] STOPPED arm=$a faults=$FAULTS"
        exit 3
    fi
}

# shared field extraction into tg64 / census / pcf / build (globals)
gather_arm_fields() {
    local log=$1
    tg64="$(tg64_of "$log")"
    census="$(last_line "$log" 'L10 census:' | sed 's/.*--- L10 census: //; s/ ---//')"
    pcf="$(last_line "$log" 'L10 pass cache FINAL' | sed 's/.*--- L10 pass cache FINAL: //; s/ ---//')"
    build="$(grep -a -m1 '^build: ' "$log")"
}

env_diff_of() {   # <arm>  -- the exact one-knob diff vs the D0 baseline
    if [ "$CMD" = ladder ]; then   # A1..A4 are ladder arms here, NOT account arms
        case "$1" in
            D0|D1|D2|D3) echo '(none; PASS_CACHE=1 compose default)' ;;
            A18) echo 'GGML_GAUDI_PASS_CACHE=<empty> (1 -> off)' ;;
            *) echo "+$(ladder_knob "$1")" ;;
        esac
        return 0
    fi
    case "$1" in
        A0) echo 'GGML_GAUDI_PROFILE=<csv> +GGML_GAUDI_PASS_CACHE=0' ;;
        A1) echo 'GGML_GAUDI_PROFILE=<csv> +GGML_GAUDI_PASS_CACHE=1' ;;
        A2) echo '+GGML_GAUDI_PASS_CACHE=0 +GGML_GAUDI_Q8_TRACE=1 +GGML_GAUDI_OP_TRACE=1' ;;
        A3) echo '+GGML_GAUDI_LAUNCH_TIMING=1 +GGML_GAUDI_PASS_CACHE=1' ;;
        A4) echo '+GGML_GAUDI_LAUNCH_TIMING=1 +GGML_GAUDI_PASS_CACHE=0' ;;
        *) echo '(unknown)' ;;
    esac
}

# ===========================================================================
# ladder (item 2)
# ===========================================================================
ladder_arm() {
    local a=$1 knob desc log rc tg64 census pcf build tgn lastd delta label notes
    knob="$(ladder_knob "$a")"; label="$(ladder_label "$a")"
    notes=''; [ -n "$label" ] && notes=" note=\"$label\""
    if is_d_arm "$a"; then EXTRA=(); desc='flagless default (D)'; else EXTRA=("$knob"); desc="off: $knob"; fi
    log="$OUT/${PFX}_lad_$a.$REV.log"
    N=$((N + 1)); rm -f "$log"
    merge_env
    say "-- ladder $a: $desc${label:+  [$label]} --"
    say "  CMD: env -u(all GGML_GAUDI_*) ${RUN_ENV[*]} ./llama-bench -m $M27 $LADDER_BENCH_ARGS"
    run_cmd "$log" ./llama-bench -m "$M27" $LADDER_BENCH_ARGS
    rc=$?
    emit_header "$log"
    gather_arm_fields "$log"
    say "  RUN rc=$rc log=$(basename "$log") tg64=${tg64:-NONE}"
    if ! attest "$log"; then FAULTS=$((FAULTS + 1)); fi
    if ! fault_gate "$log"; then FAULTS=$((FAULTS + 1)); fi
    say "  CENSUS ${census:-(none)}"
    say "  PCFINAL ${pcf:-(none)}"
    say "  BUILD ${build:-(none)}"

    # A fault or MOCK stops the block before any invalid-configuration excuse.
    if [ "$FAULTS" -gt 0 ]; then
        say "ARM $a ladder rev=$REV envdiff=\"$(env_diff_of "$a")\" tg64=${tg64:-NONE} census=\"${census:-(none)}\" pcfinal=\"${pcf:-(none)}\" build=\"${build:-(none)}\" rc=$rc RESULT=fault$notes"
        say "[$PFX $CMD $ARMS] STOPPED arm=$a faults=$FAULTS"
        exit 3
    fi

    # A no-timing-row arm is an invalid CONFIGURATION, not a device fault, when it
    # is a known off-arm (B4/B5) or a host-side ggml_abort (e.g. A14 HOST_BUFT=0:
    # SET_ROWS not runnable in GAUDI0) -- record and go on. A device fault string
    # or MOCK still stops (fault_gate ran first).
    if [ -z "$tg64" ] && { [ "$a" = B4 ] || [ "$a" = B5 ] ||
        grep -aqE 'ggml_abort|cannot run the operation|pre-allocated tensor' "$LOG"; }; then
        say "ARM $a ladder rev=$REV envdiff=\"$(env_diff_of "$a")\" tg64=NONE census=\"${census:-(none)}\" pcfinal=\"${pcf:-(none)}\" build=\"${build:-(none)}\" rc=$rc RESULT=not-a-valid-configuration$notes"
        say "  NOTE $a: no timing row (rc=$rc) -- recorded as NOT A VALID CONFIGURATION (host abort or BATCH_WAR/BATCH_RAWIN off arm), continuing"
        return 0
    fi
    if [ -z "$tg64" ]; then
        say "ARM $a ladder rev=$REV envdiff=\"$(env_diff_of "$a")\" tg64=NONE census=\"${census:-(none)}\" pcfinal=\"${pcf:-(none)}\" build=\"${build:-(none)}\" rc=$rc RESULT=no-timing-row$notes"
        say "!! $a produced no tg64 row (rc=$rc) -- stopping this block"
        say "[$PFX $CMD $ARMS] STOPPED arm=$a faults=$((FAULTS + 1))"
        FAULTS=$((FAULTS + 1)); exit 3
    fi

    # vs the last bracketing default already recorded (best effort; item 3 owns the formal delta)
    lastd="$(last_default_tg)"
    delta=NONE
    if [ -n "$lastd" ]; then
        delta="$(awk -v o="$(tg_num "$tg64")" -v d="$lastd" 'BEGIN { if (d+0 > 0) printf "%+.2f%%", (o-d)/d*100; else print "NONE" }')"
    fi

    say "ARM $a ladder rev=$REV envdiff=\"$(env_diff_of "$a")\" tg64=$tg64 vs_last_default=$delta census=\"${census:-(none)}\" pcfinal=\"${pcf:-(none)}\" build=\"${build:-(none)}\" rc=$rc$notes"

    # bracketing-default band (D arms): 17.63 +/- 0.7 %
    if is_d_arm "$a"; then
        tgn="$(tg_num "$tg64")"
        if in_band "$tgn"; then
            say "  DEFAULT BAND ok: tg64=$tgn within $BASELINE +/- $TOL_PCT %"
        else
            say "ARM $a ladder rev=$REV envdiff=\"(none)\" tg64=$tg64 RESULT=default-out-of-band"
            say "!! bracketing default $a tg64=$tgn outside $BASELINE +/- $TOL_PCT % -- STOP and RE-ATTEST (hl-smi numeric, no foreign container)"
            say "[$PFX $CMD $ARMS] STOPPED arm=$a gate_bad=1"
            exit 4
        fi
    fi

    if [ "$FAULTS" -gt 0 ]; then
        say "[$PFX $CMD $ARMS] STOPPED arm=$a faults=$FAULTS"
        exit 3
    fi
}

# ===========================================================================
# run
# ===========================================================================
say "== PRE gates passed; arms: $ARMS (<= 2 loads) =="
for _a in ${ARMS//,/ }; do
    if [ "$CMD" = account ]; then account_arm "$_a"; else ladder_arm "$_a"; fi
done

say "[$PFX $CMD $ARMS] DONE arms=$N faults=$FAULTS gate_bad=$GATE_BAD"
[ "$FAULTS" = 0 ] && [ "$GATE_BAD" = 0 ] && exit 0
exit 3
