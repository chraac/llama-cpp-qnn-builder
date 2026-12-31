#!/bin/bash
# h1494_merge_arm.sh -- h1486b resident-CB A-cast pass-fusion rung driver.
#
# Runs INSIDE the device container with cwd /mnt/build_gaudi (the synced
# build_gaudi_h1486ps tree). Cards-only for the actual measurements; this file
# is staged by the launcher, never executed from the dev box.
#
# usage: bash ./h1494_merge_arm.sh <verify|timed>
#   verify  chain_res + chain_merged_res on GAUDI_PROF_VERIFY_N/K = shape:
#           3 fresh processes at n_tok=2 and 1 fresh process at n_tok=512 per
#           shape (shapes 6144x5120, 17408x5120, 5120x17408), runs=1 warmup=0.
#           Gate per log: rc=0, [PROF PASS] cells=1 refused=0, and
#             check=chain_res        result=PASS mismatches=0 outside_bad=0 nans=0
#             check=chain_merged_res result=PASS mismatches=0 outside_bad=0
#                                    hbm_bitdiff=0 chain_bitdiff=0 nans=0
#           plus [PROF RES] resident_enabled=1 resident_path_calls>0
#           resident_hits_est>0 for both arms. Any miss prints MERGE_VERIFY_FAIL.
#   timed   shapes 6144x5120, 17408x5120; n_tok 2,4,8,32; 3 interleaved passes
#           of GAUDI_PROF_ARMS=chain_res,chain_merged_res (pass 2 reversed),
#           runs=20 warmup=5 NOVERIFY=1. Same-session TPC Q8 reference
#           (GGML_GAUDI_Q8_KXN=0, test-backend-ops perf case-file style copied
#           from h1491_grid_arm.sh) at n=2,4,8 on both shapes, 3 passes.
#           Logs: ${H1494_OUT:-/mnt/run_logs/gaudi/h1494merge}/<tag>.log
#           Rows: $OUT/rows.tsv + per-run $OUT/<tag>.summary.tsv
#           Ends with [H1494 SUMMARY] table (medians, pass spread, comparisons)
#           and the FAULT_LINES count (Compute error|MOCK launcher|[PROF FAIL]|page/device fault).
#
# Strict env: every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first; the
# regime sets GGML_GAUDI_BATCH=1, GGML_GAUDI_BATCH_WAIT=words,
# GAUDI_SUBMIT=legacy; GGML_GAUDI_Q8_KXN and GGML_GAUDI_SCAL_PASS_QUEUE are
# explicitly unset (depth-1 default; the TPC reference sets Q8_KXN=0 per run).
# Pass cache and GGML_GAUDI_MME_CB_RESIDENT stay at their defaults (ON).
#
# Exit: 0 clean, 1 verify gate FAIL / run failure / faults, 2 bad usage.
set -u

MODE="${1:?usage: h1494_merge_arm.sh <verify|timed>}"
case "$MODE" in
    verify | timed) ;;
    *)
        echo "h1494_merge_arm: unknown mode '$MODE' (verify|timed)" >&2
        exit 2
        ;;
esac

TREE="${H1494_TREE:-/mnt/build_gaudi}"
OUT="${H1494_OUT:-/mnt/run_logs/gaudi/h1494merge}"
mkdir -p "$OUT" || exit 1
cd "$TREE" || exit 1

# clear every inherited backend knob
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_BATCH=1"
    "GGML_GAUDI_BATCH_WAIT=words"
    "GAUDI_SUBMIT=legacy"
)
# explicitly absent from every run (env -u); TPC ref sets Q8_KXN=0 per run
CLEAR=(-u GGML_GAUDI_Q8_KXN -u GGML_GAUDI_Q4_KXN_STRIP_ROWS -u GGML_GAUDI_SCAL_PASS_QUEUE)

FAULT_RE='Compute error|MOCK launcher|\[PROF FAIL\]|page fault|device fault'
PERF_ROW_RE='^[[:space:]]+MUL_MAT\(type=f32,ne=\[[0-9]+,[0-9]+,1,1\].*: +[0-9]+ runs - +[0-9.]+ us/run'
TOTAL_FAULTS=0
RUNS=0

knobs_dump() {
    echo "=== [gaudi-knobs] $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE mode=$MODE out=$OUT ==="
    local e
    for e in "${BASE[@]}"; do
        echo "[gaudi-knobs] $e"
    done
    echo "[gaudi-knobs] UNSET GGML_GAUDI_Q8_KXN=1 (rung) GGML_GAUDI_Q4_KXN_STRIP_ROWS=1 GGML_GAUDI_SCAL_PASS_QUEUE=1"
    # NB: avoid the literal word "DEFAULT" in logs: FAULT_RE matches uppercase
    # FAULT as a substring and "DEFAULT" contains it.
    echo "[gaudi-knobs] knob_defaults_untouched: GGML_GAUDI_MME_CB_RESIDENT=<unset=ON> GGML_GAUDI_PASS_CACHE=<unset=ON>"
    md5sum "$TREE/gaudi-bringup" "$TREE/libggml-gaudi.so" \
        "$TREE/kernels/dequant_q8_0_f16_gaudi2.o" "$TREE/libscal.so" "$TREE/libhl_logger.so" \
        "$TREE/kernels/tpc_func_lut.bin" "$TREE/kernels/tpc_func_lut32.bin" 2>&1
}

count_faults() { # count_faults <log>
    local n
    n=$(grep -acE "$FAULT_RE" "$1" 2>/dev/null || true)
    echo "${n:-0}"
}

check_verify_log() { # check_verify_log <log> <tag>; returns 0 only if every gate holds
    local LOG="$1" TAG="$2" ok=0
    if ! grep -aqE '\[PROF PASS\] cells=1 refused=0' "$LOG"; then
        echo "MERGE_VERIFY_FAIL $TAG [PROF PASS] cells=1 refused=0 missing"
        ok=1
    fi
    if ! grep -aqE '\[PROF VERIFY\] .*check=chain_res result=PASS .*mismatches=0 outside_bad=0 nans=0' "$LOG"; then
        echo "MERGE_VERIFY_FAIL $TAG chain_res verify PASS line missing or mismatched"
        ok=1
    fi
    if ! grep -aqE '\[PROF VERIFY\] .*check=chain_merged_res result=PASS .*mismatches=0 outside_bad=0 hbm_bitdiff=0 hbm_mismatches=0 chain_bitdiff=0 chain_mismatches=0 nans=0' "$LOG"; then
        echo "MERGE_VERIFY_FAIL $TAG chain_merged_res verify PASS line missing or mismatched (chain_bitdiff=0 required)"
        ok=1
    fi
    local arm
    for arm in chain_res chain_merged_res; do
        if ! grep -aqE "\[PROF RES\] mode=$arm .*resident_enabled=1 .*resident_path_calls=[1-9][0-9]* .*resident_hits_est=[1-9][0-9]*" "$LOG"; then
            echo "MERGE_VERIFY_FAIL $TAG $arm resident path/hits not proven ([PROF RES])"
            ok=1
        fi
    done
    return "$ok"
}

if [ "$MODE" = verify ]; then
    SHAPES=("6144:5120" "17408:5120" "5120:17408")
    FAIL=0
    for spec in "${SHAPES[@]}"; do
        ROWS="${spec%%:*}"
        K="${spec##*:}"
        for NT in 2 512; do
            for P in 1 2 3; do
                if [ "$NT" = 512 ] && [ "$P" != 1 ]; then
                    continue
                fi
                TAG="verify_p${P}_${ROWS}x${K}_n${NT}"
                LOG="$OUT/${TAG}.log"
                {
                    echo "=== h1494 verify tag=$TAG $(date -u +%FT%TZ) ==="
                    echo "cmd: ./gaudi-bringup q8_strip_profile (GAUDI_PROF_ARMS=chain_res,chain_merged_res)"
                } > "$LOG"
                knobs_dump >> "$LOG" 2>&1
                timeout 1200 env "${CLEAR[@]}" "${BASE[@]}" \
                    GAUDI_PROF_ARMS=chain_res,chain_merged_res \
                    GAUDI_PROF_N="$ROWS" GAUDI_PROF_K="$K" \
                    GAUDI_PROF_NTOK="$NT" GAUDI_PROF_VERIFY_NTOK="$NT" \
                    GAUDI_PROF_VERIFY_N="$ROWS" GAUDI_PROF_VERIFY_K="$K" \
                    GAUDI_PROF_RUNS=1 GAUDI_PROF_WARMUP=0 \
                    ./gaudi-bringup q8_strip_profile >> "$LOG" 2>&1
                rc=$?
                echo "--- END $TAG rc=$rc ---" >> "$LOG"
                RUNS=$((RUNS + 1))
                f=$(count_faults "$LOG")
                TOTAL_FAULTS=$((TOTAL_FAULTS + f))
                echo "VERIFY_RUN tag=$TAG rc=$rc faults=$f log=$LOG"
                if [ "$rc" != 0 ]; then
                    echo "MERGE_VERIFY_FAIL $TAG rc=$rc"
                    FAIL=$((FAIL + 1))
                    continue
                fi
                if ! check_verify_log "$LOG" "$TAG"; then
                    FAIL=$((FAIL + 1))
                fi
            done
        done
    done
    echo "[H1494 SUMMARY] mode=verify runs=$RUNS verify_fail=$FAIL FAULT_LINES=$TOTAL_FAULTS out=$OUT"
    if [ "$FAIL" = 0 ] && [ "$TOTAL_FAULTS" = 0 ]; then
        echo "MERGE_VERIFY_PASS"
        exit 0
    fi
    echo "MERGE_VERIFY_FAILED"
    exit 1
fi

# ------------------------------------------------------------------ timed
SHAPES=("6144:5120" "17408:5120")
NT_ALL="2,4,8,32"
NT_TPC=(2 4 8)
CASEDIR="$OUT/cases"
ROWS_TSV="$OUT/rows.tsv"
: > "$ROWS_TSV"
mkdir -p "$CASEDIR" || exit 1

# Case line generator copied verbatim from docker-gaudi/h1491_grid_arm.sh:55-63
# (op=28 MUL_MAT, out f32, src0 Q8_0, src1 f32; byte-equal to the h1476/h1491
# case lines that the TPC reference arm ran).
gen_line() { # gen_line <rows> <k> <n>
    local ROWS="$1" K="$2" N="$3"
    local B1=$(( (K / 32) * 34 ))
    local B2=$(( ROWS * B1 ))
    local A1=$(( 4 * K ))
    local A2=$(( 4 * K * N ))
    printf '28 0 %s %s 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 8 %s %s 1 1 34 %s %s %s 0 %s %s 1 1 4 %s %s %s -\n' \
        "$ROWS" "$N" "$K" "$ROWS" "$B1" "$B2" "$B2" "$K" "$N" "$A1" "$A2" "$A2"
}
for spec in "${SHAPES[@]}"; do
    ROWS="${spec%%:*}"
    K="${spec##*:}"
    CF="$CASEDIR/${ROWS}x${K}_tpc.txt"
    : > "$CF"
    for N in "${NT_TPC[@]}"; do
        gen_line "$ROWS" "$K" "$N" >> "$CF"
    done
done

BAD=0

run_rung() { # run_rung <pass> <rows> <k>
    local P="$1" ROWS="$2" K="$3"
    local SHAPE="${ROWS}x${K}"
    local TAG="p${P}_${SHAPE}"
    local LOG="$OUT/${TAG}.log"
    local ARMS="chain_res,chain_merged_res"
    if [ "$P" = 2 ]; then
        ARMS="chain_merged_res,chain_res"
    fi
    {
        echo "=== h1494 timed pass=$P shape=$SHAPE arms=$ARMS $(date -u +%FT%TZ) ==="
        echo "cmd: ./gaudi-bringup q8_strip_profile (GAUDI_PROF_ARMS=$ARMS)"
    } > "$LOG"
    knobs_dump >> "$LOG" 2>&1
    timeout 1200 env "${CLEAR[@]}" "${BASE[@]}" \
        GAUDI_PROF_ARMS="$ARMS" GAUDI_PROF_N="$ROWS" GAUDI_PROF_K="$K" \
        GAUDI_PROF_NTOK="$NT_ALL" GAUDI_PROF_RUNS=20 GAUDI_PROF_WARMUP=5 GAUDI_PROF_NOVERIFY=1 \
        ./gaudi-bringup q8_strip_profile >> "$LOG" 2>&1
    local rc=$?
    echo "--- END $TAG rc=$rc ---" >> "$LOG"
    RUNS=$((RUNS + 1))
    local f
    f=$(count_faults "$LOG")
    TOTAL_FAULTS=$((TOTAL_FAULTS + f))
    grep -aE '^\[PROF TIME\] .*arm=(chain_res|chain_merged_res) ' "$LOG" \
        | sed -E 's/^\[PROF TIME\] shape=([^ ]+) N=[0-9]+ K=[0-9]+ n_tok=([0-9]+) arm=([a-z_]+) median=([0-9.]+) min=([0-9.]+) max=([0-9.]+).*/\1\t\3\t\2\t\4\t\5\t\6/' \
        | awk -v p="$P" -F'\t' '{printf "RUNG\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", p, $1, $2, $3, $4, $5, $6}' \
        >> "$ROWS_TSV"
    grep -aE '^\[PROF TIME\] .*arm=(chain_res|chain_merged_res) ' "$LOG" \
        | sed -E 's/^\[PROF TIME\] shape=([^ ]+) N=[0-9]+ K=[0-9]+ n_tok=([0-9]+) arm=([a-z_]+) median=([0-9.]+) min=([0-9.]+) max=([0-9.]+).*/\1\t\3\t\2\t\4\t\5\t\6/' \
        > "$OUT/${TAG}.summary.tsv"
    local nrows
    nrows=$(grep -acE '^\[PROF TIME\] .*arm=(chain_res|chain_merged_res) ' "$LOG")
    echo "TIMED_RUN pass=$P shape=$SHAPE rc=$rc rows=$nrows faults=$f log=$LOG"
    if [ "$rc" != 0 ] || [ "$nrows" != 8 ]; then
        echo "MERGE_TIMED_WARN pass=$P shape=$SHAPE rc=$rc rows=$nrows (want 8)"
        BAD=$((BAD + 1))
    fi
    local arm
    for arm in chain_res chain_merged_res; do
        if ! grep -aqE "\[PROF RES\] mode=$arm .*resident_enabled=1 .*resident_path_calls=[1-9][0-9]* .*resident_hits_est=[1-9][0-9]*" "$LOG"; then
            echo "MERGE_RESIDENT_WARN pass=$P shape=$SHAPE arm=$arm [PROF RES] resident hits not proven"
            BAD=$((BAD + 1))
        fi
    done
}

run_tpc() { # run_tpc <pass> <rows> <k>
    local P="$1" ROWS="$2" K="$3"
    local SHAPE="${ROWS}x${K}"
    local TAG="tpc_p${P}_${SHAPE}_n2-4-8"
    local LOG="$OUT/${TAG}.log"
    local CF="$CASEDIR/${SHAPE}_tpc.txt"
    {
        echo "=== h1494 tpc ref pass=$P shape=$SHAPE $(date -u +%FT%TZ) ==="
        echo "case_file: $CF"
        echo "cmd: ./test-backend-ops perf -b GAUDI0 --test-file $CF (GGML_GAUDI_Q8_KXN=0)"
    } > "$LOG"
    knobs_dump >> "$LOG" 2>&1
    timeout 600 env "${CLEAR[@]}" "${BASE[@]}" GGML_GAUDI_Q8_KXN=0 \
        ./test-backend-ops perf -b GAUDI0 --test-file "$CF" </dev/null >> "$LOG" 2>&1
    local rc=$?
    echo "--- END $TAG rc=$rc ---" >> "$LOG"
    RUNS=$((RUNS + 1))
    local f
    f=$(count_faults "$LOG")
    TOTAL_FAULTS=$((TOTAL_FAULTS + f))
    local perf_rows
    perf_rows=$(grep -aE "$PERF_ROW_RE" "$LOG" \
        | sed -E 's/^[[:space:]]+MUL_MAT\(type=f32,ne=\[[0-9]+,([0-9]+),1,1\].*: +([0-9]+) runs - +([0-9.]+) us\/run.*/\1 \3/')
    local nrows
    nrows=$(printf '%s\n' "$perf_rows" | grep -c . || true)
    echo "TPC_RUN pass=$P shape=$SHAPE rc=$rc rows=$nrows faults=$f log=$LOG"
    : > "$OUT/${TAG}.summary.tsv"
    while read -r N US; do
        [ -n "$N" ] || continue
        printf 'TPC\t%s\t%s\t%s\ttpc\t%s\t\t\n' "$P" "$SHAPE" "$N" "$US" >> "$ROWS_TSV"
        printf '%s\t%s\n' "$N" "$US" >> "$OUT/${TAG}.summary.tsv"
    done <<EOF
$perf_rows
EOF
    if [ "$rc" != 0 ] || [ "$nrows" != 3 ]; then
        echo "MERGE_TPC_WARN pass=$P shape=$SHAPE rc=$rc rows=$nrows (want 3)"
        BAD=$((BAD + 1))
    fi
}

for P in 1 2 3; do
    if [ "$P" = 2 ]; then
        for ((_i = ${#SHAPES[@]} - 1; _i >= 0; _i--)); do
            spec="${SHAPES[$_i]}"
            run_rung "$P" "${spec%%:*}" "${spec##*:}"
        done
        for ((_i = ${#SHAPES[@]} - 1; _i >= 0; _i--)); do
            spec="${SHAPES[$_i]}"
            run_tpc "$P" "${spec%%:*}" "${spec##*:}"
        done
    else
        for spec in "${SHAPES[@]}"; do
            run_rung "$P" "${spec%%:*}" "${spec##*:}"
        done
        for spec in "${SHAPES[@]}"; do
            run_tpc "$P" "${spec%%:*}" "${spec##*:}"
        done
    fi
done

# [H1494 SUMMARY]: per (shape, n_tok): medians per arm, pass spread, comparisons
awk -F'\t' '
function med(a, b, c,    n, arr, i, j, t) {
    n = 0
    if (a != "") arr[++n] = a + 0
    if (b != "") arr[++n] = b + 0
    if (c != "") arr[++n] = c + 0
    for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (arr[j] < arr[i]) { t = arr[i]; arr[i] = arr[j]; arr[j] = t }
    if (n == 0) return ""
    if (n % 2 == 1) return arr[(n + 1) / 2]
    return (arr[n / 2] + arr[n / 2 + 1]) / 2
}
function mn(a, b, c,    m, v) { m = ""; if (a != "") m = a + 0; if (b != "" && (m == "" || b + 0 < m)) m = b + 0; if (c != "" && (m == "" || c + 0 < m)) m = c + 0; return m }
function mx(a, b, c,    m, v) { m = ""; if (a != "") m = a + 0; if (b != "" && (m == "" || b + 0 > m)) m = b + 0; if (c != "" && (m == "" || c + 0 > m)) m = c + 0; return m }
function pct(a, b) { if (a == "" || b == "" || b + 0 == 0) return "n/a"; return sprintf("%+.2f", (a + 0 - b + 0) / (b + 0) * 100.0) }
{
    shape = $3; arm = $4; ntok = $5; p = $2; us = $6
    key = shape "\t" arm "\t" ntok
    if (!(key in seen)) { seen[key] = 1; keys[++nk] = key }
    d[key, p] = us
}
END {
    for (i = 1; i <= nk; i++) {
        split(keys[i], kk, "\t")
        sh = kk[1]; ar = kk[2]; nt = kk[3]
        m = med(d[keys[i], 1], d[keys[i], 2], d[keys[i], 3])
        lo = mn(d[keys[i], 1], d[keys[i], 2], d[keys[i], 3])
        hi = mx(d[keys[i], 1], d[keys[i], 2], d[keys[i], 3])
        spread = (m != "" && m + 0 > 0) ? sprintf("%.2f", (hi - lo) / (m + 0) * 100.0) : "n/a"
        medv[sh, ar, nt] = m
        sprv[sh, ar, nt] = spread
        printf "[H1494 SUMMARY] shape=%s ntok=%s arm=%s p1=%s p2=%s p3=%s median_us=%s spread_pct=%s\n", \
            sh, nt, ar, (d[keys[i], 1] == "" ? "-" : d[keys[i], 1]), (d[keys[i], 2] == "" ? "-" : d[keys[i], 2]), \
            (d[keys[i], 3] == "" ? "-" : d[keys[i], 3]), (m == "" ? "-" : sprintf("%.3f", m)), spread
    }
    nshapes = 2
    split("6144x5120 17408x5120", shs, " ")
    split("2 4 8 32", nts, " ")
    for (s = 1; s <= nshapes; s++) {
        sh = shs[s]
        for (t = 1; t <= 4; t++) {
            nt = nts[t]
            r = medv[sh, "chain_res", nt]; g = medv[sh, "chain_merged_res", nt]; c = medv[sh, "tpc", nt]
            printf "[H1494 SUMMARY] shape=%s ntok=%s chain_res_us=%s merged_us=%s tpc_us=%s merged_vs_res_pct=%s merged_vs_tpc_pct=%s res_vs_tpc_pct=%s res_spread=%s merged_spread=%s tpc_spread=%s\n", \
                sh, nt, (r == "" ? "-" : sprintf("%.3f", r)), (g == "" ? "-" : sprintf("%.3f", g)), \
                (c == "" ? "-" : sprintf("%.3f", c)), pct(g, r), pct(g, c), pct(r, c), \
                (sprv[sh, "chain_res", nt] == "" ? "-" : sprv[sh, "chain_res", nt]), \
                (sprv[sh, "chain_merged_res", nt] == "" ? "-" : sprv[sh, "chain_merged_res", nt]), \
                (sprv[sh, "tpc", nt] == "" ? "-" : sprv[sh, "tpc", nt])
        }
    }
}
' "$ROWS_TSV"

echo "[H1494 SUMMARY] mode=timed runs=$RUNS bad=$BAD FAULT_LINES=$TOTAL_FAULTS out=$OUT rows=$ROWS_TSV"
if [ "$TOTAL_FAULTS" = 0 ] && [ "$BAD" = 0 ]; then
    echo "[H1494 SUMMARY] DONE clean"
    exit 0
fi
echo "[H1494 SUMMARY] DONE with problems (bad=$BAD faults=$TOTAL_FAULTS)"
exit 1
