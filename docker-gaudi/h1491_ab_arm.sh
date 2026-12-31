#!/bin/bash
# h1491 Q8_0 strip AUTO-floor A/B (32 -> 8) -- device-side arm.
#
# Runs INSIDE the device container with cwd /mnt/build_gaudi (the synced lane
# tree; the launcher stages this file into build_gaudi_p3_ctrl and
# build_gaudi_p3_cand before the first sync).
#
# usage: bash /mnt/build_gaudi/h1491_ab_arm.sh <tree_role> <stage>
#   <tree_role>  ctrl | cand -- a LABEL for summary tags only; pass/fail is
#                derived from the [gaudi-knobs] tokens, result rows and fault
#                scan, never from the label
#   <stage>      bench_pp4|bench_pp8|bench_pp16|bench_pp24|bench_pp32|bench_pp64|
#                bench_tg64  27B Q8 llama-bench, ONE process:
#                             -p L -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
#                bench_tg64   -p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v
#                bench_pp_low  ONE 27B Q8 process, grouped low floor cells:
#                             -p 8,16,32 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v;
#                             3 arms.tsv rows (real labels pp8 pp16 pp32)
#                bench_pp_rest ONE 27B Q8 process, grouped rest cells:
#                             -p 4,24,64 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v;
#                             3 arms.tsv rows (real labels pp4 pp24 pp64)
#                bench_1b     1B Q8_0 guards: pp8, pp16, pp32
#                             (-p L -n 0 -r 5 -ngl 99 -lm dio -v, NO -nkvo) and
#                             tg16 (-p 0 -n 16 ...); 4 SEQUENTIAL llama-bench
#                             processes inside THIS invocation (one process at
#                             a time; each exits before the next loads)
#                trace8       27B Q8 -p 8 -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v
#                             with GGML_GAUDI_CLAIM_TRACE=1 (Q8_KXN still unset)
#                text         27B Q8 greedy llama-cli x3 (prompts ~8 tok,
#                             ~16 tok, 327 tok; each its own process, run
#                             sequentially so RAM is released between runs)
#                battery      cp ./test-backend-ops /tmp/h1491_test-backend-ops
#                             && timeout 900 ... test -b GAUDI0 -o MUL_MAT,
#                             gate 808/808 tests passed
#                ppl          27B Q8 llama-perplexity -c 512 -b 512 --chunks 60
#
# Env from the launcher (passed through run_device.sh `-- env ...`):
#   H1491_AB_TAG  unique tag, e.g. pp8_ctrl_r1
#   H1491_AB_OUT  output dir (default /mnt/run_logs/gaudi/h1491ab)
#
# Flagless proof: every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first
# (h1477u4_arm.sh:81-84); GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1
# are explicit (h1477u4_arm.sh:86-94 BASE, used on its timing arms too);
# GGML_GAUDI_Q8_KXN is UNSET (env -u) and the [gaudi-knobs] line must read
# GGML_GAUDI_Q8_KXN=(unset); GGML_GAUDI_PASS_CACHE is never set (default ON).
#
# Outputs, per process run:
#   ${H1491_AB_OUT}/${TAG}.log          raw stdout+stderr (single-process stages)
#   ${H1491_AB_OUT}/${TAG}.<sub>.log    raw stdout+stderr (bench_1b: pp8 pp16 pp32
#                                       tg16; text: p8 p16 p327)
#   ${H1491_AB_OUT}/${TAG}.summary.txt  parsed summary tokens (also on stdout)
#   ${H1491_AB_OUT}/${TAG}_p{8,16,327}.txt  extracted greedy text (text stage)
#   ${H1491_AB_OUT}/arms.tsv            one tab-separated row per process run:
#       tag role stage model test ts spread rc knob_q8kxn knob_batch
#       knob_timing fault_lines
#
# Exit: 0 ok; 2 usage; 3 model/corpus missing; 8 gate fail (knobs/parse/fault);
#       9 text empty; 10 ppl chunks != 60; otherwise the process rc; 124 timeout.
set -u

ROLE="${1:-}"
STAGE="${2:-}"
case "$ROLE" in
    ctrl|cand) ;;
    *) echo "usage: $0 <ctrl|cand> <stage>" >&2; exit 2 ;;
esac
case "$STAGE" in
    bench_pp4|bench_pp8|bench_pp16|bench_pp24|bench_pp32|bench_pp64|bench_tg64|\
    bench_pp_low|bench_pp_rest|bench_1b|trace8|text|battery|ppl) ;;
    *)
        echo "usage: $0 <ctrl|cand> <bench_pp4|bench_pp8|bench_pp16|bench_pp24|bench_pp32|bench_pp64|bench_tg64|bench_pp_low|bench_pp_rest|bench_1b|trace8|text|battery|ppl>" >&2
        exit 2 ;;
esac

TREE="${H1491_AB_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
OUT="${H1491_AB_OUT:-/mnt/run_logs/gaudi/h1491ab}"
mkdir -p "$OUT" || exit 1
TAG="${H1491_AB_TAG:-${ROLE}_${STAGE}}"
TAG="$(printf '%s' "$TAG" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$TAG" ] || TAG="${ROLE}_${STAGE}"

# Clear every inherited backend knob (h1477u4_arm.sh:81-84). GGML_GAUDI_Q8_KXN
# is gone after this and is never re-added; the child runs also pass env -u.
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

KP="$TREE/kernels"
# Base env copied verbatim from h1477u4_arm.sh:86-94 (the array applied to
# every arm there, timing arms included: LAUNCH_TIMING=1, BATCH=1,
# REQUIRE_LUTS=1). PASS_CACHE is deliberately absent (default ON).
BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$KP"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_BATCH=1"
)
M27="$TREE/models/Qwen3.8-27B-q8.gguf"
M1B="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
CORPUS="${H1491_AB_PPL_CORPUS:-/mnt/run_logs/_assets/h1363_ppl_corpus.txt}"

SUMMARY="$OUT/${TAG}.summary.txt"
: > "$SUMMARY" || exit 1
TSV="$OUT/arms.tsv"
if [ ! -f "$TSV" ]; then
    printf 'tag\trole\tstage\tmodel\ttest\tts\tspread\trc\tknob_q8kxn\tknob_batch\tknob_timing\tfault_lines\n' > "$TSV" || exit 1
fi
say() { printf '%s\n' "$*" | tee -a "$SUMMARY"; }
tsv_add() { # tag role stage model test ts spread rc kq8 kb kt faults
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" "${11}" "${12}" >> "$TSV"
}

say "=== h1491 ab $STAGE role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
say "rev: $(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "model27: $M27"
say "model1b: $M1B"
say "kernel_path: $KP"
say "kernel_obj_md5: $(md5sum "$KP/dequant_q8_0_f16_gaudi2.o" 2>/dev/null | tr -d '\r')"
say "binary_md5: $(md5sum ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
say "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
say "ENV_Q8KXN_VARS=$(env | grep -c '^GGML_GAUDI_Q8_KXN=' || true) ENV_PASS_CACHE_VARS=$(env | grep -c '^GGML_GAUDI_PASS_CACHE=' || true)"

# ---------------------------------------------------------------- helpers
ANSI_RE='s/\x1b\[[0-9;]*m//g'
# Phase3 fault tokens. Validated 0 hits across the clean h1477u4 bench/text/
# trace/ops logs and the h1476floor logs before landing this script.
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher|alloc failed'

fault_lines() { # <log>
    local n
    n=$(grep -acE "$FAULT_RE" "$1" 2>/dev/null || true)
    n=$(printf '%s' "${n:-0}" | tr -d '\r')
    printf '%s' "${n:-0}"
}

# [gaudi-knobs] reconstruction copied from h1477u4_launch.sh:500-504 (torn-line
# safe: continuation lines start with the next GGML_GAUDI_/GAUDI_ token).
knob_line_of() { # <raw-log>
    awk '!f && /\[gaudi-knobs\]/ { f=1; print; next }
         f { if ($0 ~ /^[ ]*(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=/) { print; next } exit }' \
        "$1" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//'
}

tok_of() { # <raw-log> <knob-line> <VAR>
    local raw=$1 line=$2 var=$3 tok=""
    if [ -n "$line" ]; then
        tok="$(printf '%s' "$line" | grep -aoE "$var=(\(unset\)|[0-9]+|[A-Za-z_]+)" | head -1)"
    fi
    [ -n "$tok" ] || tok="$(grep -aoE "$var=(\(unset\)|[0-9]+|[A-Za-z_]+)" "$raw" 2>/dev/null | head -1)"
    printf '%s' "$tok"
}

knob_val() { # <VAR=value token> -> value, or "(missing)"
    if [ -z "${1:-}" ]; then printf '(missing)'; else printf '%s' "${1#*=}"; fi
}

parse_common() { # <log> -> R_KLINE R_KQ8 R_KB R_KT R_KPASS R_FAULT
    local log=$1 line
    line="$(knob_line_of "$log")"
    R_KLINE=no; [ -n "$line" ] && R_KLINE=yes
    R_KQ8="$(tok_of "$log" "$line" 'GGML_GAUDI_Q8_KXN')"
    R_KB="$(tok_of "$log" "$line" 'GGML_GAUDI_BATCH')"
    R_KT="$(tok_of "$log" "$line" 'GGML_GAUDI_LAUNCH_TIMING')"
    R_KPASS="$(tok_of "$log" "$line" 'GGML_GAUDI_PASS_CACHE')"
    R_FAULT="$(fault_lines "$log")"
}

knob_fail() { # uses R_*; prints failure reasons (empty when ok)
    local f=""
    [ "$R_KLINE" = yes ] || f="$f knobs_line_missing"
    [ "$R_KQ8" = "GGML_GAUDI_Q8_KXN=(unset)" ] || f="$f q8_kxn=$(knob_val "$R_KQ8")"
    [ "$R_KB" = "GGML_GAUDI_BATCH=1" ] || f="$f batch=$(knob_val "$R_KB")"
    [ "$R_KT" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || f="$f timing=$(knob_val "$R_KT")"
    printf '%s' "$f"
}

agg_common() { # <values...> -> common value, MIXED, or (missing)
    if [ "$#" = 0 ]; then printf '(missing)'; return; fi
    local first=$1 v; shift
    for v in "$@"; do
        [ "$v" = "$first" ] || { printf 'MIXED'; return; }
    done
    [ -n "$first" ] || first='(missing)'
    printf '%s' "$first"
}

# llama-bench markdown table row for a test label: last row with a positive
# t/s field. Never a zero table (some builds print a second summary block).
bench_row() { # <log> <test-label>
    grep -aE "\|[[:space:]]*$2[[:space:]]*\|" "$1" 2>/dev/null | tr -d '\r' \
        | awk -F'|' '{
            f = $(NF-1);
            gsub(/^[ \t]+/, "", f); gsub(/[ \t]+$/, "", f);
            split(f, a, " ");
            if (a[1] ~ /^[0-9]+(\.[0-9]+)?$/ && (a[1] + 0) > 0) last = $0;
        } END { if (last != "") print last }'
}
row_field() { printf '%s' "$1" | awk -F'|' '{print $(NF-1)}'; }
row_ts() { printf '%s' "$(row_field "$1")" | awk '{print $1}'; }
row_spread() { printf '%s' "$(row_field "$1")" | awk '{print $3}'; }
ts_num() { case "$1" in ''|*[!0-9.]*|*.*.*) return 1 ;; *) return 0 ;; esac; }

# ---------------------------------------------------------------- llama-bench
R_RC=0; R_TS=""; R_SPREAD=""; R_ROW=""; R_ELAPSED=0; R_LOG=""; R_GATE=""
run_bench() { # <sub> <model_label> <model> <test> <log> <use_trace 0|1> <bench args...>
    local sub=$1 mlabel=$2 model=$3 test=$4 log=$5 use_trace=$6
    shift 6
    local -a envs=("${BASE[@]}")
    [ "$use_trace" = 1 ] && envs+=("GGML_GAUDI_CLAIM_TRACE=1")
    local rc=0 t0 elapsed row="" ts="" spr="" gf
    R_LOG="$log"; R_RC=0; R_TS=""; R_SPREAD=""; R_ROW=""; R_ELAPSED=0; R_GATE=""
    if [ ! -f "$model" ]; then
        echo "model missing: $model" >&2
        R_RC=3
        return
    fi
    {
        echo "=== h1491 ab $STAGE role=$ROLE tag=$TAG sub=${sub:--} @ $(date -u +%FT%TZ) ==="
        echo "model: $model"
        echo "cmd: ./llama-bench -m $model $*"
        for _e in "${envs[@]}"; do echo "  env -u GGML_GAUDI_Q8_KXN $_e"; done
        echo "--- BEGIN $TAG/${sub:--} ---"
    } > "$log" 2>&1
    t0=$(date +%s)
    timeout "${H1491_AB_BENCH_TIMEOUT_S:-1200}" env -u GGML_GAUDI_Q8_KXN "${envs[@]}" \
        ./llama-bench -m "$model" "$@" </dev/null >> "$log" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    echo "--- END $TAG/${sub:--} rc=$rc ---" >> "$log"
    parse_common "$log"
    row="$(bench_row "$log" "$test")"
    if [ -n "$row" ]; then
        ts="$(row_ts "$row")"; spr="$(row_spread "$row")"
        ts_num "$ts" || { ts=""; spr=""; }
    fi
    gf="$(knob_fail)"
    [ "$rc" = 0 ] || gf="$gf rc=$rc"
    [ -n "$ts" ] || gf="$gf no_bench_row($test)"
    [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
    if [ -n "$gf" ] && [ "$rc" = 0 ]; then rc=8; fi
    R_RC=$rc; R_TS="$ts"; R_SPREAD="$spr"; R_ROW="$row"; R_ELAPSED="$elapsed"
    R_GATE="${gf# }"
    if [ -n "$sub" ]; then
        say "PROC sub=$sub rc=$rc elapsed_s=$elapsed ts=${ts:--} spread=${spr:--} knob_q8kxn=$(knob_val "$R_KQ8") knob_batch=$(knob_val "$R_KB") knob_timing=$(knob_val "$R_KT") knob_pass_cache=$(knob_val "$R_KPASS") knob_line=$R_KLINE fault_lines=$R_FAULT log=$log"
    else
        say "ARM_RC=$rc"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "RESULT_TEST=$test"
        say "RESULT_TS=${ts:--}"
        say "RESULT_SPREAD=${spr:--}"
        say "RESULT_ROW=$row"
        say "FAULT_LINES=$R_FAULT"
        say "GATE_FAIL:${gf:- none}"
    fi
    tsv_add "$TAG" "$ROLE" "$STAGE" "$mlabel" "$test" "$ts" "$spr" "$rc" \
        "$(knob_val "$R_KQ8")" "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT"
}

# Grouped multi-p bench: ONE llama-bench process for comma-separated -p values
# (llama-bench loops params.n_prompt under one process; one 29 GB -lm dio
# reload instead of one per p). The shared log is knob/fault-gated ONCE and
# every expected pp row is extracted into its own arms.tsv row with its real
# test label (pp8/pp16/pp32 or pp4/pp24/pp64); all rows carry the same tag
# (the shared log) and the same gate values.
run_bench_multi() { # <model_label> <model> <log> <tests-csv pp8,pp16,pp32> <bench args...>
    local mlabel=$1 model=$2 log=$3 tests=$4
    shift 4
    local rc=0 t0 elapsed gf t row ts spr nfound=0 expect
    local -a tst_arr=() ts_arr=() spr_arr=()
    R_RC=0; R_ELAPSED=0; R_GATE=""
    if [ ! -f "$model" ]; then
        echo "model missing: $model" >&2
        R_RC=3
        return
    fi
    {
        echo "=== h1491 ab $STAGE role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
        echo "model: $model"
        echo "cmd: ./llama-bench -m $model $*"
        for _e in "${BASE[@]}"; do echo "  env -u GGML_GAUDI_Q8_KXN $_e"; done
        echo "--- BEGIN $TAG ---"
    } > "$log" 2>&1
    t0=$(date +%s)
    timeout "${H1491_AB_BENCH_TIMEOUT_S:-1800}" env -u GGML_GAUDI_Q8_KXN "${BASE[@]}" \
        ./llama-bench -m "$model" "$@" </dev/null >> "$log" 2>&1 || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    echo "--- END $TAG rc=$rc elapsed_s=$elapsed ---" >> "$log"
    parse_common "$log"
    gf="$(knob_fail)"
    [ "$rc" = 0 ] || gf="$gf rc=$rc"
    [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
    expect=$(printf '%s' "$tests" | tr ',' ' ' | wc -w | tr -d ' ')
    for t in $(printf '%s' "$tests" | tr ',' ' '); do
        row="$(bench_row "$log" "$t")"
        ts=""; spr=""
        if [ -n "$row" ]; then ts="$(row_ts "$row")"; spr="$(row_spread "$row")"; fi
        if ts_num "$ts"; then
            nfound=$(( nfound + 1 ))
        else
            ts=""; spr=""; gf="$gf missing_row($t)"
        fi
        tst_arr+=("$t"); ts_arr+=("$ts"); spr_arr+=("$spr")
    done
    [ "$nfound" = "$expect" ] || gf="$gf rows_found=$nfound want=$expect"
    if [ -n "${gf// /}" ] && [ "$rc" = 0 ]; then rc=8; fi
    R_RC=$rc; R_ELAPSED=$elapsed; R_GATE="${gf# }"
    say "ARM_RC=$rc"
    say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
    say "KNOB_BATCH=$(knob_val "$R_KB")"
    say "KNOB_TIMING=$(knob_val "$R_KT")"
    say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
    say "KNOBS_LINE=$R_KLINE"
    say "RESULT_COUNT=$nfound"
    say "FAULT_LINES=$R_FAULT"
    say "GATE_FAIL:${gf:- none}"
    local i
    for i in "${!tst_arr[@]}"; do
        t="${tst_arr[$i]}"
        say "RESULT sub=$t test=$t ts=${ts_arr[$i]:--} spread=${spr_arr[$i]:--} log=$log"
        tsv_add "$TAG" "$ROLE" "$STAGE" "$mlabel" "$t" "${ts_arr[$i]}" "${spr_arr[$i]}" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT"
    done
}

case "$STAGE" in
    bench_pp4|bench_pp8|bench_pp16|bench_pp24|bench_pp32|bench_pp64|bench_tg64)
        case "$STAGE" in
            bench_pp4)  TEST=pp4;  ARGS=(-p 4  -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
            bench_pp8)  TEST=pp8;  ARGS=(-p 8  -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
            bench_pp16) TEST=pp16; ARGS=(-p 16 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
            bench_pp24) TEST=pp24; ARGS=(-p 24 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
            bench_pp32) TEST=pp32; ARGS=(-p 32 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
            bench_pp64) TEST=pp64; ARGS=(-p 64 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
            bench_tg64) TEST=tg64; ARGS=(-p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
        esac
        run_bench "" 27bq8 "$M27" "$TEST" "$OUT/${TAG}.log" 0 "${ARGS[@]}"
        exit "$R_RC"
        ;;

    bench_pp_low|bench_pp_rest)
        # ONE process per stage: grouped comma-separated -p (3 rows, real labels).
        if [ "$STAGE" = bench_pp_low ]; then
            TESTS="pp8,pp16,pp32"; PARG="8,16,32"
        else
            TESTS="pp4,pp24,pp64"; PARG="4,24,64"
        fi
        run_bench_multi 27bq8 "$M27" "$OUT/${TAG}.log" "$TESTS" \
            -p "$PARG" -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
        exit "$R_RC"
        ;;

    bench_1b)
        # 1B Q8_0 guards: each point its own llama-bench process, sequential
        # (a process exits and frees its model before the next starts).
        if [ ! -f "$M1B" ]; then echo "model missing: $M1B" >&2; exit 3; fi
        FINAL_RC=0; AGG_GF=""; AGG_FAULT=0
        KQ8S=(); KBS=(); KTS=(); KPASSS=(); KLINES=()
        run_1b_sub() { # <sub> <test> <args...>
            local sub=$1 test=$2; shift 2
            run_bench "$sub" 1bq8 "$M1B" "$test" "$OUT/${TAG}.${sub}.log" 0 "$@"
            KQ8S+=("$(knob_val "$R_KQ8")"); KBS+=("$(knob_val "$R_KB")"); KTS+=("$(knob_val "$R_KT")")
            KPASSS+=("$(knob_val "$R_KPASS")"); KLINES+=("$R_KLINE")
            AGG_FAULT=$(( AGG_FAULT + R_FAULT ))
            [ -n "$R_GATE" ] && AGG_GF="$AGG_GF $sub:$R_GATE"
            if [ "$R_RC" != 0 ] && [ "$FINAL_RC" = 0 ]; then FINAL_RC=$R_RC; fi
            say "RESULT sub=$sub test=$test ts=${R_TS:--} spread=${R_SPREAD:--}"
        }
        run_1b_sub pp8  pp8  -p 8  -n 0 -r 5 -ngl 99 -lm dio -v
        run_1b_sub pp16 pp16 -p 16 -n 0 -r 5 -ngl 99 -lm dio -v
        run_1b_sub pp32 pp32 -p 32 -n 0 -r 5 -ngl 99 -lm dio -v
        run_1b_sub tg16 tg16 -p 0  -n 16 -r 5 -ngl 99 -lm dio -v
        say "ARM_RC=$FINAL_RC"
        say "KNOB_Q8KXN=$(agg_common "${KQ8S[@]}")"
        say "KNOB_BATCH=$(agg_common "${KBS[@]}")"
        say "KNOB_TIMING=$(agg_common "${KTS[@]}")"
        say "KNOB_PASS_CACHE=$(agg_common "${KPASSS[@]}")"
        say "KNOBS_LINE=$(agg_common "${KLINES[@]}")"
        say "FAULT_LINES=$AGG_FAULT"
        say "GATE_FAIL:${AGG_GF:- none}"
        exit "$FINAL_RC"
        ;;

    trace8)
        LOG="$OUT/${TAG}.log"
        run_bench "" 27bq8 "$M27" "pp8" "$LOG" 1 -p 8 -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v
        ENG=$(grep -ac 'Q8 strip ENGAGED' "$LOG" 2>/dev/null || true); ENG=$(printf '%s' "${ENG:-0}" | tr -d '\r')
        R32=$(grep -aFc 'n_tok below the Q8 auto floor (< 32)' "$LOG" 2>/dev/null || true); R32=$(printf '%s' "${R32:-0}" | tr -d '\r')
        R8=$(grep -aFc 'n_tok below the Q8 auto floor (< 8)' "$LOG" 2>/dev/null || true); R8=$(printf '%s' "${R8:-0}" | tr -d '\r')
        say "TRACE8_ENGAGED=${ENG:-0}"
        say "TRACE8_REFUSED32=${R32:-0}"
        say "TRACE8_REFUSED8=${R8:-0}"
        exit "$R_RC"
        ;;

    text)
        if [ ! -f "$M27" ]; then echo "model missing: $M27" >&2; exit 3; fi
        # Short explicit prompts, identical across arms. Word counts: P8 = 7
        # words (~8 tokens), P16 = 15 words (~16 tokens); P327 is the exact
        # 327-token PROMPT from h1477u4_arm.sh:116 (274 words, copied verbatim).
        PROMPT8="The capital of France is Paris and"
        PROMPT16="The quick brown fox jumps over the lazy dog while the cat sleeps quietly."
        PROMPT327="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."
        FINAL_RC=0; AGG_GF=""; AGG_FAULT=0
        KQ8S=(); KBS=(); KTS=(); KPASSS=(); KLINES=()
        SHA8=missing; SHA16=missing; SHA327=missing
        B8=0; B16=0; B327=0
        run_text_one() { # <sub> <prompt>
            local sub=$1 prompt=$2
            local log="$OUT/${TAG}.${sub}.log" out="$OUT/${TAG}.${sub}.stdout" err="$OUT/${TAG}.${sub}.stderr"
            local txt="$OUT/${TAG}_${sub}.txt"
            local rc=0 t0 elapsed bytes=0 sha=missing gf
            rm -f "$log" "$out" "$err" "$txt"
            {
                echo "=== h1491 ab text role=$ROLE tag=$TAG sub=$sub @ $(date -u +%FT%TZ) ==="
                echo "model: $M27"
                echo "prompt_words: $(printf '%s\n' "$prompt" | wc -w | tr -d ' ')"
                echo "prompt_chars: $(printf '%s' "$prompt" | wc -c | tr -d ' ')"
                echo "cmd: ./llama-cli -m $M27 -c 512 -p \"$prompt\" -n 64 --temp 0 -ngl 99 -lm dio -st"
                for _e in "${BASE[@]}"; do echo "  env -u GGML_GAUDI_Q8_KXN $_e"; done
                echo "--- BEGIN $TAG/$sub ---"
            } > "$log"
            t0=$(date +%s)
            # h1477u4_arm.sh:148-149 exact llama-cli command (no -nkvo).
            timeout "${H1491_AB_CLI_TIMEOUT_S:-1800}" env -u GGML_GAUDI_Q8_KXN "${BASE[@]}" \
                ./llama-cli -m "$M27" -c 512 -p "$prompt" -n 64 --temp 0 -ngl 99 -lm dio -st \
                </dev/null > "$out" 2> "$err" || rc=$?
            elapsed=$(( $(date +%s) - t0 ))
            cat "$out" "$err" >> "$log" 2>/dev/null || true
            echo "--- END $TAG/$sub rc=$rc elapsed_s=$elapsed ---" >> "$log"
            # h1477u4_arm.sh:153-165 extraction (text between "\n> " and
            # "\n\n[ Prompt:", ANSI stripped, [gaudi lines dropped).
            python3 -I - "$out" "$txt" <<'PY'
import re, sys
try:
    o = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    o = ""
i = o.find("\n> ")
j = o.find("\n\n[ Prompt:")
resp = o[i + 3:j] if (i >= 0 and j > i) else o
resp = re.sub(r'\x1b\[[0-9;]*m', '', resp)
resp = "".join(l for l in resp.splitlines(keepends=True) if not l.lstrip().startswith("[gaudi"))
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(resp)
PY
            if [ -f "$txt" ]; then
                bytes=$(wc -c < "$txt" | tr -d ' ')
                sha=$(sha256sum "$txt" | awk '{print $1}')
            else
                bytes=0; sha=missing
            fi
            parse_common "$log"
            gf="$(knob_fail)"
            [ "$rc" = 0 ] || gf="$gf rc=$rc"
            [ "${bytes:-0}" -gt 0 ] || gf="$gf text_empty($sub)"
            [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
            if [ -n "$gf" ] && [ "$rc" = 0 ]; then
                case "$gf" in *text_empty*) rc=9 ;; *) rc=8 ;; esac
            fi
            KQ8S+=("$(knob_val "$R_KQ8")"); KBS+=("$(knob_val "$R_KB")"); KTS+=("$(knob_val "$R_KT")")
            KPASSS+=("$(knob_val "$R_KPASS")"); KLINES+=("$R_KLINE")
            AGG_FAULT=$(( AGG_FAULT + R_FAULT ))
            [ -n "$gf" ] && AGG_GF="$AGG_GF $sub:$gf"
            if [ "$rc" != 0 ] && [ "$FINAL_RC" = 0 ]; then FINAL_RC=$rc; fi
            say "PROC sub=$sub rc=$rc elapsed_s=$elapsed text_sha=$sha text_bytes=${bytes:-0} knob_q8kxn=$(knob_val "$R_KQ8") knob_batch=$(knob_val "$R_KB") knob_timing=$(knob_val "$R_KT") knob_line=$R_KLINE fault_lines=$R_FAULT log=$log"
            case "$sub" in
                p8)   SHA8="$sha";   B8="${bytes:-0}" ;;
                p16)  SHA16="$sha";  B16="${bytes:-0}" ;;
                p327) SHA327="$sha"; B327="${bytes:-0}" ;;
            esac
        }
        run_text_one p8 "$PROMPT8"
        run_text_one p16 "$PROMPT16"
        run_text_one p327 "$PROMPT327"
        if [ "$FINAL_RC" = 0 ]; then
            if [ "$SHA8" = missing ] || [ "$SHA16" = missing ] || [ "$SHA327" = missing ] \
               || [ "$B8" -le 0 ] || [ "$B16" -le 0 ] || [ "$B327" -le 0 ]; then
                FINAL_RC=9
            fi
        fi
        TEXT_OK=0; [ "$FINAL_RC" = 0 ] && TEXT_OK=1
        say "TEXT_SHA prompt8=$SHA8 prompt16=$SHA16 prompt327=$SHA327"
        say "TEXT_BYTES prompt8=$B8 prompt16=$B16 prompt327=$B327"
        say "TEXT_OK=$TEXT_OK"
        say "ARM_RC=$FINAL_RC"
        say "KNOB_Q8KXN=$(agg_common "${KQ8S[@]}")"
        say "KNOB_BATCH=$(agg_common "${KBS[@]}")"
        say "KNOB_TIMING=$(agg_common "${KTS[@]}")"
        say "KNOB_PASS_CACHE=$(agg_common "${KPASSS[@]}")"
        say "KNOBS_LINE=$(agg_common "${KLINES[@]}")"
        say "FAULT_LINES=$AGG_FAULT"
        say "GATE_FAIL:${AGG_GF:- none}"
        tsv_add "$TAG" "$ROLE" text 27bq8 text "$SHA327" "" "$FINAL_RC" \
            "$(agg_common "${KQ8S[@]}")" "$(agg_common "${KBS[@]}")" "$(agg_common "${KTS[@]}")" "$AGG_FAULT"
        exit "$FINAL_RC"
        ;;

    battery)
        LOG="$OUT/${TAG}.log"
        {
            echo "=== h1491 ab battery role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
            echo "cmd: cp ./test-backend-ops /tmp/h1491_test-backend-ops && timeout 900 env -u GGML_GAUDI_Q8_KXN ${BASE[*]} /tmp/h1491_test-backend-ops test -b GAUDI0 -o MUL_MAT"
            for _e in "${BASE[@]}"; do echo "  env -u GGML_GAUDI_Q8_KXN $_e"; done
            echo "--- BEGIN $TAG ---"
        } > "$LOG" 2>&1
        cp ./test-backend-ops /tmp/h1491_test-backend-ops || { echo "cp test-backend-ops failed" >&2; exit 1; }
        chmod +x /tmp/h1491_test-backend-ops || exit 1
        t0=$(date +%s); rc=0
        timeout 900 env -u GGML_GAUDI_Q8_KXN "${BASE[@]}" /tmp/h1491_test-backend-ops test -b GAUDI0 -o MUL_MAT \
            </dev/null >> "$LOG" 2>&1 || rc=$?
        elapsed=$(( $(date +%s) - t0 ))
        echo "--- END $TAG rc=$rc elapsed_s=$elapsed ---" >> "$LOG"
        parse_common "$LOG"
        pass_line="$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$LOG" 2>/dev/null | tail -1 | tr -d '\r')"
        passed=""; total=""
        if [ -n "$pass_line" ]; then
            passed="${pass_line%%/*}"
            total="${pass_line#*/}"; total="${total%% *}"
        fi
        gf="$(knob_fail)"
        [ "$rc" = 0 ] || gf="$gf rc=$rc"
        if [ "$passed" != 808 ] || [ "$total" != 808 ]; then
            gf="$gf battery=${pass_line:-missing}(want 808/808)"
        fi
        if grep -aqE ': FAIL|[0-9]+/[0-9]+ tests failed' "$LOG"; then gf="$gf fail_lines"; fi
        [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
        battery_ok=1; [ -z "${gf// /}" ] || battery_ok=0
        if [ -n "${gf// /}" ] && [ "$rc" = 0 ]; then rc=8; fi
        say "BATTERY_LINE=${pass_line:-missing}"
        say "BATTERY_PASSED=${passed:-missing}"
        say "BATTERY_TOTAL=${total:-missing}"
        say "BATTERY_OK=$battery_ok"
        say "ARM_RC=$rc"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" battery "-" battery "" "" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT"
        exit "$rc"
        ;;

    ppl)
        if [ ! -s "$CORPUS" ]; then echo "STOP: ppl corpus missing/empty: $CORPUS" >&2; exit 3; fi
        if [ ! -f "$M27" ]; then echo "model missing: $M27" >&2; exit 3; fi
        LOG="$OUT/${TAG}.log"
        {
            echo "=== h1491 ab ppl role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
            echo "model: $M27"
            echo "corpus: $CORPUS"
            echo "corpus_sha256: $(sha256sum "$CORPUS" | awk '{print $1}')"
            echo "cmd: ./llama-perplexity -m $M27 -f $CORPUS -c 512 -b 512 --chunks 60 -ngl 99 -lm dio -v"
            for _e in "${BASE[@]}"; do echo "  env -u GGML_GAUDI_Q8_KXN $_e"; done
            echo "--- BEGIN $TAG ---"
        } > "$LOG" 2>&1
        t0=$(date +%s); rc=0
        timeout "${H1491_AB_PPL_TIMEOUT_S:-3600}" env -u GGML_GAUDI_Q8_KXN "${BASE[@]}" \
            ./llama-perplexity -m "$M27" -f "$CORPUS" -c 512 -b 512 --chunks 60 -ngl 99 -lm dio -v \
            </dev/null >> "$LOG" 2>&1 || rc=$?
        elapsed=$(( $(date +%s) - t0 ))
        echo "--- END $TAG rc=$rc elapsed_s=$elapsed ---" >> "$LOG"
        parse_common "$LOG"
        BODY="$(awk '/^--- END /{exit} {print}' "$LOG" | sed -E "$ANSI_RE" | tr -d '\r')"
        final_line="$(printf '%s\n' "$BODY" | grep -a 'Final estimate: PPL' | tail -1)"
        final_val=""
        [ -n "$final_line" ] && final_val="$(printf '%s' "$final_line" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')"
        case "$final_val" in ''|*[!0-9.]*|*.*.*) final_val="" ;; esac
        cl="$(printf '%s\n' "$BODY" | grep -aE '\[[0-9]+\][0-9]+\.[0-9]+,' | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | tr -d '\r\n')"
        cc=0
        [ -n "$cl" ] && cc=$(printf '%s' "$cl" | grep -oE '\[[0-9]+\][0-9]+\.[0-9]+,' | wc -l | tr -d ' ')
        seq_ok=no
        if [ "$cc" = 60 ]; then
            if printf '%s\n' "$cl" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | sed -E 's/^\[([0-9]+)\].*/\1/' \
               | awk -v n=60 '{ if ($1 != NR) bad=1 } END { if (NR != n) bad=1; exit (bad ? 1 : 0) }'; then
                seq_ok=yes
            fi
        fi
        gf="$(knob_fail)"
        [ "$rc" = 0 ] || gf="$gf rc=$rc"
        [ -n "$final_val" ] || gf="$gf final_ppl_missing"
        [ "$cc" = 60 ] || gf="$gf chunks=$cc(want 60)"
        [ "$seq_ok" = yes ] || gf="$gf chunk_seq_bad"
        [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
        if [ -n "${gf// /}" ] && [ "$rc" = 0 ]; then
            case "$gf" in *chunks=*) rc=10 ;; *) rc=8 ;; esac
        fi
        say "PPL_FINAL_LINE=$final_line"
        say "PPL_FINAL=${final_val:-missing}"
        say "PPL_CHUNK_COUNT=$cc"
        say "PPL_CHUNK_SEQ_OK=$seq_ok"
        say "ARM_RC=$rc"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" ppl 27bq8 ppl "" "" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT"
        exit "$rc"
        ;;
esac

exit 0
