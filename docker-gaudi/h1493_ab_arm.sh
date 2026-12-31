#!/bin/bash
# h1493 product opt-in model A/B (Item 2 GGML_GAUDI_HOST_ACT_STAGE) -- device arm.
#
# Runs INSIDE the device container with cwd /mnt/build_gaudi (the synced lane
# tree; the launcher stages this file into build_gaudi_p3_prod and
# build_gaudi_p3_ctrl before the first sync).
#
# usage: bash ./h1493_ab_arm.sh <role> <stage>
#   <role>   off  | on | base
#            off  : product tree, HOST_ACT_STAGE unset, Q8_KXN unset,
#                   Q8_STRIP_STORE_PARTS unset
#            on   : product tree, HOST_ACT_STAGE=1 (child env), Q8_KXN unset,
#                   Q8_STRIP_STORE_PARTS unset
#            base : control tree (e2f8eb0d36), all three unset
#            The role is a label; pass/fail is derived from the [gaudi-knobs]
#            tokens, result rows and fault scan, never from the label.
#   <stage>  pp512     27B Q8 llama-bench -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
#            pp512_q4  27B Q4 same flags (prior Q4 runs: -nkvo 0)
#            text      27B Q8 greedy llama-cli, TWO sequential processes:
#                      prompt p327 (verbatim h1477u4_arm.sh:116) and a shorter
#                      prompt pshort; -c 512 -n 64 --temp 0 -ngl 99 -lm dio -st
#            bench_1b  1B Q8_0 guards, TWO sequential llama-bench processes:
#                      pp32 (-p 32 -n 0 -r 5) and tg16 (-p 0 -n 16 -r 5),
#                      NO -nkvo (h1491 1B convention)
#            battery   cp ./test-backend-ops /tmp/h1493_test-backend-ops &&
#                      timeout 900 ... test -b GAUDI0 -o MUL_MAT -> 808/808
#            ppl       27B Q8 llama-perplexity -c 512 -b 512 --chunks 60
#            l10trace  27B Q8 -p 128 -n 0 -r 2 -ngl 99 -nkvo 0 -lm dio -v with
#                      GGML_GAUDI_OP_TRACE=1; reads the atexit
#                      "[gaudi-timing] --- L10 pass cache FINAL: ..." line and
#                      counts [gaudi-op] CAST / [gaudi-hostmap] / [gaudi-pass]
#
# Env from the launcher via run_device.sh `-- env ...`:
#   H1493_AB_TAG  unique tag, e.g. pp512_on_r1
#   H1493_AB_OUT  output dir (default /mnt/run_logs/gaudi/h1493ab)
#
# Flagless proof: every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first
# (h1477u4_arm.sh:81-84); the child env is rebuilt from BASE only and every
# child invocation passes `env -u` for the three h1493 knobs, then re-adds
# GGML_GAUDI_HOST_ACT_STAGE=1 only for role=on. GGML_GAUDI_Q8_KXN,
# GGML_GAUDI_Q8_STRIP_STORE_PARTS stay UNSET on every role; GGML_GAUDI_BATCH=1
# and GGML_GAUDI_LAUNCH_TIMING=1 are explicit; GGML_GAUDI_PASS_CACHE is NEVER
# set (default ON) and a log showing =0 fails the gate.
#
# Knob token gates ([gaudi-knobs] line, torn-line safe reconstruction):
#   off  : HOST_ACT_STAGE=(unset), Q8_STRIP_STORE_PARTS=(unset), Q8_KXN=(unset),
#          BATCH=1, LAUNCH_TIMING=1, PASS_CACHE in {(unset),1}
#   on   : HOST_ACT_STAGE=1 and rest as off
#   base : the e2f8eb0d36 control predates h1492/h1493 Item 2, so its knobs line
#          cannot list HOST_ACT_STAGE / Q8_STRIP_STORE_PARTS; those two accept
#          "(unset)" or "(absent)" and are reported as (absent), the rest as off.
#
# Outputs, per process run:
#   ${OUT}/${TAG}.log            raw stdout+stderr (bench/battery/ppl/l10trace)
#   ${OUT}/${TAG}.<sub>.log      raw stdout+stderr (text: p327 pshort;
#                                bench_1b: pp32 tg16)
#   ${OUT}/${TAG}.summary.txt    parsed summary tokens (also on stdout)
#   ${OUT}/${TAG}_p327.txt, ${OUT}/${TAG}_pshort.txt  extracted greedy text
#   ${OUT}/arms.tsv              one tab-separated row per test:
#       tag role stage model test ts spread rc knob_host_act knob_q8_parts
#       knob_q8kxn knob_batch knob_pass fault_lines
#
# Exit: 0 ok; 2 usage; 3 model/corpus missing; 8 gate fail (knobs/parse/fault);
#       9 text empty; 10 ppl chunks != 60; otherwise the process rc; 124 timeout.
set -u

ROLE="${1:-}"
STAGE="${2:-}"
case "$ROLE" in
    off|on|base) ;;
    *) echo "usage: $0 <off|on|base> <stage>" >&2; exit 2 ;;
esac
case "$STAGE" in
    pp512|pp512_q4|text|bench_1b|battery|ppl|l10trace) ;;
    *)
        echo "usage: $0 <off|on|base> <pp512|pp512_q4|text|bench_1b|battery|ppl|l10trace>" >&2
        exit 2 ;;
esac

# Python 3 (python3 on the card host; the offline dev box may only have python).
PYBIN=""
for _c in python3 python; do
    if "$_c" -c 'import sys; sys.exit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then
        PYBIN="$_c"; break
    fi
done

TREE="${H1493_AB_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
OUT="${H1493_AB_OUT:-/mnt/run_logs/gaudi/h1493ab}"
mkdir -p "$OUT" || exit 1
TAG="${H1493_AB_TAG:-${ROLE}_${STAGE}}"
TAG="$(printf '%s' "$TAG" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$TAG" ] || TAG="${ROLE}_${STAGE}"

# Clear every inherited backend knob (h1477u4_arm.sh:81-84). After this the
# shell exports nothing matching GGML_GAUDI_* / GAUDI_*; the child env below is
# built explicitly (BASE + ROLE_ENV + stage extras).
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

KP="$TREE/kernels"
# Base env copied verbatim from h1477u4_arm.sh:86-94 (h1491_ab_arm.sh BASE):
# LAUNCH_TIMING=1, BATCH=1, REQUIRE_LUTS=1. PASS_CACHE is deliberately absent.
BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$KP"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_BATCH=1"
)
# The only role knob difference. off/base: nothing (unset in the child).
ROLE_ENV=()
if [ "$ROLE" = on ]; then
    ROLE_ENV=("GGML_GAUDI_HOST_ACT_STAGE=1")
fi
RUN_EXTRA_ENV=()
# Belt-and-braces for the three h1493 knobs before the role assignment.
ENV_UNSET=(-u GGML_GAUDI_Q8_KXN -u GGML_GAUDI_Q8_STRIP_STORE_PARTS -u GGML_GAUDI_HOST_ACT_STAGE)

M27="$TREE/models/Qwen3.8-27B-q8.gguf"
M27Q4="$TREE/models/Qwen3.8-27B-q4.gguf"
M1B="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf"
CORPUS="${H1493_AB_PPL_CORPUS:-/mnt/run_logs/_card2b_assets/h1363_ppl_corpus.txt}"

SUMMARY="$OUT/${TAG}.summary.txt"
: > "$SUMMARY" || exit 1
TSV="$OUT/arms.tsv"
if [ ! -f "$TSV" ]; then
    printf 'tag\trole\tstage\tmodel\ttest\tts\tspread\trc\tknob_host_act\tknob_q8_parts\tknob_q8kxn\tknob_batch\tknob_pass\tfault_lines\n' > "$TSV" || exit 1
fi
say() { printf '%s\n' "$*" | tee -a "$SUMMARY"; }
tsv_add() { # tag role stage model test ts spread rc kha kqp kq8 kb kpass faults
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" "${11}" "${12}" "${13}" "${14}" >> "$TSV"
}

say "=== h1493 ab $STAGE role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
say "rev: $(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "model27q8: $M27"
say "model27q4: $M27Q4"
say "model1b: $M1B"
say "kernel_path: $KP"
say "kernel_obj_md5: $(md5sum "$KP/dequant_q8_0_f16_gaudi2.o" 2>/dev/null | tr -d '\r')"
say "binary_md5: $(md5sum ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
say "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
say "ENV_Q8KXN_VARS=$(env | grep -c '^GGML_GAUDI_Q8_KXN=' || true) ENV_HOST_ACT_VARS=$(env | grep -c '^GGML_GAUDI_HOST_ACT_STAGE=' || true) ENV_Q8PARTS_VARS=$(env | grep -c '^GGML_GAUDI_Q8_STRIP_STORE_PARTS=' || true) ENV_PASS_CACHE_VARS=$(env | grep -c '^GGML_GAUDI_PASS_CACHE=' || true)"
if [ "$ROLE" = on ]; then
    say "ROLE_ENV: GGML_GAUDI_HOST_ACT_STAGE=1"
else
    say "ROLE_ENV: (none; HOST_ACT_STAGE/Q8_STRIP_STORE_PARTS/Q8_KXN unset)"
fi

# ---------------------------------------------------------------- helpers
ANSI_RE='s/\x1b\[[0-9;]*m//g'
# Fault tokens (phase3 list; 0 hits verified across historical clean logs).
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
        tok="$(printf '%s' "$line" | grep -aoE "$var=(\(unset\)|\(empty\)|[0-9]+|[A-Za-z_]+)" | head -1)"
    fi
    # Fallback only inside the [gaudi-knobs] block, never the header echoes.
    [ -n "$tok" ] || tok="$(awk '/\[gaudi-knobs\]/ { f=1 } f' "$raw" 2>/dev/null | grep -aoE "$var=(\(unset\)|\(empty\)|[0-9]+|[A-Za-z_]+)" | head -1)"
    printf '%s' "$tok"
}

# knob_val: <token> <allow_absent 0|1>. The e2f8eb0d36 base tree cannot emit the
# two new knobs; absence is labelled "(absent)" for base and "(missing)" else.
knob_val() {
    local t=${1:-} aa=${2:-0}
    if [ -n "$t" ]; then printf '%s' "${t#*=}"; return; fi
    if [ "$ROLE" = base ] && [ "$aa" = 1 ]; then printf '(absent)'; else printf '(missing)'; fi
}

parse_common() { # <log> -> R_KLINE R_KHA R_KQP R_KQ8 R_KB R_KT R_KPASS R_FAULT
    local log=$1 line
    line="$(knob_line_of "$log")"
    R_KLINE=no; [ -n "$line" ] && R_KLINE=yes
    R_KHA="$(tok_of "$log" "$line" 'GGML_GAUDI_HOST_ACT_STAGE')"
    R_KQP="$(tok_of "$log" "$line" 'GGML_GAUDI_Q8_STRIP_STORE_PARTS')"
    R_KQ8="$(tok_of "$log" "$line" 'GGML_GAUDI_Q8_KXN')"
    R_KB="$(tok_of "$log" "$line" 'GGML_GAUDI_BATCH')"
    R_KT="$(tok_of "$log" "$line" 'GGML_GAUDI_LAUNCH_TIMING')"
    R_KPASS="$(tok_of "$log" "$line" 'GGML_GAUDI_PASS_CACHE')"
    R_FAULT="$(fault_lines "$log")"
}

knob_fail() { # uses R_*; prints failure reasons (empty when ok)
    local f="" exp_host="(unset)"
    [ "$ROLE" = on ] && exp_host=1
    [ "$R_KLINE" = yes ] || f="$f knobs_line_missing"
    if [ "$ROLE" = base ]; then
        case "$(knob_val "$R_KHA" 1)" in
            "(unset)"|"(absent)") ;;
            *) f="$f host_act=$(knob_val "$R_KHA" 1)" ;;
        esac
        case "$(knob_val "$R_KQP" 1)" in
            "(unset)"|"(absent)") ;;
            *) f="$f q8_parts=$(knob_val "$R_KQP" 1)" ;;
        esac
    else
        [ "$(knob_val "$R_KHA" 0)" = "$exp_host" ] || f="$f host_act=$(knob_val "$R_KHA" 0)"
        [ "$(knob_val "$R_KQP" 0)" = "(unset)" ] || f="$f q8_parts=$(knob_val "$R_KQP" 0)"
    fi
    [ "$(knob_val "$R_KQ8" 0)" = "(unset)" ] || f="$f q8_kxn=$(knob_val "$R_KQ8" 0)"
    [ "$(knob_val "$R_KB" 0)" = "1" ] || f="$f batch=$(knob_val "$R_KB" 0)"
    [ "$(knob_val "$R_KT" 0)" = "1" ] || f="$f timing=$(knob_val "$R_KT" 0)"
    case "$(knob_val "$R_KPASS" 0)" in
        "(unset)"|"1") ;;
        *) f="$f pass_cache=$(knob_val "$R_KPASS" 0)" ;;
    esac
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

env_lines() { # print the child env actually applied (for the raw log)
    local e
    for e in "${BASE[@]}"; do echo "  env $e"; done
    [ "${#ROLE_ENV[@]}" -gt 0 ] && for e in "${ROLE_ENV[@]}"; do echo "  env $e"; done
    [ "${#RUN_EXTRA_ENV[@]}" -gt 0 ] && for e in "${RUN_EXTRA_ENV[@]}"; do echo "  env $e"; done
    echo "  env -u GGML_GAUDI_Q8_KXN -u GGML_GAUDI_Q8_STRIP_STORE_PARTS -u GGML_GAUDI_HOST_ACT_STAGE (applied before assignments)"
    return 0
}

# ---------------------------------------------------------------- llama-bench
R_RC=0; R_TS=""; R_SPREAD=""; R_ROW=""; R_ELAPSED=0; R_LOG=""; R_GATE=""
RUN_DEFER=0   # 1: caller prints the summary tokens + tsv row itself (l10trace)
run_bench() { # <sub> <model_label> <model> <test> <log> <bench args...>
    local sub=$1 mlabel=$2 model=$3 test=$4 log=$5
    shift 5
    local rc=0 t0 elapsed row="" ts="" spr="" gf
    R_LOG="$log"; R_RC=0; R_TS=""; R_SPREAD=""; R_ROW=""; R_ELAPSED=0; R_GATE=""
    if [ ! -f "$model" ]; then
        echo "model missing: $model" >&2
        R_RC=3
        return
    fi
    {
        echo "=== h1493 ab $STAGE role=$ROLE tag=$TAG sub=${sub:--} @ $(date -u +%FT%TZ) ==="
        echo "model: $model"
        echo "cmd: ./llama-bench -m $model $*"
        env_lines
        echo "--- BEGIN $TAG/${sub:--} ---"
    } > "$log" 2>&1
    t0=$(date +%s)
    timeout "${H1493_AB_BENCH_TIMEOUT_S:-1800}" env "${ENV_UNSET[@]}" "${BASE[@]}" \
        ${ROLE_ENV[@]+"${ROLE_ENV[@]}"} ${RUN_EXTRA_ENV[@]+"${RUN_EXTRA_ENV[@]}"} \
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
    [ "$RUN_DEFER" = 1 ] && return 0
    if [ -n "$sub" ]; then
        say "PROC sub=$sub rc=$rc elapsed_s=$elapsed ts=${ts:--} spread=${spr:--} knob_host_act=$(knob_val "$R_KHA" 1) knob_q8_parts=$(knob_val "$R_KQP" 1) knob_q8kxn=$(knob_val "$R_KQ8" 0) knob_batch=$(knob_val "$R_KB" 0) knob_timing=$(knob_val "$R_KT" 0) knob_pass_cache=$(knob_val "$R_KPASS" 0) knob_line=$R_KLINE fault_lines=$R_FAULT log=$log"
    else
        say "ARM_RC=$rc"
        say "KNOB_HOST_ACT_STAGE=$(knob_val "$R_KHA" 1)"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KQP" 1)"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8" 0)"
        say "KNOB_BATCH=$(knob_val "$R_KB" 0)"
        say "KNOB_TIMING=$(knob_val "$R_KT" 0)"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS" 0)"
        say "KNOBS_LINE=$R_KLINE"
        say "RESULT_TEST=$test"
        say "RESULT_TS=${ts:--}"
        say "RESULT_SPREAD=${spr:--}"
        say "RESULT_ROW=$row"
        say "FAULT_LINES=$R_FAULT"
        say "GATE_FAIL:${gf:- none}"
    fi
    tsv_add "$TAG" "$ROLE" "$STAGE" "$mlabel" "$test" "$ts" "$spr" "$rc" \
        "$(knob_val "$R_KHA" 1)" "$(knob_val "$R_KQP" 1)" "$(knob_val "$R_KQ8" 0)" \
        "$(knob_val "$R_KB" 0)" "$(knob_val "$R_KPASS" 0)" "$R_FAULT"
    return 0
}

case "$STAGE" in
    pp512|pp512_q4)
        if [ "$STAGE" = pp512_q4 ]; then
            run_bench "" 27bq4 "$M27Q4" "pp512" "$OUT/${TAG}.log" \
                -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
        else
            run_bench "" 27bq8 "$M27" "pp512" "$OUT/${TAG}.log" \
                -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
        fi
        exit "$R_RC"
        ;;

    bench_1b)
        # 1B Q8_0 guards: each point its own llama-bench process, sequential
        # (a process exits and frees its model before the next starts).
        if [ ! -f "$M1B" ]; then echo "model missing: $M1B" >&2; exit 3; fi
        FINAL_RC=0; AGG_GF=""; AGG_FAULT=0
        KHAS=(); KQPS=(); KQ8S=(); KBS=(); KTS=(); KPASSS=(); KLINES=()
        run_1b_sub() { # <sub> <test> <args...>
            local sub=$1 test=$2; shift 2
            run_bench "$sub" 1bq8 "$M1B" "$test" "$OUT/${TAG}.${sub}.log" "$@"
            KHAS+=("$(knob_val "$R_KHA" 1)"); KQPS+=("$(knob_val "$R_KQP" 1)")
            KQ8S+=("$(knob_val "$R_KQ8" 0)"); KBS+=("$(knob_val "$R_KB" 0)")
            KTS+=("$(knob_val "$R_KT" 0)"); KPASSS+=("$(knob_val "$R_KPASS" 0)")
            KLINES+=("$R_KLINE")
            AGG_FAULT=$(( AGG_FAULT + R_FAULT ))
            [ -n "$R_GATE" ] && AGG_GF="$AGG_GF $sub:$R_GATE"
            if [ "$R_RC" != 0 ] && [ "$FINAL_RC" = 0 ]; then FINAL_RC=$R_RC; fi
            say "RESULT sub=$sub test=$test ts=${R_TS:--} spread=${R_SPREAD:--}"
        }
        run_1b_sub pp32 pp32 -p 32 -n 0 -r 5 -ngl 99 -lm dio -v
        run_1b_sub tg16 tg16 -p 0  -n 16 -r 5 -ngl 99 -lm dio -v
        say "ARM_RC=$FINAL_RC"
        say "KNOB_HOST_ACT_STAGE=$(agg_common "${KHAS[@]}")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(agg_common "${KQPS[@]}")"
        say "KNOB_Q8KXN=$(agg_common "${KQ8S[@]}")"
        say "KNOB_BATCH=$(agg_common "${KBS[@]}")"
        say "KNOB_TIMING=$(agg_common "${KTS[@]}")"
        say "KNOB_PASS_CACHE=$(agg_common "${KPASSS[@]}")"
        say "KNOBS_LINE=$(agg_common "${KLINES[@]}")"
        say "FAULT_LINES=$AGG_FAULT"
        say "GATE_FAIL:${AGG_GF:- none}"
        exit "$FINAL_RC"
        ;;

    text)
        if [ ! -f "$M27" ]; then echo "model missing: $M27" >&2; exit 3; fi
        # P327 is the exact 327-token PROMPT from h1477u4_arm.sh:116 (274 words,
        # copied verbatim). PSHORT is a short second prompt.
        PROMPT_SHORT="The capital of France is Paris, and the next great shift in computing may be"
        PROMPT327="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."
        FINAL_RC=0; AGG_GF=""; AGG_FAULT=0
        KHAS=(); KQPS=(); KQ8S=(); KBS=(); KTS=(); KPASSS=(); KLINES=()
        SHA327=missing; SHORTSHA=missing; B327=0; BSHORT=0
        run_text_one() { # <sub> <prompt>
            local sub=$1 prompt=$2
            local log="$OUT/${TAG}.${sub}.log" out="$OUT/${TAG}.${sub}.stdout" err="$OUT/${TAG}.${sub}.stderr"
            local txt="$OUT/${TAG}_${sub}.txt"
            local rc=0 t0 elapsed bytes=0 sha=missing gf
            rm -f "$log" "$out" "$err" "$txt"
            {
                echo "=== h1493 ab text role=$ROLE tag=$TAG sub=$sub @ $(date -u +%FT%TZ) ==="
                echo "model: $M27"
                echo "prompt_words: $(printf '%s\n' "$prompt" | wc -w | tr -d ' ')"
                echo "prompt_chars: $(printf '%s' "$prompt" | wc -c | tr -d ' ')"
                echo "cmd: ./llama-cli -m $M27 -c 512 -p \"$prompt\" -n 64 --temp 0 -ngl 99 -lm dio -st"
                env_lines
                echo "--- BEGIN $TAG/$sub ---"
            } > "$log"
            t0=$(date +%s)
            # h1477u4_arm.sh:148-149 exact llama-cli command (no -nkvo).
            timeout "${H1493_AB_CLI_TIMEOUT_S:-1800}" env "${ENV_UNSET[@]}" "${BASE[@]}" \
                ${ROLE_ENV[@]+"${ROLE_ENV[@]}"} \
                ./llama-cli -m "$M27" -c 512 -p "$prompt" -n 64 --temp 0 -ngl 99 -lm dio -st \
                </dev/null > "$out" 2> "$err" || rc=$?
            elapsed=$(( $(date +%s) - t0 ))
            cat "$out" "$err" >> "$log" 2>/dev/null || true
            echo "--- END $TAG/$sub rc=$rc elapsed_s=$elapsed ---" >> "$log"
            # h1477u4_arm.sh:153-165 extraction (text between "\n> " and
            # "\n\n[ Prompt:", ANSI stripped, [gaudi lines dropped).
            "$PYBIN" -I - "$out" "$txt" <<'PY'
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
            KHAS+=("$(knob_val "$R_KHA" 1)"); KQPS+=("$(knob_val "$R_KQP" 1)")
            KQ8S+=("$(knob_val "$R_KQ8" 0)"); KBS+=("$(knob_val "$R_KB" 0)")
            KTS+=("$(knob_val "$R_KT" 0)"); KPASSS+=("$(knob_val "$R_KPASS" 0)")
            KLINES+=("$R_KLINE")
            AGG_FAULT=$(( AGG_FAULT + R_FAULT ))
            [ -n "$gf" ] && AGG_GF="$AGG_GF $sub:$gf"
            if [ "$rc" != 0 ] && [ "$FINAL_RC" = 0 ]; then FINAL_RC=$rc; fi
            say "PROC sub=$sub rc=$rc elapsed_s=$elapsed text_sha=$sha text_bytes=${bytes:-0} knob_host_act=$(knob_val "$R_KHA" 1) knob_q8_parts=$(knob_val "$R_KQP" 1) knob_q8kxn=$(knob_val "$R_KQ8" 0) knob_batch=$(knob_val "$R_KB" 0) knob_timing=$(knob_val "$R_KT" 0) knob_line=$R_KLINE fault_lines=$R_FAULT log=$log"
            case "$sub" in
                p327)   SHA327="$sha";   B327="${bytes:-0}" ;;
                pshort) SHORTSHA="$sha"; BSHORT="${bytes:-0}" ;;
            esac
            tsv_add "$TAG" "$ROLE" "$STAGE" 27bq8 "text_$sub" "$sha" "" "$rc" \
                "$(knob_val "$R_KHA" 1)" "$(knob_val "$R_KQP" 1)" "$(knob_val "$R_KQ8" 0)" \
                "$(knob_val "$R_KB" 0)" "$(knob_val "$R_KPASS" 0)" "$R_FAULT"
        }
        run_text_one p327 "$PROMPT327"
        run_text_one pshort "$PROMPT_SHORT"
        if [ "$FINAL_RC" = 0 ]; then
            if [ "$SHA327" = missing ] || [ "$SHORTSHA" = missing ] \
               || [ "$B327" -le 0 ] || [ "$BSHORT" -le 0 ]; then
                FINAL_RC=9
            fi
        fi
        TEXT_OK=0; [ "$FINAL_RC" = 0 ] && TEXT_OK=1
        say "TEXT_SHA prompt327=$SHA327 prompt_short=$SHORTSHA"
        say "TEXT_BYTES prompt327=$B327 prompt_short=$BSHORT"
        say "TEXT_OK=$TEXT_OK"
        say "ARM_RC=$FINAL_RC"
        say "KNOB_HOST_ACT_STAGE=$(agg_common "${KHAS[@]}")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(agg_common "${KQPS[@]}")"
        say "KNOB_Q8KXN=$(agg_common "${KQ8S[@]}")"
        say "KNOB_BATCH=$(agg_common "${KBS[@]}")"
        say "KNOB_TIMING=$(agg_common "${KTS[@]}")"
        say "KNOB_PASS_CACHE=$(agg_common "${KPASSS[@]}")"
        say "KNOBS_LINE=$(agg_common "${KLINES[@]}")"
        say "FAULT_LINES=$AGG_FAULT"
        say "GATE_FAIL:${AGG_GF:- none}"
        exit "$FINAL_RC"
        ;;

    battery)
        LOG="$OUT/${TAG}.log"
        {
            echo "=== h1493 ab battery role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
            echo "cmd: cp ./test-backend-ops /tmp/h1493_test-backend-ops && timeout 900 ... test -b GAUDI0 -o MUL_MAT"
            env_lines
            echo "--- BEGIN $TAG ---"
        } > "$LOG" 2>&1
        cp ./test-backend-ops /tmp/h1493_test-backend-ops || { echo "cp test-backend-ops failed" >&2; exit 1; }
        chmod +x /tmp/h1493_test-backend-ops || exit 1
        t0=$(date +%s); rc=0
        timeout 900 env "${ENV_UNSET[@]}" "${BASE[@]}" ${ROLE_ENV[@]+"${ROLE_ENV[@]}"} \
            /tmp/h1493_test-backend-ops test -b GAUDI0 -o MUL_MAT \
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
        # Battery truth on this binary is 1166 MUL_MAT cases, of which ONE
        # pre-existing baseline case (mxfp4 m=16 n=1 k=256 GEMV) fails at
        # ERR=0.000528 > 0.0005 on floor-32 ctrl too. Never claim 808/808:
        # record raw pass/total, raw test rc and the failing-case signature;
        # BATTERY_OK=1 means zero faults + clean knobs + failing set is a
        # subset of that single pre-existing baseline case. The launcher
        # additionally requires off and on signatures to be IDENTICAL.
        clean_fails="$(sed -E 's/\x1b\[[0-9;]*m//g' "$LOG" 2>/dev/null | grep -aE '^\[[A-Z_]+\].*: FAIL$' || true)"
        n_fail_lines="$(printf '%s' "$clean_fails" | grep -ac . || true)"; n_fail_lines="$(printf '%s' "${n_fail_lines:-0}" | tr -d '\r')"
        fail_sigs="$(printf '%s\n' "$clean_fails" | grep -a . | sed -E 's/^.*(MUL_MAT\([^)]*\)).*/\1/' | sort -u || true)"
        n_fail_sigs="$(printf '%s' "$fail_sigs" | grep -ac . || true)"; n_fail_sigs="$(printf '%s' "${n_fail_sigs:-0}" | tr -d '\r')"
        fail_sig_sha="$(printf '%s\n' "$fail_sigs" | sha256sum | cut -d' ' -f1)"
        known_base=0
        if [ "$n_fail_sigs" = 0 ] && [ "$passed" = "$total" ] && [ "$rc" = 0 ]; then
            known_base=1
        elif [ "$n_fail_sigs" = 1 ] && printf '%s' "$fail_sigs" | grep -aq '^MUL_MAT(type_a=mxfp4,type_b=f32,m=16,n=1,k=256,' && [ $(( ${passed:-0} + 1 )) = "${total:-0}" ]; then
            known_base=1
        fi
        strict_allpass=0; [ "$passed" = "$total" ] && [ "$rc" = 0 ] && strict_allpass=1
        [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
        battery_ok=1; { [ -z "${gf// /}" ] && [ "$known_base" = 1 ]; } || battery_ok=0
        say "BATTERY_LINE=${pass_line:-missing}"
        say "BATTERY_PASSED=${passed:-missing}"
        say "BATTERY_TOTAL=${total:-missing}"
        say "BATTERY_FAIL_SIGS=$n_fail_sigs"
        say "BATTERY_FAIL_SHA=$fail_sig_sha"
        say "BATTERY_KNOWN_BASELINE_ONLY=$known_base"
        say "BATTERY_STRICT_ALLPASS=$strict_allpass"
        say "BATTERY_RAW_TEST_RC=$rc"
        say "BATTERY_OK=$battery_ok"
        say "ARM_RC=$rc"
        say "KNOB_HOST_ACT_STAGE=$(knob_val "$R_KHA" 1)"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KQP" 1)"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8" 0)"
        say "KNOB_BATCH=$(knob_val "$R_KB" 0)"
        say "KNOB_TIMING=$(knob_val "$R_KT" 0)"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS" 0)"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" "$STAGE" "-" "battery" "" "" "$rc" \
            "$(knob_val "$R_KHA" 1)" "$(knob_val "$R_KQP" 1)" "$(knob_val "$R_KQ8" 0)" \
            "$(knob_val "$R_KB" 0)" "$(knob_val "$R_KPASS" 0)" "$R_FAULT"
        exit "$rc"
        ;;

    ppl)
        if [ ! -s "$CORPUS" ]; then echo "STOP: ppl corpus missing/empty: $CORPUS" >&2; exit 3; fi
        if [ ! -f "$M27" ]; then echo "model missing: $M27" >&2; exit 3; fi
        LOG="$OUT/${TAG}.log"
        {
            echo "=== h1493 ab ppl role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
            echo "model: $M27"
            echo "corpus: $CORPUS"
            echo "corpus_sha256: $(sha256sum "$CORPUS" | awk '{print $1}')"
            echo "cmd: ./llama-perplexity -m $M27 -f $CORPUS -c 512 -b 512 --chunks 60 -ngl 99 -lm dio -v"
            env_lines
            echo "--- BEGIN $TAG ---"
        } > "$LOG" 2>&1
        t0=$(date +%s); rc=0
        timeout "${H1493_AB_PPL_TIMEOUT_S:-3600}" env "${ENV_UNSET[@]}" "${BASE[@]}" \
            ${ROLE_ENV[@]+"${ROLE_ENV[@]}"} \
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
        say "KNOB_HOST_ACT_STAGE=$(knob_val "$R_KHA" 1)"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KQP" 1)"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8" 0)"
        say "KNOB_BATCH=$(knob_val "$R_KB" 0)"
        say "KNOB_TIMING=$(knob_val "$R_KT" 0)"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS" 0)"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" "$STAGE" 27bq8 "ppl" "" "" "$rc" \
            "$(knob_val "$R_KHA" 1)" "$(knob_val "$R_KQP" 1)" "$(knob_val "$R_KQ8" 0)" \
            "$(knob_val "$R_KB" 0)" "$(knob_val "$R_KPASS" 0)" "$R_FAULT"
        exit "$rc"
        ;;

    l10trace)
        # 27B Q8 pp128 with OP_TRACE=1 (OP_TRACE prints [gaudi-op] CAST and
        # [gaudi-hostmap] lines; the L10 FINAL line is an atexit print that
        # fires whenever a pass was flushed, with or without any knob).
        LOG="$OUT/${TAG}.log"
        RUN_EXTRA_ENV=("GGML_GAUDI_OP_TRACE=1")
        RUN_DEFER=1
        run_bench "l10trace" 27bq8 "$M27" "pp128" "$LOG" \
            -p 128 -n 0 -r 2 -ngl 99 -nkvo 0 -lm dio -v
        RUN_DEFER=0
        RUN_EXTRA_ENV=()
        rc="$R_RC"; gf="$R_GATE"
        final_line="$(grep -a 'L10 pass cache FINAL:' "$LOG" 2>/dev/null | tail -1 | tr -d '\r')"
        vals="$(printf '%s' "$final_line" | sed -nE 's/.*FINAL: ([0-9]+) hits, ([0-9]+) misses \(([0-9.]+) % hit\), ([0-9]+) stored, ([0-9]+) keys.*/\1 \2 \3 \4 \5/p')"
        hits=""; misses=""; hpct=""; stores=""; keys=""
        if [ -n "$vals" ]; then
            hits="$(printf '%s' "$vals" | awk '{print $1}')"
            misses="$(printf '%s' "$vals" | awk '{print $2}')"
            hpct="$(printf '%s' "$vals" | awk '{print $3}')"
            stores="$(printf '%s' "$vals" | awk '{print $4}')"
            keys="$(printf '%s' "$vals" | awk '{print $5}')"
        fi
        census_line="$(grep -a 'L10 census:' "$LOG" 2>/dev/null | tail -1 | tr -d '\r')"
        multi_line="$(grep -a 'L10 multicache:' "$LOG" 2>/dev/null | tail -1 | tr -d '\r')"
        cast_ops=$(grep -ac '^\[gaudi-op\] CAST' "$LOG" 2>/dev/null || true); cast_ops=$(printf '%s' "${cast_ops:-0}" | tr -d '\r')
        hostmap=$(grep -ac '^\[gaudi-hostmap\]' "$LOG" 2>/dev/null || true); hostmap=$(printf '%s' "${hostmap:-0}" | tr -d '\r')
        passes=$(grep -ac '^\[gaudi-pass\]' "$LOG" 2>/dev/null || true); passes=$(printf '%s' "${passes:-0}" | tr -d '\r')
        d6=$(grep -ac '^\[gaudi-d6\]' "$LOG" 2>/dev/null || true); d6=$(printf '%s' "${d6:-0}" | tr -d '\r')
        l10_ok=0
        case "$hits" in
            ''|*[!0-9]*) gf="$gf l10_final_missing" ;;
            *) [ "$hits" -gt 0 ] && l10_ok=1 || gf="$gf l10_hits_zero" ;;
        esac
        [ -n "$misses" ] || gf="$gf l10_parse_fail"
        if [ -n "${gf// /}" ] && [ "$rc" = 0 ]; then rc=8; fi
        say "PROC sub=l10trace rc=$rc elapsed_s=$R_ELAPSED ts=${R_TS:--} spread=${R_SPREAD:--} knob_host_act=$(knob_val "$R_KHA" 1) knob_q8_parts=$(knob_val "$R_KQP" 1) knob_q8kxn=$(knob_val "$R_KQ8" 0) knob_batch=$(knob_val "$R_KB" 0) knob_timing=$(knob_val "$R_KT" 0) knob_pass_cache=$(knob_val "$R_KPASS" 0) knob_line=$R_KLINE fault_lines=$R_FAULT log=$LOG"
        say "L10_FINAL_LINE=$final_line"
        say "L10_HITS=${hits:-missing}"
        say "L10_MISSES=${misses:-missing}"
        say "L10_HIT_PCT=${hpct:-missing}"
        say "L10_STORES=${stores:-missing}"
        say "L10_KEYS=${keys:-missing}"
        say "L10_CENSUS_LINE=$census_line"
        say "L10_MULTICACHE_LINE=$multi_line"
        say "TRACE_CAST_OPS=$cast_ops"
        say "TRACE_HOSTMAP=$hostmap"
        say "TRACE_PASSES=$passes"
        say "TRACE_D6=$d6"
        say "L10_OK=$l10_ok"
        say "ARM_RC=$rc"
        say "KNOB_HOST_ACT_STAGE=$(knob_val "$R_KHA" 1)"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KQP" 1)"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8" 0)"
        say "KNOB_BATCH=$(knob_val "$R_KB" 0)"
        say "KNOB_TIMING=$(knob_val "$R_KT" 0)"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS" 0)"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" "$STAGE" 27bq8 "pp128" "$R_TS" "$R_SPREAD" "$rc" \
            "$(knob_val "$R_KHA" 1)" "$(knob_val "$R_KQP" 1)" "$(knob_val "$R_KQ8" 0)" \
            "$(knob_val "$R_KB" 0)" "$(knob_val "$R_KPASS" 0)" "$R_FAULT"
        exit "$rc"
        ;;
esac

exit 0
