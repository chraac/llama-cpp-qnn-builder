#!/bin/bash
# h1492 Phase 3 Item 1 opt-in A/B -- device-side arm.
#
# Runs INSIDE the device container with cwd /mnt/build_gaudi (the synced lane
# tree; the launcher stages this file into build_gaudi_p3_prod and
# build_gaudi_p3_ctrl before the first sync).
#
# usage: bash /mnt/build_gaudi/h1492_ab_arm.sh <role> <stage>
#   <role>   off | sp8 | sp8u4 | base -- the arm LABEL and the knob set:
#              off    product tree, GGML_GAUDI_Q8_STRIP_STORE_PARTS unset,
#                     GGML_GAUDI_CAST_BODY unset                (all defaults)
#              sp8    product tree, GGML_GAUDI_Q8_STRIP_STORE_PARTS=8,
#                     GGML_GAUDI_CAST_BODY unset
#              sp8u4  product tree, GGML_GAUDI_Q8_STRIP_STORE_PARTS=8,
#                     GGML_GAUDI_CAST_BODY=unroll
#              base   control tree (build_gaudi_p3_ctrl, no Item 1 knob),
#                     all knobs unset
#            GGML_GAUDI_Q8_KXN is UNSET on EVERY role (auto floor n_tok>=32).
#            The knob gate is derived from the role's EXPECTED [gaudi-knobs]
#            tokens, never from the label alone.
#   <stage>  bench_pp     27B Q8, ONE llama-bench process, grouped max-p:
#                            -p 128,256,512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
#                          -> 3 arms.tsv rows (real labels pp128 pp256 pp512)
#            bench_tg64   27B Q8 -p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v
#            bench_1b     1B Q8_0 guards: pp32 then tg16, 2 SEQUENTIAL
#                         llama-bench processes (no -nkvo):
#                            -p L -n 0 -r 5 -ngl 99 -lm dio -v
#                            -p 0 -n 16 -r 5 -ngl 99 -lm dio -v
#            text         27B Q8 greedy llama-cli on the 327-token prompt
#                         (h1477u4_arm.sh:116, verbatim), ONE process:
#                            -m M27 -c 512 -p PROMPT -n 64 --temp 0 -ngl 99
#                            -lm dio -st
#            battery      cp ./test-backend-ops /tmp/h1492_test-backend-ops
#                         && timeout 900 ... test -b GAUDI0 -o MUL_MAT
#                         gate 808/808 tests passed
#            ppl          27B Q8 llama-perplexity -c 512 -b 512 --chunks 60
#            trace_store  model-free engagement proof, ONE process, seconds:
#                         /tmp/h1492_trace-backend-ops perf -b GAUDI0
#                           -o MUL_MAT
#                           -p 'type_a=q8_0,type_b=f32,m=17408,n=128,k=5120,bs=\[1,1\]'
#                         with GGML_GAUDI_CLAIM_TRACE=1 (prints "Q8 strip
#                         ENGAGED ...") and GGML_GAUDI_BATCH_TRACE=1 (prints
#                         "batch op N: ggml_cast_f16_to_f32[_u4] parts P ...",
#                         P = the store partition count: 1 for off, 8 for
#                         sp8/sp8u4). n_tok=128 >= the 32 auto floor, so
#                         Q8_KXN stays UNSET (production auto path).
#
# Env from the launcher (passed through run_device.sh `-- env ...`):
#   H1492_AB_TAG  unique tag, e.g. pp_sp8_r1
#   H1492_AB_OUT  output dir (default /mnt/run_logs/gaudi/h1492ab)
#
# Flagless proof: every inherited GGML_GAUDI_*/GAUDI_* knob is cleared first
# (h1477u4_arm.sh:81-84); BASE is h1477u4_arm.sh:86-94 (LD_LIBRARY_PATH,
# LAUNCH=hlthunk, KERNEL_PATH, REQUIRE_DEVICE=1, REQUIRE_LUTS=1,
# LAUNCH_TIMING=1, BATCH=1). PASS_CACHE is never set (default ON). The role
# knobs are then applied through the child `env` assignment, AFTER an explicit
# `env -u` of all three, so an OFF arm token is exactly (unset), never (empty).
#
# Outputs, per process run:
#   ${H1492_AB_OUT}/${TAG}.log          raw stdout+stderr (single-process stages)
#   ${H1492_AB_OUT}/${TAG}.<sub>.log    raw stdout+stderr (bench_1b: pp32 tg16)
#   ${H1492_AB_OUT}/${TAG}.summary.txt  parsed summary tokens (also on stdout)
#   ${H1492_AB_OUT}/${TAG}_p327.txt     extracted greedy text (text stage)
#   ${H1492_AB_OUT}/${TAG}.chunks.txt   per-chunk PPL lines (ppl stage)
#   ${H1492_AB_OUT}/arms.tsv            one tab-separated row per bench/1b row
#       tag role stage model test ts spread rc knob_q8kxn knob_sp knob_cast
#       knob_batch knob_timing fault_lines l10_hits l10_misses l10_hit_pct
#       l10_refused arena_kib warn_lines so_md5
#
# Exit: 0 ok; 2 usage; 3 model/corpus missing; 8 gate fail (knobs/parse/fault/
#       trace); 9 text empty; 10 ppl chunks != 60; otherwise the process rc;
#       124 timeout.
set -u

ROLE="${1:-}"
STAGE="${2:-}"
case "$ROLE" in
    off|sp8|sp8u4|base) ;;
    *) echo "usage: $0 <off|sp8|sp8u4|base> <stage>" >&2; exit 2 ;;
esac
case "$STAGE" in
    bench_pp|bench_tg64|bench_1b|text|battery|ppl|trace_store) ;;
    *)
        echo "usage: $0 <off|sp8|sp8u4|base> <bench_pp|bench_tg64|bench_1b|text|battery|ppl|trace_store>" >&2
        exit 2 ;;
esac

# Role -> knob set and the exact expected [gaudi-knobs] tokens / trace evidence.
# base is the pre-Item-1 ctrl tree: it has no GGML_GAUDI_Q8_STRIP_STORE_PARTS
# knob at all, so its token is absent ((missing)); any numeric/(empty) token
# fails.
# Python 3 (python3 on the card host; the offline dev box may only have python).
PYBIN=""
for _c in python3 python; do
    if "$_c" -c 'import sys; sys.exit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then
        PYBIN="$_c"; break
    fi
done

ROLE_ENV=()
EXP_SP_ALLOW_MISSING=0
case "$ROLE" in
    off)
        EXP_SP="(unset)"; EXP_CAST="(unset)"
        EXP_PARTS=1; EXP_KERN="ggml_cast_f16_to_f32" ;;
    sp8)
        ROLE_ENV=("GGML_GAUDI_Q8_STRIP_STORE_PARTS=8")
        EXP_SP="8"; EXP_CAST="(unset)"
        EXP_PARTS=8; EXP_KERN="ggml_cast_f16_to_f32" ;;
    sp8u4)
        ROLE_ENV=("GGML_GAUDI_Q8_STRIP_STORE_PARTS=8" "GGML_GAUDI_CAST_BODY=unroll")
        EXP_SP="8"; EXP_CAST="unroll"
        EXP_PARTS=8; EXP_KERN="ggml_cast_f16_to_f32_u4" ;;
    base)
        EXP_SP="(unset)"; EXP_CAST="(unset)"; EXP_SP_ALLOW_MISSING=1
        EXP_PARTS=1; EXP_KERN="ggml_cast_f16_to_f32" ;;
esac

TREE="${H1492_AB_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
OUT="${H1492_AB_OUT:-/mnt/run_logs/gaudi/h1492ab}"
mkdir -p "$OUT" || exit 1
TAG="${H1492_AB_TAG:-${ROLE}_${STAGE}}"
TAG="$(printf '%s' "$TAG" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$TAG" ] || TAG="${ROLE}_${STAGE}"

# Clear every inherited backend knob (h1477u4_arm.sh:81-84). This also clears
# the empty strings docker compose forwards for unset ${VAR:-} knobs, so the
# OFF arms report (unset), not (empty).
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
CORPUS="${H1492_AB_PPL_CORPUS:-/mnt/run_logs/_assets/h1363_ppl_corpus.txt}"

SUMMARY="$OUT/${TAG}.summary.txt"
: > "$SUMMARY" || exit 1
TSV="$OUT/arms.tsv"
if [ ! -f "$TSV" ]; then
    printf 'tag\trole\tstage\tmodel\ttest\tts\tspread\trc\tknob_q8kxn\tknob_sp\tknob_cast\tknob_batch\tknob_timing\tfault_lines\tl10_hits\tl10_misses\tl10_hit_pct\tl10_refused\tarena_kib\twarn_lines\tso_md5\n' > "$TSV" || exit 1
fi
say() { printf '%s\n' "$*" | tee -a "$SUMMARY"; }
# tsv_add <tag> <role> <stage> <model> <test> <ts> <spread> <rc> <kq8> <ksp>
#         <kcast> <kb> <kt> <faults> <l10h> <l10m> <l10pct> <l10ref> <arena>
#         <warn> <somd5>
tsv_add() {
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" "${11}" "${12}" "${13}" "${14}" "${15}" "${16}" "${17}" "${18}" "${19}" "${20}" "${21}" >> "$TSV"
}

SO_MD5="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}' | tr -d '\r')"
TBO_MD5="$(md5sum ./test-backend-ops 2>/dev/null | awk '{print $1}' | tr -d '\r')"

say "=== h1492 ab $STAGE role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
say "rev: $(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
say "role_knobs: GGML_GAUDI_Q8_STRIP_STORE_PARTS=$EXP_SP GGML_GAUDI_CAST_BODY=$EXP_CAST GGML_GAUDI_Q8_KXN=(unset)"
say "model27: $M27"
say "model1b: $M1B"
say "kernel_path: $KP"
say "kernel_obj_md5: $(md5sum "$KP/dequant_q8_0_f16_gaudi2.o" 2>/dev/null | tr -d '\r')"
say "binary_md5: $(md5sum ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
say "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
say "SO_MD5=$SO_MD5"
say "TBO_MD5=$TBO_MD5"
say "ENV_Q8KXN_VARS=$(env | grep -c '^GGML_GAUDI_Q8_KXN=' || true) ENV_SP_VARS=$(env | grep -c '^GGML_GAUDI_Q8_STRIP_STORE_PARTS=' || true) ENV_CAST_VARS=$(env | grep -c '^GGML_GAUDI_CAST_BODY=' || true) ENV_PASS_CACHE_VARS=$(env | grep -c '^GGML_GAUDI_PASS_CACHE=' || true)"

# ---------------------------------------------------------------- helpers
ANSI_RE='s/\x1b\[[0-9;]*m//g'
# Phase3 fault tokens. Validated 0 hits across the clean h1477u4 bench/text/
# trace/ops logs, the h1476floor logs and the h1491 trace8 logs.
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher|alloc failed'
# Arena / pass-image / CB-limit warnings (the 48,896 KiB pass arena check).
# Validated 0 hits across the same clean logs; normal "CB arena at SRAM ..."
# and "pass image at SRAM ..." info lines are NOT matched.
WARN_RE='arena full|pass image full|no SRAM for the pass image|exceeds the (table|15-bit|13-bit)|cb_size .* exceeds|program .* exceeds|record exceeds|pass_cache_refused'

fault_lines() { # <log>
    local n
    n=$(grep -acE "$FAULT_RE" "$1" 2>/dev/null || true)
    n=$(printf '%s' "${n:-0}" | tr -d '\r')
    printf '%s' "${n:-0}"
}

warn_lines() { # <log>
    local n
    n=$(grep -aciE "$WARN_RE" "$1" 2>/dev/null || true)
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

# raw token match, including (empty) so a compose-forwarded empty string is
# named as such in the failure reason instead of reading as missing.
tok_of() { # <raw-log> <knob-line> <VAR>
    local raw=$1 line=$2 var=$3 tok=""
    if [ -n "$line" ]; then
        tok="$(printf '%s' "$line" | grep -aoE "$var=(\(unset\)|\(empty\)|[0-9]+|[A-Za-z_]+)" | head -1)"
    fi
    # Fallback only inside the [gaudi-knobs] block, never the header echoes.
    [ -n "$tok" ] || tok="$(awk '/\[gaudi-knobs\]/ { f=1 } f' "$raw" 2>/dev/null | grep -aoE "$var=(\(unset\)|\(empty\)|[0-9]+|[A-Za-z_]+)" | head -1)"
    printf '%s' "$tok"
}

knob_val() { # <VAR=value token> -> value, or "(missing)"
    if [ -z "${1:-}" ]; then printf '(missing)'; else printf '%s' "${1#*=}"; fi
}

# L10 pass-cache census: the atexit "L10 pass cache FINAL:" line is
# unconditional whenever any pass flushed; the v2/census refusal counts ride
# the LAUNCH_TIMING=1 teardown lines. Last line wins (one backend per process
# for llama-bench/llama-cli/llama-perplexity; test-backend-ops one backend).
parse_l10() { # <log>
    local log=$1 line v2 cen r
    R_L10_HITS=""; R_L10_MISSES=""; R_L10_PCT=""; R_L10_STORED=""; R_L10_KEYS=""; R_L10_REFUSED=""
    line="$(grep -a 'L10 pass cache FINAL:' "$log" 2>/dev/null | tail -1 | tr -d '\r')"
    if [ -n "$line" ]; then
        r="$(printf '%s' "$line" | sed -nE 's/.*FINAL: ([0-9]+) hits, ([0-9]+) misses \(([0-9.]+) % hit\), ([0-9]+) stored, ([0-9]+) keys.*/\1 \2 \3 \4 \5/p')"
        if [ -n "$r" ]; then
            read -r R_L10_HITS R_L10_MISSES R_L10_PCT R_L10_STORED R_L10_KEYS <<< "$r"
        fi
    fi
    v2="$(grep -a 'L10 pass cache v2:' "$log" 2>/dev/null | tail -1 | tr -d '\r')"
    cen="$(grep -a 'L10 census:' "$log" 2>/dev/null | tail -1 | tr -d '\r')"
    r=""
    if [ -n "$v2" ]; then
        r="$(printf '%s' "$v2" | sed -nE 's/.*refused: ([0-9]+) holds, ([0-9]+) repack-gen, ([0-9]+) xgen, ([0-9]+) caps, ([0-9]+) moe-ids, ([0-9]+) token-cache.*/\1 \2 \3 \4 \5 \6/p')"
    fi
    if [ -z "$r" ] && [ -n "$cen" ]; then
        r="$(printf '%s' "$cen" | sed -nE 's/.*refused: ([0-9]+) holds, ([0-9]+) repack-gen, ([0-9]+) xgen, ([0-9]+) caps, ([0-9]+) moe-ids, ([0-9]+) token-cache.*/\1 \2 \3 \4 \5 \6/p')"
    fi
    if [ -n "$r" ]; then
        R_L10_REFUSED="$(printf '%s' "$r" | awk '{ s = 0; for (i = 1; i <= NF; i++) s += $i; print s }')"
    fi
}

parse_common() { # <log> -> R_KLINE R_KQ8 R_KSP R_KCAST R_KB R_KT R_KPASS R_FAULT
                 #          R_L10_* R_ARENA_KIB R_WARN
    local log=$1 line
    line="$(knob_line_of "$log")"
    R_KLINE=no; [ -n "$line" ] && R_KLINE=yes
    R_KQ8="$(tok_of "$log" "$line" 'GGML_GAUDI_Q8_KXN')"
    R_KSP="$(tok_of "$log" "$line" 'GGML_GAUDI_Q8_STRIP_STORE_PARTS')"
    R_KCAST="$(tok_of "$log" "$line" 'GGML_GAUDI_CAST_BODY')"
    R_KB="$(tok_of "$log" "$line" 'GGML_GAUDI_BATCH')"
    R_KT="$(tok_of "$log" "$line" 'GGML_GAUDI_LAUNCH_TIMING')"
    R_KPASS="$(tok_of "$log" "$line" 'GGML_GAUDI_PASS_CACHE')"
    R_FAULT="$(fault_lines "$log")"
    R_WARN="$(warn_lines "$log")"
    R_ARENA_KIB="$(grep -aoE 'CB arena at SRAM 0x[0-9a-f]+ \([0-9]+ KiB\)' "$log" 2>/dev/null | tail -1 | sed -nE 's/.*\(([0-9]+) KiB\).*/\1/p' | tr -d '\r')"
    parse_l10 "$log"
}

knob_fail() { # uses R_* and the role expectations; prints failure reasons
    local f=""
    [ "$R_KLINE" = yes ] || f="$f knobs_line_missing"
    [ "$R_KQ8" = "GGML_GAUDI_Q8_KXN=(unset)" ] || f="$f q8_kxn=$(knob_val "$R_KQ8")"
    if [ "$EXP_SP_ALLOW_MISSING" = 1 ] && { [ -z "${R_KSP:-}" ] || [ "$R_KSP" = "GGML_GAUDI_Q8_STRIP_STORE_PARTS=(unset)" ]; }; then
        :  # base tree has no Item 1 knob: absent or (unset) both pass
    else
        [ "$R_KSP" = "GGML_GAUDI_Q8_STRIP_STORE_PARTS=$EXP_SP" ] || f="$f q8_strip_store_parts=$(knob_val "$R_KSP")"
    fi
    [ "$R_KCAST" = "GGML_GAUDI_CAST_BODY=$EXP_CAST" ] || f="$f cast_body=$(knob_val "$R_KCAST")"
    [ "$R_KB" = "GGML_GAUDI_BATCH=1" ] || f="$f batch=$(knob_val "$R_KB")"
    [ "$R_KT" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || f="$f timing=$(knob_val "$R_KT")"
    [ -z "${R_KSP:-}" ] && [ "$EXP_SP_ALLOW_MISSING" != 1 ] && f="$f q8_strip_store_parts=(absent)"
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

sum_ints() { # <values...> -> sum (0 when none numeric)
    local s=0 v
    for v in "$@"; do case "$v" in ''|*[!0-9]*) ;; *) s=$(( s + v )) ;; esac; done
    printf '%s' "$s"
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

# The child env for every process: BASE, then the role knobs, after an explicit
# `env -u` of the three compared knobs. Q8_KXN is never re-added.
run_child_env() { # <log> <use_trace 0|1> <cmd...>   (appends output to log)
    local log=$1 use_trace=$2; shift 2
    local -a envs=("${BASE[@]}")
    if [ "${#ROLE_ENV[@]}" -gt 0 ]; then envs+=("${ROLE_ENV[@]}"); fi
    if [ "$use_trace" = 1 ]; then
        envs+=("GGML_GAUDI_CLAIM_TRACE=1" "GGML_GAUDI_BATCH_TRACE=1")
    fi
    {
        echo "role_knobs_env: ${ROLE_ENV[*]:-(none)}"
        for _e in "${envs[@]}"; do
            echo "  env -u GGML_GAUDI_Q8_KXN -u GGML_GAUDI_Q8_STRIP_STORE_PARTS -u GGML_GAUDI_CAST_BODY $_e"
        done
    } >> "$log" 2>&1
    env -u GGML_GAUDI_Q8_KXN -u GGML_GAUDI_Q8_STRIP_STORE_PARTS -u GGML_GAUDI_CAST_BODY \
        "${envs[@]}" "$@" </dev/null >> "$log" 2>&1
}

# ---------------------------------------------------------------- llama-bench
R_RC=0; R_TS=""; R_SPREAD=""; R_ROW=""; R_ELAPSED=0; R_LOG=""; R_GATE=""
run_bench() { # <sub> <model_label> <model> <test> <log> <use_trace 0|1> <bench args...>
    local sub=$1 mlabel=$2 model=$3 test=$4 log=$5 use_trace=$6
    shift 6
    local rc=0 t0 elapsed row="" ts="" spr="" gf
    R_LOG="$log"; R_RC=0; R_TS=""; R_SPREAD=""; R_ROW=""; R_ELAPSED=0; R_GATE=""
    if [ ! -f "$model" ]; then
        echo "model missing: $model" >&2
        R_RC=3
        return
    fi
    {
        echo "=== h1492 ab $STAGE role=$ROLE tag=$TAG sub=${sub:--} @ $(date -u +%FT%TZ) ==="
        echo "model: $model"
        echo "cmd: ./llama-bench -m $model $*"
    } > "$log" 2>&1
    echo "--- BEGIN $TAG/${sub:--} ---" >> "$log" 2>&1
    t0=$(date +%s)
    rc=0
    run_child_env "$log" "$use_trace" timeout "${H1492_AB_BENCH_TIMEOUT_S:-1200}" \
        ./llama-bench -m "$model" "$@" || rc=$?
    elapsed=$(( $(date +%s) - t0 ))
    echo "--- END $TAG/${sub:--} rc=$rc ---" >> "$log"
    parse_common "$log"
    row="$(bench_row "$log" "$test")"
    if [ -n "$row" ]; then
        ts="$(row_ts "$row")"; spr="$(row_spread "$row")"
        ts_num "$ts" || { ts=""; spr=""; }
        ts_num "$spr" || spr=""
    fi
    gf="$(knob_fail)"
    [ "$rc" = 0 ] || gf="$gf rc=$rc"
    [ -n "$ts" ] || gf="$gf no_bench_row($test)"
    [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
    if [ -n "$gf" ] && [ "$rc" = 0 ]; then rc=8; fi
    R_RC=$rc; R_TS="$ts"; R_SPREAD="$spr"; R_ROW="$row"; R_ELAPSED="$elapsed"
    R_GATE="${gf# }"
    if [ -n "$sub" ]; then
        say "PROC sub=$sub rc=$rc elapsed_s=$elapsed ts=${ts:--} spread=${spr:--} knob_q8kxn=$(knob_val "$R_KQ8") knob_sp=$(knob_val "$R_KSP") knob_cast=$(knob_val "$R_KCAST") knob_batch=$(knob_val "$R_KB") knob_timing=$(knob_val "$R_KT") knob_pass_cache=$(knob_val "$R_KPASS") knob_line=$R_KLINE fault_lines=$R_FAULT log=$log"
    else
        say "ARM_RC=$rc"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KSP")"
        say "KNOB_CAST_BODY=$(knob_val "$R_KCAST")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "RESULT_TEST=$test"
        say "RESULT_TS=${ts:--}"
        say "RESULT_SPREAD=${spr:--}"
        say "RESULT_ROW=$row"
        say "FAULT_LINES=$R_FAULT"
        say "WARN_LINES=$R_WARN"
        say "ARENA_KIB=${R_ARENA_KIB:-(missing)}"
        say "L10_HITS=${R_L10_HITS:-(missing)}"
        say "L10_MISSES=${R_L10_MISSES:-(missing)}"
        say "L10_HIT_PCT=${R_L10_PCT:-(missing)}"
        say "L10_REFUSED=${R_L10_REFUSED:-(missing)}"
        say "GATE_FAIL:${gf:- none}"
    fi
    tsv_add "$TAG" "$ROLE" "$STAGE" "$mlabel" "$test" "$ts" "$spr" "$rc" \
        "$(knob_val "$R_KQ8")" "$(knob_val "$R_KSP")" "$(knob_val "$R_KCAST")" \
        "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT" \
        "${R_L10_HITS:--}" "${R_L10_MISSES:--}" "${R_L10_PCT:--}" "${R_L10_REFUSED:--}" \
        "${R_ARENA_KIB:--}" "$R_WARN" "$SO_MD5"
}

# Grouped multi-p bench: ONE llama-bench process for comma-separated -p values
# (llama-bench loops params.n_prompt under one process; one 29 GB -lm dio
# reload instead of one per p). The shared log is knob/fault-gated ONCE and
# every expected pp row is extracted into its own arms.tsv row with its real
# test label (pp128/pp256/pp512); all rows carry the same tag (the shared log)
# and the same gate values.
run_bench_multi() { # <model_label> <model> <log> <tests-csv> <bench args...>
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
        echo "=== h1492 ab $STAGE role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
        echo "model: $model"
        echo "cmd: ./llama-bench -m $model $*"
        echo "--- BEGIN $TAG ---"
    } > "$log" 2>&1
    t0=$(date +%s)
    rc=0
    run_child_env "$log" 0 timeout "${H1492_AB_BENCH_TIMEOUT_S:-1800}" \
        ./llama-bench -m "$model" "$@" || rc=$?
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
    say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KSP")"
    say "KNOB_CAST_BODY=$(knob_val "$R_KCAST")"
    say "KNOB_BATCH=$(knob_val "$R_KB")"
    say "KNOB_TIMING=$(knob_val "$R_KT")"
    say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
    say "KNOBS_LINE=$R_KLINE"
    say "RESULT_COUNT=$nfound"
    say "FAULT_LINES=$R_FAULT"
    say "WARN_LINES=$R_WARN"
    say "ARENA_KIB=${R_ARENA_KIB:-(missing)}"
    say "L10_HITS=${R_L10_HITS:-(missing)}"
    say "L10_MISSES=${R_L10_MISSES:-(missing)}"
    say "L10_HIT_PCT=${R_L10_PCT:-(missing)}"
    say "L10_REFUSED=${R_L10_REFUSED:-(missing)}"
    say "GATE_FAIL:${gf:- none}"
    local i
    for i in "${!tst_arr[@]}"; do
        t="${tst_arr[$i]}"
        say "RESULT sub=$t test=$t ts=${ts_arr[$i]:--} spread=${spr_arr[$i]:--} log=$log"
        tsv_add "$TAG" "$ROLE" "$STAGE" "$mlabel" "$t" "${ts_arr[$i]}" "${spr_arr[$i]}" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KSP")" "$(knob_val "$R_KCAST")" \
            "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT" \
            "${R_L10_HITS:--}" "${R_L10_MISSES:--}" "${R_L10_PCT:--}" "${R_L10_REFUSED:--}" \
            "${R_ARENA_KIB:--}" "$R_WARN" "$SO_MD5"
    done
}

case "$STAGE" in
    bench_pp)
        run_bench_multi 27bq8 "$M27" "$OUT/${TAG}.log" "pp128,pp256,pp512" \
            -p 128,256,512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v
        exit "$R_RC"
        ;;

    bench_tg64)
        run_bench "" 27bq8 "$M27" tg64 "$OUT/${TAG}.log" 0 \
            -p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v
        exit "$R_RC"
        ;;

    bench_1b)
        # 1B Q8_0 guards: each point its own llama-bench process, sequential
        # (a process exits and frees its model before the next starts).
        if [ ! -f "$M1B" ]; then echo "model missing: $M1B" >&2; exit 3; fi
        FINAL_RC=0; AGG_GF=""; AGG_FAULT=0; AGG_WARN=0
        KQ8S=(); KSPS=(); KCASTS=(); KBS=(); KTS=(); KPASSS=(); KLINES=()
        L10HS=(); L10MS=(); L10PS=(); L10RS=(); ARENAS=()
        run_1b_sub() { # <sub> <test> <args...>
            local sub=$1 test=$2; shift 2
            run_bench "$sub" 1bq8 "$M1B" "$test" "$OUT/${TAG}.${sub}.log" 0 "$@"
            KQ8S+=("$(knob_val "$R_KQ8")"); KSPS+=("$(knob_val "$R_KSP")"); KCASTS+=("$(knob_val "$R_KCAST")")
            KBS+=("$(knob_val "$R_KB")"); KTS+=("$(knob_val "$R_KT")"); KPASSS+=("$(knob_val "$R_KPASS")")
            KLINES+=("$R_KLINE")
            L10HS+=("${R_L10_HITS:-}"); L10MS+=("${R_L10_MISSES:-}"); L10PS+=("${R_L10_PCT:-}")
            L10RS+=("${R_L10_REFUSED:-}"); ARENAS+=("${R_ARENA_KIB:-}")
            AGG_FAULT=$(( AGG_FAULT + R_FAULT )); AGG_WARN=$(( AGG_WARN + R_WARN ))
            [ -n "$R_GATE" ] && AGG_GF="$AGG_GF $sub:$R_GATE"
            if [ "$R_RC" != 0 ] && [ "$FINAL_RC" = 0 ]; then FINAL_RC=$R_RC; fi
            say "RESULT sub=$sub test=$test ts=${R_TS:--} spread=${R_SPREAD:--}"
        }
        run_1b_sub pp32 pp32 -p 32 -n 0 -r 5 -ngl 99 -lm dio -v
        run_1b_sub tg16 tg16 -p 0  -n 16 -r 5 -ngl 99 -lm dio -v
        LH="$(sum_ints "${L10HS[@]}")"; LM="$(sum_ints "${L10MS[@]}")"
        HITPCT="(missing)"
        if [ "$(( LH + LM ))" -gt 0 ]; then
            HITPCT="$(awk -v h="$LH" -v m="$LM" 'BEGIN { printf "%.2f", 100.0 * h / (h + m) }')"
        fi
        say "ARM_RC=$FINAL_RC"
        say "KNOB_Q8KXN=$(agg_common "${KQ8S[@]}")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(agg_common "${KSPS[@]}")"
        say "KNOB_CAST_BODY=$(agg_common "${KCASTS[@]}")"
        say "KNOB_BATCH=$(agg_common "${KBS[@]}")"
        say "KNOB_TIMING=$(agg_common "${KTS[@]}")"
        say "KNOB_PASS_CACHE=$(agg_common "${KPASSS[@]}")"
        say "KNOBS_LINE=$(agg_common "${KLINES[@]}")"
        say "FAULT_LINES=$AGG_FAULT"
        say "WARN_LINES=$AGG_WARN"
        say "ARENA_KIB=$(agg_common "${ARENAS[@]}")"
        say "L10_HITS=$LH"
        say "L10_MISSES=$LM"
        say "L10_HIT_PCT=$HITPCT"
        say "L10_REFUSED=$(sum_ints "${L10RS[@]}")"
        say "GATE_FAIL:${AGG_GF:- none}"
        exit "$FINAL_RC"
        ;;

    trace_store)
        # Model-free engagement proof: ONE test-backend-ops perf process on the
        # built-in 17408x5120 Q8_0 MUL_MAT with n_tok=128 (> the 32 auto floor,
        # so Q8_KXN stays UNSET). CLAIM_TRACE prints "Q8 strip ENGAGED ...";
        # BATCH_TRACE prints the store launch's kernel name and partition count
        # ("batch op N: ggml_cast_f16_to_f32[_u4] parts P"), P=1 on off,
        # P=8 on sp8/sp8u4. Seconds instead of a 29 GB model load.
        LOG="$OUT/${TAG}.log"
        BIN="/tmp/h1492_trace-backend-ops"
        PFILTER='type_a=q8_0,type_b=f32,m=17408,n=128,k=5120,bs=\[1,1\]'
        cp ./test-backend-ops "$BIN" || { echo "cp test-backend-ops failed" >&2; exit 1; }
        chmod +x "$BIN" || exit 1
        {
            echo "=== h1492 ab trace_store role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
            echo "cmd: $BIN perf -b GAUDI0 -o MUL_MAT -p '$PFILTER'"
            echo "--- BEGIN $TAG ---"
        } > "$LOG" 2>&1
        t0=$(date +%s); rc=0
        run_child_env "$LOG" 1 timeout 300 "$BIN" perf -b GAUDI0 -o MUL_MAT -p "$PFILTER" || rc=$?
        elapsed=$(( $(date +%s) - t0 ))
        echo "--- END $TAG rc=$rc elapsed_s=$elapsed ---" >> "$LOG"
        parse_common "$LOG"
        ENG="$(grep -ac 'Q8 strip ENGAGED' "$LOG" 2>/dev/null || true)"; ENG="$(printf '%s' "${ENG:-0}" | tr -d '\r')"
        # BATCH_TRACE line: "ggml-gaudi: batch op N: <kernel> parts P in .. out .. deps .. slots .."
        # grep -o keeps the substring "batch op N: <kernel> parts P":
        # fields $1=batch $2=op $3=N: $4=<kernel> $5=parts $6=P
        TRACE_LINE="$(grep -aoE 'batch op [0-9]+: ggml_cast_f16_to_f32(_u4)? parts [0-9]+' "$LOG" 2>/dev/null \
            | awk '{ k=$4; p=$6+0; if (p > maxp) maxp=p; names[k]=1 } END { s=""; for (n in names) s = s (s==""?"":",") n; print maxp+0, (s==""?"none":s) }' | tr -d '\r')"
        PARTS_MAX="${TRACE_LINE%% *}"; KERN_SEEN="${TRACE_LINE#* }"
        PUB_MAX="$(grep -aoE 'published op [0-9]+ \([0-9]+ part\(s\)\)' "$LOG" 2>/dev/null \
            | sed -nE 's/.*\(([0-9]+) part\(s\)\).*/\1/p' | sort -n | tail -1 | tr -d '\r')"
        PARTS_MAX="${PARTS_MAX:-0}"; KERN_SEEN="${KERN_SEEN:-none}"; PUB_MAX="${PUB_MAX:-0}"
        [ -n "$PUB_MAX" ] || PUB_MAX=0
        gf="$(knob_fail)"
        [ "$rc" = 0 ] || gf="$gf rc=$rc"
        case "$ENG" in ''|*[!0-9]*) ENG=0 ;; esac
        [ "$ENG" -gt 0 ] || gf="$gf strip_not_engaged(eng=$ENG)"
        [ "$KERN_SEEN" = "$EXP_KERN" ] || gf="$gf store_kernel=$KERN_SEEN(want=$EXP_KERN)"
        [ "$PARTS_MAX" = "$EXP_PARTS" ] || gf="$gf store_parts=$PARTS_MAX(want=$EXP_PARTS)"
        [ "$R_FAULT" = 0 ] || gf="$gf fault_lines=$R_FAULT"
        if [ -n "${gf// /}" ] && [ "$rc" = 0 ]; then rc=8; fi
        TRACE_OK=1; [ -z "${gf// /}" ] || TRACE_OK=0
        say "ARM_RC=$rc"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KSP")"
        say "KNOB_CAST_BODY=$(knob_val "$R_KCAST")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "TRACE_ENGAGED=$ENG"
        say "TRACE_STORE_KERNEL=$KERN_SEEN"
        say "TRACE_STORE_PARTS_MAX=$PARTS_MAX"
        say "TRACE_PUB_PARTS_MAX=$PUB_MAX"
        say "TRACE_EXPECTED_KERNEL=$EXP_KERN"
        say "TRACE_EXPECTED_PARTS=$EXP_PARTS"
        say "TRACE_OK=$TRACE_OK"
        say "FAULT_LINES=$R_FAULT"
        say "WARN_LINES=$R_WARN"
        say "ARENA_KIB=${R_ARENA_KIB:-(missing)}"
        say "L10_HITS=${R_L10_HITS:-(missing)}"
        say "L10_MISSES=${R_L10_MISSES:-(missing)}"
        say "L10_HIT_PCT=${R_L10_PCT:-(missing)}"
        say "L10_REFUSED=${R_L10_REFUSED:-(missing)}"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" trace_store 27bq8 trace "" "" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KSP")" "$(knob_val "$R_KCAST")" \
            "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT" \
            "${R_L10_HITS:--}" "${R_L10_MISSES:--}" "${R_L10_PCT:--}" "${R_L10_REFUSED:--}" \
            "${R_ARENA_KIB:--}" "$R_WARN" "$SO_MD5"
        exit "$rc"
        ;;

    text)
        if [ ! -f "$M27" ]; then echo "model missing: $M27" >&2; exit 3; fi
        # 327-token prompt verbatim from h1477u4_arm.sh:116 (also
        # h1491_ab_arm.sh:411); ONE llama-cli process.
        PROMPT327="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."
        sub=p327; prompt="$PROMPT327"
        log="$OUT/${TAG}.${sub}.log"; out="$OUT/${TAG}.${sub}.stdout"; err="$OUT/${TAG}.${sub}.stderr"
        txt="$OUT/${TAG}_${sub}.txt"
        rc=0; elapsed=0; bytes=0; sha=missing; gf=""
        rm -f "$log" "$out" "$err" "$txt"
        {
            echo "=== h1492 ab text role=$ROLE tag=$TAG sub=$sub @ $(date -u +%FT%TZ) ==="
            echo "model: $M27"
            echo "prompt_words: $(printf '%s\n' "$prompt" | wc -w | tr -d ' ')"
            echo "prompt_chars: $(printf '%s' "$prompt" | wc -c | tr -d ' ')"
            echo "cmd: ./llama-cli -m $M27 -c 512 -p \"$prompt\" -n 64 --temp 0 -ngl 99 -lm dio -st"
            echo "--- BEGIN $TAG/$sub ---"
        } > "$log"
        t0=$(date +%s)
        # h1477u4_arm.sh:148-149 exact llama-cli command (no -nkvo).
        rc=0
        run_child_env "$log" 0 timeout "${H1492_AB_CLI_TIMEOUT_S:-1800}" \
            bash -c 'out=$1; err=$2; shift 2; "$@" > "$out" 2> "$err"' _ "$out" "$err" \
            ./llama-cli -m "$M27" -c 512 -p "$prompt" -n 64 --temp 0 -ngl 99 -lm dio -st \
            || rc=$?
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
        TEXT_OK=1; [ -z "${gf// /}" ] || TEXT_OK=0
        say "TEXT_SHA prompt327=$sha"
        say "TEXT_BYTES prompt327=${bytes:-0}"
        say "TEXT_OK=$TEXT_OK"
        say "ARM_RC=$rc"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KSP")"
        say "KNOB_CAST_BODY=$(knob_val "$R_KCAST")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "WARN_LINES=$R_WARN"
        say "ARENA_KIB=${R_ARENA_KIB:-(missing)}"
        say "L10_HITS=${R_L10_HITS:-(missing)}"
        say "L10_MISSES=${R_L10_MISSES:-(missing)}"
        say "L10_HIT_PCT=${R_L10_PCT:-(missing)}"
        say "L10_REFUSED=${R_L10_REFUSED:-(missing)}"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" text 27bq8 text "$sha" "" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KSP")" "$(knob_val "$R_KCAST")" \
            "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT" \
            "${R_L10_HITS:--}" "${R_L10_MISSES:--}" "${R_L10_PCT:--}" "${R_L10_REFUSED:--}" \
            "${R_ARENA_KIB:--}" "$R_WARN" "$SO_MD5"
        exit "$rc"
        ;;

    battery)
        LOG="$OUT/${TAG}.log"
        {
            echo "=== h1492 ab battery role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
            echo "cmd: cp ./test-backend-ops /tmp/h1492_test-backend-ops && timeout 900 ... test -b GAUDI0 -o MUL_MAT"
            echo "--- BEGIN $TAG ---"
        } > "$LOG" 2>&1
        cp ./test-backend-ops /tmp/h1492_test-backend-ops || { echo "cp test-backend-ops failed" >&2; exit 1; }
        chmod +x /tmp/h1492_test-backend-ops || exit 1
        t0=$(date +%s); rc=0
        run_child_env "$LOG" 0 timeout 900 /tmp/h1492_test-backend-ops test -b GAUDI0 -o MUL_MAT || rc=$?
        elapsed=$(( $(date +%s) - t0 ))
        echo "--- END $TAG rc=$rc elapsed_s=$elapsed ---" >> "$LOG"
        parse_common "$LOG"
        pass_line="$(grep -aoE '[0-9]+/[0-9]+ tests passed' "$LOG" 2>/dev/null | tail -1 | tr -d '\r')"
        passed=""; total=""
        if [ -n "$pass_line" ]; then
            passed="${pass_line%%/*}"
            total="${pass_line#*/}"; total="${total%% *}"
        fi
        # Same binary runs 1166 cases (not 808) with one pre-existing mxfp4 n=1
        # tolerance case; record raw pass/total/rc and fail signature. Strict
        # all-pass flag reported separately; cross-arm equality checked by launcher.
        gf="$(knob_fail)"
        clean_fails="$(sed -E 's/\x1b\[[0-9;]*m//g' "$LOG" 2>/dev/null | grep -aE '^\[[A-Z_]+\].*: FAIL$' || true)"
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
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KSP")"
        say "KNOB_CAST_BODY=$(knob_val "$R_KCAST")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "WARN_LINES=$R_WARN"
        say "ARENA_KIB=${R_ARENA_KIB:-(missing)}"
        say "L10_HITS=${R_L10_HITS:-(missing)}"
        say "L10_MISSES=${R_L10_MISSES:-(missing)}"
        say "L10_HIT_PCT=${R_L10_PCT:-(missing)}"
        say "L10_REFUSED=${R_L10_REFUSED:-(missing)}"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" battery "-" battery "${passed:-}" "" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KSP")" "$(knob_val "$R_KCAST")" \
            "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT" \
            "${R_L10_HITS:--}" "${R_L10_MISSES:--}" "${R_L10_PCT:--}" "${R_L10_REFUSED:--}" \
            "${R_ARENA_KIB:--}" "$R_WARN" "$SO_MD5"
        exit "$rc"
        ;;

    ppl)
        if [ ! -s "$CORPUS" ]; then echo "STOP: ppl corpus missing/empty: $CORPUS" >&2; exit 3; fi
        if [ ! -f "$M27" ]; then echo "model missing: $M27" >&2; exit 3; fi
        LOG="$OUT/${TAG}.log"
        {
            echo "=== h1492 ab ppl role=$ROLE tag=$TAG @ $(date -u +%FT%TZ) ==="
            echo "model: $M27"
            echo "corpus: $CORPUS"
            echo "corpus_sha256: $(sha256sum "$CORPUS" | awk '{print $1}')"
            echo "cmd: ./llama-perplexity -m $M27 -f $CORPUS -c 512 -b 512 --chunks 60 -ngl 99 -lm dio -v"
            echo "--- BEGIN $TAG ---"
        } > "$LOG" 2>&1
        t0=$(date +%s); rc=0
        run_child_env "$LOG" 0 timeout "${H1492_AB_PPL_TIMEOUT_S:-3600}" \
            ./llama-perplexity -m "$M27" -f "$CORPUS" -c 512 -b 512 --chunks 60 -ngl 99 -lm dio -v || rc=$?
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
        CHUNK_FILE="$OUT/${TAG}.chunks.txt"
        : > "$CHUNK_FILE"
        if [ -n "$cl" ]; then
            printf '%s\n' "$cl" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | tr -d '\r' > "$CHUNK_FILE"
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
        say "PPL_CHUNKS_FILE=$CHUNK_FILE"
        say "ARM_RC=$rc"
        say "KNOB_Q8KXN=$(knob_val "$R_KQ8")"
        say "KNOB_Q8_STRIP_STORE_PARTS=$(knob_val "$R_KSP")"
        say "KNOB_CAST_BODY=$(knob_val "$R_KCAST")"
        say "KNOB_BATCH=$(knob_val "$R_KB")"
        say "KNOB_TIMING=$(knob_val "$R_KT")"
        say "KNOB_PASS_CACHE=$(knob_val "$R_KPASS")"
        say "KNOBS_LINE=$R_KLINE"
        say "FAULT_LINES=$R_FAULT"
        say "WARN_LINES=$R_WARN"
        say "ARENA_KIB=${R_ARENA_KIB:-(missing)}"
        say "L10_HITS=${R_L10_HITS:-(missing)}"
        say "L10_MISSES=${R_L10_MISSES:-(missing)}"
        say "L10_HIT_PCT=${R_L10_PCT:-(missing)}"
        say "L10_REFUSED=${R_L10_REFUSED:-(missing)}"
        say "GATE_FAIL:${gf:- none}"
        tsv_add "$TAG" "$ROLE" ppl 27bq8 ppl "${final_val:-}" "" "$rc" \
            "$(knob_val "$R_KQ8")" "$(knob_val "$R_KSP")" "$(knob_val "$R_KCAST")" \
            "$(knob_val "$R_KB")" "$(knob_val "$R_KT")" "$R_FAULT" \
            "${R_L10_HITS:--}" "${R_L10_MISSES:--}" "${R_L10_PCT:--}" "${R_L10_REFUSED:--}" \
            "${R_ARENA_KIB:--}" "$R_WARN" "$SO_MD5"
        exit "$rc"
        ;;
esac

exit 0
