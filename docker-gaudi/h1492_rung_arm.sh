#!/bin/bash
# h1492_rung_arm.sh -- in-container driver for the h1492 model-free Q8 strip
# widen-store / A-cast parts rung ladder (Phase3 Item 1; rung q8_strip_profile
# ported in llama.cpp-p3-item1 27a53a9a4c). Runs INSIDE the device container at
# cwd /mnt/build_gaudi (the synced build_gaudi_p3_item1 tree; the dev-box
# launcher docker-gaudi/h1492_rung_launch.sh stages this file into it).
#
# usage: bash /mnt/build_gaudi/h1492_rung_arm.sh stage <smoke|main|cast|secondary|all>
#        bash /mnt/build_gaudi/h1492_rung_arm.sh cell      (env CELL_* -> ONE process)
#
#   cell   run ONE fresh `./gaudi-bringup q8_strip_profile` process from the
#          CELL_* env (CELL_PASS, CELL_TAG, CELL_N, CELL_K, CELL_NTOK,
#          CELL_ARMS, CELL_STORE_PARTS, CELL_CAST_PARTS, CELL_CAST_BODY,
#          CELL_RUNS, CELL_WARMUP, CELL_BITVERIFY); gate it fail-closed, parse
#          the [PROF TIME] rows, append them to $OUT/rows.tsv and print them.
#   stage  loop over the stage's cell matrix sequentially, re-entering `cell`
#          as a child for every cell (one fresh gaudi-bringup process per
#          cell), aborting on the first HANG / FAULT / gate FAIL and writing a
#          STAGE_OK / STAGE_FAIL line to $OUT/status.txt.
#
# Stages (N x K, n_tok="2,32,128,512", runs=20 warmup=5, bitverify=1):
#   smoke      1 process: 17408x5120 n_tok=32 runs=5 warmup=2, baseline
#              store_parts=1 cast_parts=1 shipped, arms store,chain_hbm
#   main       3 interleaved passes (p1 forward, p2 reverse, p3 forward) of
#              8 configs (17408x5120): base shipped + base un4 (arms
#              store,cast,chain_hbm,chain) and store_parts in {4,8,24} x
#              body {shipped,unroll} (arms store,chain_hbm,chain) = 24 procs
#   cast       3 passes (c1 forward, c2 reverse, c3 forward) of 4 configs
#              (17408x5120): cast_parts in {1,4,8,24} at store_parts=1 shipped
#              (arms cast,chain_hbm) = 12 procs
#   secondary  3 passes (s1 forward, s2 reverse, s3 forward) of 4 configs
#              (5120x17408): base shipped, store_parts=8 shipped, store_parts=8
#              unroll (arms store,cast,chain_hbm,chain / store,chain_hbm,chain)
#              and cast_parts=8 shipped (arms cast,chain_hbm) = 12 procs
#   all        main, then cast, then secondary in one container call
#
# Env applied to every rung process (all inherited GGML_GAUDI_*/GAUDI_* knobs
# are cleared first; GGML_GAUDI_Q8_KXN, GGML_GAUDI_PASS_CACHE (default ON),
# GGML_GAUDI_Q4_KXN_STRIP_ROWS, GAUDI_PROF_DQ_KERNEL, GAUDI_PROF_STRIP_ROWS
# (omitted on this rung tip), GAUDI_PROF_NOVERIFY stay UNSET; asserted):
#   LD_LIBRARY_PATH=<tree>:$LD_LIBRARY_PATH  GGML_GAUDI_LAUNCH=hlthunk
#   GGML_GAUDI_KERNEL_PATH=<tree>/kernels    GGML_GAUDI_REQUIRE_DEVICE=1
#   GGML_GAUDI_REQUIRE_LUTS=1                GGML_GAUDI_BATCH=1   (explicit)
#   GAUDI_PROF_SWEEP=grid  GAUDI_PROF_N  GAUDI_PROF_K  GAUDI_PROF_NTOK
#   GAUDI_PROF_ARMS  GAUDI_PROF_RUNS  GAUDI_PROF_WARMUP
#   GAUDI_PROF_STORE_PARTS  GAUDI_PROF_CAST_PARTS  GAUDI_PROF_BITVERIFY=1
#   GGML_GAUDI_CAST_BODY=unroll only for body=unroll (omitted = shipped)
# The rung forces GAUDI_SUBMIT=legacy, GGML_GAUDI_BATCH=1 and
# GGML_GAUDI_BATCH_WAIT=words in-process itself (gaudi-bringup.cpp:33014-33016).
#
# Rung behaviour verified in llama.cpp-p3-item1 gaudi-bringup.cpp:
#   * GAUDI_PROF_NOVERIFY only gates the [PROF VERIFY] host-reference block
#     (do_verify_shape = verify_shape && !noverify, :33647); it does NOT gate
#     the fail-closed [Q8PROF BITCHECK] block, which is gated solely by
#     GAUDI_PROF_BITVERIFY (:32985, :34458). NOVERIFY is left unset (0) and
#     the default verify shape 5120x1024 never matches our shapes, so
#     [PROF DQ] prints verify=skip shape_match=0 noverify=0.
#   * [Q8PROF BITCHECK] runs once per (n_tok, selected arm in
#     {store,chain,chain_hbm}) BEFORE that cell's timed arms; any bit diff or
#     guard mismatch prints result=FAIL + [PROF FAIL] and exits 1 before
#     timing. Line format (:34515-34518):
#       [Q8PROF BITCHECK] mode=%s store_parts=%u cast_parts=%u words=%zu bit_diffs=%llu guard_bad=%llu result=%s
#     words = N*max_n_tok + 320 (guard_pre 256 B + guard_post 1024 B, :33684-33686).
#   * [PROF TIME] is one line per (n_tok, arm) (:34569-34571):
#       [PROF TIME] shape=%ux%u N=%u K=%u n_tok=%u arm=%s median=%.3f min=%.3f max=%.3f runs=%u warmup=%u ok=1
#   * [PROF REGIME] (:33274-33281) and [PROF DQ] (:33660-33662) are gated
#     for the requested cast_body / parts / runs / warmup / bitverify.
#   * [PROF GUARD] (:33794-33795) carries mode=auto (proves Q8_KXN unset).
#   * [PROF PASS] cells=<n_tok> refused=0 verified=0 (:34649).
#   * store bitcheck baseline/active (and chain/chain_hbm) compare the full
#     dst allocation including the 256 B / 1024 B sentinels plus "no plane
#     word left at the sentinel"; the body (shipped vs unroll) is process-
#     fixed, so the bitcheck compares parts_hint only (plus cast_parts through
#     the chain_hbm dst), not shipped-vs-unroll across processes.
#
# Raw logs:  $OUT/<pass>_<cellname>.log   (pass p1..p3 / c1..c3 / s1..s3 / sm1)
# Rows TSV:  $OUT/rows.tsv (header + one row per [PROF TIME]):
#   cell  pass  arm  n_tok  parts_store  parts_cast  cast_body
#   median_us  min_us  max_us  bitcheck_pass
# Status:    $OUT/status.txt (CELL START / CELL_DONE / STAGE_OK / STAGE_FAIL)
# $OUT defaults to ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1492rung, which the
# dev-box launcher fetches to <builder>/run_logs/gaudi/device/h1492rung/.
#
# Timeout per cell: H1492_CELL_TIMEOUT_S (600). rc 124 -> [H1492 HANG] exit 42.
# Exit codes: 0 ok; 1 gate FAIL / non-zero rung rc; 2 usage / bad config /
# pin mismatch; 42 HANG (timeout rc 124); 43 FAULT token (incl. [PROF FAIL],
# [Q8PROF FAIL], MOCK launcher).
set -u

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
TREE="${H1492_TREE:-/mnt/build_gaudi}"
OUT="${H1492_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1492rung}"
ROWS="$OUT/rows.tsv"
STATUS="$OUT/status.txt"
TIMEOUT_S="${H1492_CELL_TIMEOUT_S:-600}"

# Pinned build (h1492 Item 0 verified tree build_gaudi_p3_item1).
PIN_BRINGUP="03d48e5c0393ee2692f5114534e547b0"
PIN_LIBGAUDI="482169ebc874a847eccbb628a27046a2"
RUNTIME_FILES="gaudi-bringup libggml-gaudi.so libscal.so libhl_logger.so kernels/dequant_q8_0_f16_gaudi2.o kernels/cast_f32_to_f16_gaudi2.o kernels/cast_f16_to_f32_gaudi2.o kernels/cast_f16_to_f32_u4_gaudi2.o kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin"

# FAULT token set (phase3 §2 + h1492): validated 0 hits on the clean historical
# run_logs/gaudi/device/h1477psram/*.log chain_hbm raw logs.
FAULT_RE='tpc_hbw_rresp_err|PMMU|completion STALLED|not completed|Compute error|Segmentation fault|device fault|exceeds LUT cache|MOCK launcher|\[Q8PROF FAIL\]|\[PROF FAIL\]'

usage() {
    cat >&2 <<'EOF'
usage: h1492_rung_arm.sh stage <smoke|main|cast|secondary|all>
       h1492_rung_arm.sh cell    (env CELL_PASS CELL_TAG CELL_N CELL_K CELL_NTOK CELL_ARMS CELL_STORE_PARTS CELL_CAST_PARTS CELL_CAST_BODY CELL_RUNS CELL_WARMUP)
EOF
}

md5_of() { md5sum "$1" 2>/dev/null | awk '{print $1}' | tr -d '\r\n'; }
is_pos_int() { case "${1:-}" in ''|*[!0-9]*|0) return 1 ;; *) return 0 ;; esac; }
is_uint() { case "${1:-}" in ''|*[!0-9]*) return 1 ;; *) return 0 ;; esac; }
is_tag() { case "${1:-}" in ''|*[!A-Za-z0-9._-]*) return 1 ;; *) return 0 ;; esac; }

pin_check() {
    local rel got bad=0
    cd "$TREE" || { echo "[H1492 FAIL] tree missing: $TREE"; return 1; }
    for rel in $RUNTIME_FILES; do
        [ -f "$rel" ] || { echo "[H1492 FAIL] missing runtime file: $TREE/$rel"; bad=$((bad + 1)); }
    done
    [ -x "$TREE/gaudi-bringup" ] || { echo "[H1492 FAIL] gaudi-bringup not executable in $TREE"; bad=$((bad + 1)); }
    got="$(md5_of "$TREE/gaudi-bringup")"
    if [ "$got" != "$PIN_BRINGUP" ]; then
        echo "[H1492 FAIL] gaudi-bringup md5=$got pinned=$PIN_BRINGUP"
        bad=$((bad + 1))
    fi
    got="$(md5_of "$TREE/libggml-gaudi.so")"
    if [ "$got" != "$PIN_LIBGAUDI" ]; then
        echo "[H1492 FAIL] libggml-gaudi.so md5=$got pinned=$PIN_LIBGAUDI"
        bad=$((bad + 1))
    fi
    if ! grep -aq 'Q8PROF BITCHECK' "$TREE/gaudi-bringup"; then
        echo "[H1492 FAIL] gaudi-bringup lacks the Q8PROF BITCHECK rung strings"
        bad=$((bad + 1))
    fi
    if ! grep -aq 'GAUDI_PROF_STORE_PARTS' "$TREE/gaudi-bringup" || ! grep -aq 'GAUDI_PROF_CAST_PARTS' "$TREE/gaudi-bringup"; then
        echo "[H1492 FAIL] gaudi-bringup lacks GAUDI_PROF_{STORE,CAST}_PARTS"
        bad=$((bad + 1))
    fi
    [ "$bad" = 0 ] || return 1
    return 0
}

# Count lines in $LOG matching an ERE (0 when none).
cnt_re() { grep -aE "$1" "$LOG" 2>/dev/null | wc -l | tr -d ' '; }
cnt_lit() { grep -acE "$1" "$LOG" 2>/dev/null || true; }

run_cell_mode() {
    local pass="${CELL_PASS:-}" tag="${CELL_TAG:-}" n="${CELL_N:-}" k="${CELL_K:-}"
    local ntok="${CELL_NTOK:-}" arms="${CELL_ARMS:-}" sp="${CELL_STORE_PARTS:-}"
    local cp="${CELL_CAST_PARTS:-}" body="${CELL_CAST_BODY:-shipped}"
    local runs="${CELL_RUNS:-20}" warm="${CELL_WARMUP:-5}" bver="${CELL_BITVERIFY:-1}"

    is_tag "$pass" || { echo "[H1492 FAIL] bad CELL_PASS='$pass'" >&2; return 2; }
    is_tag "$tag" || { echo "[H1492 FAIL] bad CELL_TAG='$tag'" >&2; return 2; }
    is_pos_int "$n" && is_pos_int "$k" || { echo "[H1492 FAIL] bad CELL_N/CELL_K ('$n'/'$k')" >&2; return 2; }
    is_pos_int "$sp" && [ "$sp" -le 24 ] || { echo "[H1492 FAIL] bad CELL_STORE_PARTS='$sp' (want 1..24)" >&2; return 2; }
    is_pos_int "$cp" && [ "$cp" -le 24 ] || { echo "[H1492 FAIL] bad CELL_CAST_PARTS='$cp' (want 1..24)" >&2; return 2; }
    case "$body" in shipped|unroll) ;; *) echo "[H1492 FAIL] bad CELL_CAST_BODY='$body'" >&2; return 2 ;; esac
    is_pos_int "$runs" || { echo "[H1492 FAIL] bad CELL_RUNS='$runs'" >&2; return 2; }
    is_uint "$warm" || { echo "[H1492 FAIL] bad CELL_WARMUP='$warm'" >&2; return 2; }
    is_pos_int "$bver" || { echo "[H1492 FAIL] bad CELL_BITVERIFY='$bver'" >&2; return 2; }

    local -a nt_req=()
    local _nt _t _toks
    IFS=',' read -r -a nt_req <<<"$ntok"
    [ "${#nt_req[@]}" -gt 0 ] || { echo "[H1492 FAIL] bad CELL_NTOK='$ntok'" >&2; return 2; }
    local expect_n="${#nt_req[@]}" max_ntok=0
    for _nt in "${nt_req[@]}"; do
        is_pos_int "$_nt" || { echo "[H1492 FAIL] bad n_tok '$_nt' in CELL_NTOK='$ntok'" >&2; return 2; }
        [ "$_nt" -gt "$max_ntok" ] && max_ntok="$_nt"
    done

    local a_null=0 a_cast=0 a_dequant=0 a_mme=0 a_store=0 a_chain=0 a_chb=0
    IFS=',' read -r -a _toks <<<"$arms"
    for _t in "${_toks[@]}"; do
        case "$_t" in
            null) a_null=1 ;;
            all) a_null=1; a_cast=1; a_dequant=1; a_mme=1; a_store=1; a_chain=1 ;;
            cast) a_cast=1 ;;
            dequant) a_dequant=1 ;;
            mme) a_mme=1 ;;
            store) a_store=1 ;;
            chain) a_chain=1 ;;
            chain_hbm) a_chb=1 ;;
            *) echo "[H1492 FAIL] bad arm token '$_t' in CELL_ARMS='$arms'" >&2; return 2 ;;
        esac
    done
    local -a TIME_ARMS=() BIT_MODES=()
    [ "$a_null" = 1 ] && TIME_ARMS+=(null)
    [ "$a_cast" = 1 ] && TIME_ARMS+=(cast)
    [ "$a_dequant" = 1 ] && TIME_ARMS+=(dequant)
    [ "$a_mme" = 1 ] && TIME_ARMS+=(mme)
    [ "$a_store" = 1 ] && TIME_ARMS+=(store)
    [ "$a_chain" = 1 ] && TIME_ARMS+=(chain)
    [ "$a_chb" = 1 ] && TIME_ARMS+=(chain_hbm)
    [ "$a_store" = 1 ] && BIT_MODES+=(store)
    [ "$a_chain" = 1 ] && BIT_MODES+=(chain)
    [ "$a_chb" = 1 ] && BIT_MODES+=(chain_hbm)
    if [ "${#TIME_ARMS[@]}" = 0 ]; then
        echo "[H1492 FAIL] CELL_ARMS='$arms' selects no arm" >&2
        return 2
    fi

    pin_check || return 2

    # Clear every inherited gaudi knob, then set the clean base + arm env.
    # (GAUDI_PROF_* matches GAUDI_*, so stale rung env is cleared too.)
    local _k
    for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
        unset "$_k"
    done
    unset GGML_SCHED_DEBUG
    # Pass cache stays at its default (ON; never PASS_CACHE=0); Q8_KXN unset.
    if env | grep -qE '^(GGML_GAUDI_Q8_KXN|GGML_GAUDI_PASS_CACHE|GGML_GAUDI_Q4_KXN_STRIP_ROWS|GAUDI_PROF_DQ_KERNEL|GAUDI_PROF_STRIP_ROWS|GAUDI_PROF_NOVERIFY|GAUDI_PROF_VERIFY_N|GAUDI_PROF_VERIFY_K|GAUDI_PROF_VERIFY_NTOK)='; then
        echo "[H1492 FAIL] forbidden/stale knob still set after clear" >&2
        env | grep -E '^(GGML_GAUDI_Q8_KXN|GGML_GAUDI_PASS_CACHE|GGML_GAUDI_Q4_KXN_STRIP_ROWS|GAUDI_PROF_DQ_KERNEL|GAUDI_PROF_STRIP_ROWS|GAUDI_PROF_NOVERIFY|GAUDI_PROF_VERIFY_N|GAUDI_PROF_VERIFY_K|GAUDI_PROF_VERIFY_NTOK)=' >&2
        return 2
    fi

    local -a ENV=(
        "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        "GGML_GAUDI_LAUNCH=hlthunk"
        "GGML_GAUDI_KERNEL_PATH=$TREE/kernels"
        "GGML_GAUDI_REQUIRE_DEVICE=1"
        "GGML_GAUDI_REQUIRE_LUTS=1"
        "GGML_GAUDI_BATCH=1"
        "GAUDI_PROF_SWEEP=grid"
        "GAUDI_PROF_N=$n"
        "GAUDI_PROF_K=$k"
        "GAUDI_PROF_NTOK=$ntok"
        "GAUDI_PROF_ARMS=$arms"
        "GAUDI_PROF_RUNS=$runs"
        "GAUDI_PROF_WARMUP=$warm"
        "GAUDI_PROF_STORE_PARTS=$sp"
        "GAUDI_PROF_CAST_PARTS=$cp"
        "GAUDI_PROF_BITVERIFY=$bver"
    )
    local store_kern="ggml_cast_f16_to_f32"
    if [ "$body" = unroll ]; then
        ENV+=("GGML_GAUDI_CAST_BODY=unroll")
        store_kern="ggml_cast_f16_to_f32_u4"
    fi

    mkdir -p "$OUT" || { echo "[H1492 FAIL] cannot create $OUT" >&2; return 1; }
    local LOG="$OUT/${pass}_${tag}.log"
    local rc

    {
        echo "=== h1492 rung cell pass=$pass cell=$tag N=$n K=$k n_tok=$ntok arms=$arms store_parts=$sp cast_parts=$cp cast_body=$body runs=$runs warmup=$warm bitverify=$bver $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
        echo "cmd: ./gaudi-bringup q8_strip_profile"
        echo "timeout_s: $TIMEOUT_S"
        for _e in "${ENV[@]}"; do echo "  env $_e"; done
        echo "asset_md5: $( (cd "$TREE" && md5sum $RUNTIME_FILES 2>/dev/null | tr '\r\n' '  ') )"
        echo "--- BEGIN ${pass}_${tag} ---"
    } >"$LOG" 2>&1

    ( cd "$TREE" && timeout "$TIMEOUT_S" env "${ENV[@]}" ./gaudi-bringup q8_strip_profile ) </dev/null >>"$LOG" 2>&1
    rc=$?
    echo "--- END ${pass}_${tag} rc=$rc ---" >>"$LOG"

    if [ "$rc" = 124 ]; then
        echo "[H1492 HANG] pass=$pass cell=$tag rc=124 timeout_s=$TIMEOUT_S log=$LOG"
        return 42
    fi
    if grep -aqE "$FAULT_RE" "$LOG"; then
        local fhit
        fhit="$(grep -aE "$FAULT_RE" "$LOG" | head -1 | tr -d '\r' | tr '\t' ' ' | cut -c1-240)"
        echo "[H1492 FAULT] pass=$pass cell=$tag rc=$rc sample: $fhit log=$LOG"
        return 43
    fi

    local exp_time=$(( expect_n * ${#TIME_ARMS[@]} ))
    local exp_bit=$(( expect_n * ${#BIT_MODES[@]} ))
    local words=$(( n * max_ntok + 320 ))
    local gate_bad=0
    check() { # check <desc> <got> <want>
        if [ "$2" != "$3" ]; then
            echo "[H1492 GATE FAIL] pass=$pass cell=$tag $1: got=$2 want=$3"
            gate_bad=$((gate_bad + 1))
        fi
    }

    check "rung_rc" "$rc" 0
    check "prof_time_lines" "$(cnt_lit '^\[PROF TIME\]')" "$exp_time"
    check "prof_pass_line" "$(cnt_lit "^\[PROF PASS\] cells=${expect_n} refused=0 verified=0$")" 1
    check "prof_regime_line" "$(cnt_re "^\[PROF REGIME\] carrier=scal-pass-in-pass-mme batch_forced=1 batch_wait=words submit=legacy mme_in_pass_ready=1 mme_buffers_fenced=1 mme_sense=ab dtype=fp16 fence=1 allow_resident=0 strip_width=full-M row0=0 kernel_cast=ggml_cast_f32_to_f16 kernel_dequant=dequant_q8_0_f16 kernel_store=${store_kern} cast_body=${body} runs=${runs} warmup=${warm} sweep=grid noverify=0 cast_parts=${cp} store_parts=${sp} bitverify=1$")" 1
    check "prof_dq_line" "$(cnt_re '^\[PROF DQ\] kernel_dequant=dequant_q8_0_f16 verify=skip noverify=0 shape_match=0 verify_ntoks=2$')" 1
    check "prof_refuse_lines" "$(cnt_lit '^\[PROF REFUSE\]')" 0
    check "prof_mme_lines" "$(cnt_lit '^\[PROF MME\]')" 0
    check "prof_sum_lines" "$(cnt_lit '^\[PROF SUM\]')" 0
    check "prof_verify_lines" "$(cnt_lit '^\[PROF VERIFY\]')" 0
    check "prof_bitcheck_total" "$(cnt_lit '^\[Q8PROF BITCHECK\]')" "$exp_bit"

    local nt arm mode
    for nt in "${nt_req[@]}"; do
        check "guard_n${nt}" "$(cnt_re "^\[PROF GUARD\] N=${n} K=${k} n_tok=${nt} mode=auto verdict=(ok|refused) reason=")" 1
        for arm in "${TIME_ARMS[@]}"; do
            check "time_n${nt}_${arm}" "$(cnt_re "^\[PROF TIME\] shape=${n}x${k} N=${n} K=${k} n_tok=${nt} arm=${arm} median=[0-9.]+ min=[0-9.]+ max=[0-9.]+ runs=${runs} warmup=${warm} ok=1$")" 1
        done
    done
    for mode in "${BIT_MODES[@]}"; do
        check "bitcheck_${mode}" "$(cnt_re "^\[Q8PROF BITCHECK\] mode=${mode} store_parts=${sp} cast_parts=${cp} words=${words} bit_diffs=0 guard_bad=0 result=PASS$")" "$expect_n"
    done

    if [ "$gate_bad" != 0 ]; then
        echo "[H1492 GATE FAIL] pass=$pass cell=$tag checks_failed=$gate_bad log=$LOG"
        return 1
    fi

    # Extract the [PROF TIME] rows (all gates passed: bitcheck_pass=1).
    local tmp
    tmp="$(mktemp "${TMPDIR:-/tmp}/h1492rows.XXXXXX")" || { echo "[H1492 FAIL] mktemp failed" >&2; return 1; }
    awk -v tag="$tag" -v pass="$pass" -v sp="$sp" -v cp="$cp" -v body="$body" '
        /^\[PROF TIME\]/ {
            delete v
            for (i = 1; i <= NF; i++) {
                if (index($i, "=") > 0) {
                    split($i, a, "=")
                    v[a[1]] = a[2]
                }
            }
            if (v["n_tok"] != "" && v["arm"] != "" && v["median"] != "" && v["min"] != "" && v["max"] != "") {
                printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t1\n", \
                    tag, pass, v["arm"], v["n_tok"], sp, cp, body, v["median"], v["min"], v["max"]
            }
        }' "$LOG" >"$tmp"

    local nrows
    nrows=$(wc -l <"$tmp" | tr -d ' ')
    if [ "$nrows" != "$exp_time" ]; then
        echo "[H1492 GATE FAIL] pass=$pass cell=$tag parsed_rows=$nrows want=$exp_time log=$LOG"
        rm -f "$tmp"
        return 1
    fi
    if [ ! -s "$ROWS" ] || ! head -n 1 "$ROWS" | grep -q '^cell'; then
        printf 'cell\tpass\tarm\tn_tok\tparts_store\tparts_cast\tcast_body\tmedian_us\tmin_us\tmax_us\tbitcheck_pass\n' >"$ROWS"
    fi
    cat "$tmp" >>"$ROWS"
    cat "$tmp"
    rm -f "$tmp"
    echo "[H1492 CELL OK] pass=$pass cell=$tag rows=$nrows bitcheck_lines=$exp_bit log=$LOG"
    return 0
}

# ---------------------------------------------------------------- stage mode
MAIN_CFGS=(
    "base_shipped:1:1:shipped:store,cast,chain_hbm,chain"
    "base_u4:1:1:unroll:store,cast,chain_hbm,chain"
    "sp4_shipped:4:1:shipped:store,chain_hbm,chain"
    "sp8_shipped:8:1:shipped:store,chain_hbm,chain"
    "sp24_shipped:24:1:shipped:store,chain_hbm,chain"
    "sp4_u4:4:1:unroll:store,chain_hbm,chain"
    "sp8_u4:8:1:unroll:store,chain_hbm,chain"
    "sp24_u4:24:1:unroll:store,chain_hbm,chain"
)
CAST_CFGS=(
    "cp1_shipped:1:1:shipped:cast,chain_hbm"
    "cp4_shipped:1:4:shipped:cast,chain_hbm"
    "cp8_shipped:1:8:shipped:cast,chain_hbm"
    "cp24_shipped:1:24:shipped:cast,chain_hbm"
)
SEC_CFGS=(
    "base_shipped:1:1:shipped:store,cast,chain_hbm,chain"
    "sp8_shipped:8:1:shipped:store,chain_hbm,chain"
    "sp8_u4:8:1:unroll:store,chain_hbm,chain"
    "cp8_shipped:1:8:shipped:cast,chain_hbm"
)

STAGE_CELLS=0

do_cell() { # pass cellname N K NTOK ARMS SP CP BODY RUNS WARMUP
    local pass="$1" cname="$2" n="$3" k="$4" ntok="$5" arms="$6"
    local sp="$7" cp="$8" body="$9" runs="${10}" warm="${11}"
    local rc=0
    echo "[H1492 CELL START] stage=$CUR_STAGE pass=$pass cell=$cname N=$n K=$k n_tok=$ntok arms=$arms store_parts=$sp cast_parts=$cp cast_body=$body runs=$runs warmup=$warm" | tee -a "$STATUS"
    CELL_PASS="$pass" CELL_TAG="$cname" CELL_N="$n" CELL_K="$k" CELL_NTOK="$ntok" CELL_ARMS="$arms" \
        CELL_STORE_PARTS="$sp" CELL_CAST_PARTS="$cp" CELL_CAST_BODY="$body" CELL_RUNS="$runs" CELL_WARMUP="$warm" \
        bash "$SELF" cell
    rc=$?
    STAGE_CELLS=$((STAGE_CELLS + 1))
    if [ "$rc" != 0 ]; then
        echo "STAGE_FAIL stage=$CUR_STAGE pass=$pass cell=$cname rc=$rc cells_done=$STAGE_CELLS" | tee -a "$STATUS"
        echo "[H1492 ABORT] stage=$CUR_STAGE pass=$pass cell=$cname rc=$rc; not launching further cells" >&2
        return "$rc"
    fi
    return 0
}

run_cfg() { # pass N K NTOK RUNS WARMUP spec(name:sp:cp:body:arms)
    local pass="$1" n="$2" k="$3" ntok="$4" runs="$5" warm="$6" spec="$7"
    local cname sp cp body arms
    IFS=':' read -r cname sp cp body arms <<<"$spec"
    do_cell "$pass" "$cname" "$n" "$k" "$ntok" "$arms" "$sp" "$cp" "$body" "$runs" "$warm"
}

run_matrix() { # prefix N K NTOK RUNS WARMUP cfg...
    local prefix="$1" n="$2" k="$3" ntok="$4" runs="$5" warm="$6"
    shift 6
    local -a cfgs=("$@")
    local p i
    for p in 1 2 3; do
        if [ "$p" = 1 ] || [ "$p" = 3 ]; then
            for spec in "${cfgs[@]}"; do
                run_cfg "${prefix}${p}" "$n" "$k" "$ntok" "$runs" "$warm" "$spec" || return $?
            done
        else
            for (( i = ${#cfgs[@]} - 1; i >= 0; i-- )); do
                run_cfg "${prefix}${p}" "$n" "$k" "$ntok" "$runs" "$warm" "${cfgs[$i]}" || return $?
            done
        fi
    done
    return 0
}

run_smoke() { do_cell sm1 base_shipped 17408 5120 "32" "store,chain_hbm" 1 1 shipped 5 2; }
run_main() { run_matrix p 17408 5120 "2,32,128,512" 20 5 "${MAIN_CFGS[@]}"; }
run_cast() { run_matrix c 17408 5120 "2,32,128,512" 20 5 "${CAST_CFGS[@]}"; }
run_secondary() { run_matrix s 5120 17408 "2,32,128,512" 20 5 "${SEC_CFGS[@]}"; }

run_stage_mode() {
    CUR_STAGE="${1:-}"
    case "$CUR_STAGE" in
        smoke|main|cast|secondary|all) ;;
        *) usage; return 2 ;;
    esac
    pin_check || return 2
    mkdir -p "$OUT" || { echo "[H1492 FAIL] cannot create $OUT" >&2; return 1; }
    printf 'cell\tpass\tarm\tn_tok\tparts_store\tparts_cast\tcast_body\tmedian_us\tmin_us\tmax_us\tbitcheck_pass\n' >"$ROWS"
    : >"$STATUS"
    STAGE_CELLS=0
    echo "[H1492 STAGE START] stage=$CUR_STAGE tree=$TREE out=$OUT $(date -u +%FT%TZ)" | tee -a "$STATUS"

    case "$CUR_STAGE" in
        smoke) run_smoke || return $? ;;
        main) run_main || return $? ;;
        cast) run_cast || return $? ;;
        secondary) run_secondary || return $? ;;
        all)
            run_main || return $?
            run_cast || return $?
            run_secondary || return $?
            ;;
    esac

    local tot nrows
    tot=$(wc -l <"$ROWS" | tr -d ' ')
    nrows=$((tot - 1))
    echo "STAGE_OK stage=$CUR_STAGE cells=$STAGE_CELLS rows=$nrows rows_file=$ROWS" | tee -a "$STATUS"
    return 0
}

case "${1:-}" in
    stage) run_stage_mode "${2:-}"; exit $? ;;
    cell) run_cell_mode; exit $? ;;
    *) usage; exit 2 ;;
esac
