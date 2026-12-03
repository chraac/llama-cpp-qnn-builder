#!/bin/bash
# decode_guard.sh -- h1262: ONE decode-regression verdict for a ggml-gaudi decode edit.
#
# WHY THIS EXISTS
#   The decode-body engagement gate (launch_census.py, h1249), the token A/B
#   (ship_gate.sh's tg rule, h1243) and the filtered text diff (cli_text_diff.py,
#   h1246) were each run by hand. A lane could quote the census and skip the
#   text, or quote the bench and never prove which body launched. This wrapper
#   runs all three on logs that ALREADY EXIST and returns ONE exit code, so no
#   future decode edit can land without its gate line.
#
# WHAT IT CHECKS (the ship_gate rules, not a new set)
#   census  launch_census.py on every --trace log must exit 0: no ORIGINAL
#           blk128 body (ggml_gemv_q4_0_blk128shuf / _rot / blk128bias) may
#           launch. A trace without `launch trace:` lines proves nothing (rc 2).
#   bench   for every --bench <baseline.log,candidate.log> pair: both logs carry
#           the hlthunk card attestation, no MOCK / FAULT line, and a `| tg64 |`
#           row; delta = candidate / baseline - 1. band = max(2 x pooled sd
#           (percentage), --bar-percent), exactly ship_gate_eval.py's. --mode
#           ship needs delta > band AND non-overlapping 2-sd bands in EVERY
#           order supplied; --mode equal is a neutral change (no loss outside
#           the band; a win is reported, not failed). One pair = one order, noted.
#   text    cli_text_diff.py on every --cli <baseline,candidate> pair must print
#           IDENTICAL. cli_text_diff.py strips ANSI and the [gaudi-...] chatter
#           itself (h1246), so an unfiltered log is the correct input.
#   Every dimension must be supplied and measured. A missing / unparseable input
#   is NOT MEASURED -- never a pass (the h1262 trap: a missing bench row is not
#   a green row).
#
# EXIT (one code; read it from ${PIPESTATUS[0]} after a pipe, never `$?`)
#   0 PASS
#   1 FAIL        bench regression / text DIFFERENT / provenance (MOCK, no
#                 attestation, a fault line)
#   2 NOT MEASURED  a required input is missing or unparseable, or the census
#                 trace proves nothing (launch_census.py exit 2)
#   3 FAIL        an ORIGINAL blk128 body launched -- launch_census.py's own
#                 code, kept as the guard's code so a body regression is
#                 distinguishable from a text/bench one. (The h1262 plan wrote
#                 0/1/2; this is its "exit 3 planted into the verdict", with the
#                 census's contract carried through unchanged.)
#   A proven census regression (3) outranks a missing other dimension (2) --
#   the regression is already proven; a census that proves nothing outranks
#   everything (2).
#
# USAGE
#   bash docker-gaudi/tools/decode_guard.sh \
#        --trace <log> [--trace <log> ...] \
#        --bench <baseline.log,candidate.log> [--bench ...] \
#        --cli <baseline.log,candidate.log> [--cli ...] \
#        [--bar-percent 1.2] [--mode ship|equal] [--logs DIR]
#     Relative paths resolve against --logs (default run_logs/gaudi/device).
#     Repeat --bench to supply both orders (order 1 baseline->candidate, order 2
#     candidate->baseline -- the per-pair delta is symmetric; the order only
#     labels the container).
#   bash docker-gaudi/tools/decode_guard.sh --selftest [--logs DIR]
#     Four h1262 fixtures plus two extras, each on the real logs (the text plant
#     and the MOCK plant on temp copies): the 1B PASS (87/34, 136.86), the 27B
#     PASS, the known census plant (233, exit 3), a one-character text plant
#     (exit 1), a missing bench row (exit 2), a MOCK bench log (exit 1).
#
# A trace needs GGML_GAUDI_Q8_TRACE=1 + GGML_GAUDI_OP_TRACE=1 and -v (the
# driver h1250_flagless.sh takes it); a bench log is llama-bench -n 64.
set -u

_self="${BASH_SOURCE[0]}"
_script_dir="$(cd "$(dirname "$_self")" &>/dev/null && pwd)"
_self="$_script_dir/$(basename "$_self")"
_census="$_script_dir/launch_census.py"
_textdiff="$_script_dir/cli_text_diff.py"
LOGS="$_script_dir/../../run_logs/gaudi/device"
PY=""

_resolve_py() {
    if [ -n "${PYTHON:-}" ]; then printf '%s' "$PYTHON"; return 0; fi
    local cand
    for cand in python3 python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys" >/dev/null 2>&1; then
            printf '%s' "$cand"; return 0
        fi
    done
    return 1
}

_usage() { sed -n '/^# USAGE$/,/^# A trace/p' "$0" | sed 's/^# \{0,1\}//'; }

# strip ANSI CSI, the mojibake U+00C2 before a UTF-8 ±, and CRLF
_clean() { sed -e 's/\x1b\[[0-9;]*m//g' -e 's/\xc3\x82//g' "$1" | tr -d '\r'; }

_resolve() { # a path as given, else under $LOGS, else as given (the caller reports missing)
    if [ -f "$1" ]; then printf '%s' "$1"
    elif [ -f "$LOGS/$1" ]; then printf '%s' "$LOGS/$1"
    else printf '%s' "$1"; fi
}

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|completion STALLED|Device or resource busy|hlthunk_device_memory_alloc failed'

_prov() { # path -> ok | missing | fault: <why>
    [ -f "$1" ] || { printf 'missing'; return; }
    grep -aq '\[gaudi-device\] hlthunk launcher: card' "$1" \
        || { printf 'fault: no hlthunk card attestation'; return; }
    if grep -aq '\[gaudi-device\] MOCK launcher' "$1"; then printf 'fault: MOCK launcher'; return; fi
    if grep -aqE "$FAULT_RE" "$1"; then
        printf 'fault: %s' "$(grep -am1 -E "$FAULT_RE" "$1" | cut -c1-72)"; return
    fi
    printf 'ok'
}

_content_rev() { # path kind -> rev or empty
    case "$2" in
        bench) _clean "$1" | sed -nE 's/^build:[[:space:]]*([0-9a-f]{7,40}).*/\1/p' | head -1 ;;
        cli)   _clean "$1" | sed -nE 's/^build[[:space:]]*:[[:space:]]*(b[0-9]+-)?([0-9a-f]{7,40}).*/\2/p' | head -1 ;;
    esac
}

_bench_stat() { # log -> "mean sd"; rc 1 when there is no parseable | tg64 | row
    local line stat nums
    [ -f "$1" ] || return 1
    line="$(_clean "$1" | grep -a '^|' | grep -aE '\|[[:space:]]*tg64[[:space:]]*\|' | tail -1)"
    [ -n "$line" ] || return 1
    stat="$(printf '%s\n' "$line" | awk -F'|' '{v=""; for(i=1;i<=NF;i++){x=$i; gsub(/^[ \t\r]+|[ \t\r]+$/,"",x); if(x!="") v=x} print v}')"
    nums="$(printf '%s' "$stat" | grep -aoE '[0-9]+([.][0-9]+)?' | head -2 | tr '\n' ' ')"
    # shellcheck disable=SC2086
    set -- $nums
    [ $# -eq 2 ] || return 1
    printf '%s %s' "$1" "$2"
}

_bench_calc() { # bm bs cm cs bar mode -> "delta band nonover verdict"
    awk -v bm="$1" -v bs="$2" -v cm="$3" -v cs="$4" -v bar="$5" -v mode="$6" 'BEGIN{
        d=(cm/bm-1)*100; rb=bs/bm*100; rc=cs/cm*100
        pooled=sqrt(rb*rb+rc*rc); band=2*pooled; if (band < bar) band=bar
        nonover=((cm-2*cs) > (bm+2*bs)) ? 1 : 0
        if (mode=="equal") {
            if (d < -band) v="LOSS"; else if (d > band) v="WIN"; else v="FLAT"
        } else {
            if (d < -band) v="LOSS"; else if (d > band && nonover) v="WIN"; else v="FLAT"
        }
        printf "%.4f %.4f %d %s\n", d, band, nonover, v
    }'
}

# ------------------------------------------------------------------- guard ---

ROWS=()
TRACES=() BENCH=() CLIS=()
BAR=1.2
MODE=ship
CENSUS_UNPROVEN=0 CENSUS_ORIG=0
BENCH_UNPROVEN=0 BENCH_FAIL=0
TEXT_UNPROVEN=0 TEXT_FAIL=0
PROV_FAIL=0
NP=0
ROW() { ROWS+=("$1"); }

_guard_census() {
    local trace out rc xp bias orig gate status
    trace="$(_resolve "$1")"
    out="$("$PY" -I "$_census" "$trace" --limit 0 2>&1)"; rc=$?
    if [ "$rc" -eq 2 ] || ! printf '%s\n' "$out" | grep -qa '^GATE original-blk128-body'; then
        CENSUS_UNPROVEN=1
        ROW "$(printf '  census  %-52s  NOT PROVEN (no launch-trace lines; take it with Q8_TRACE+OP_TRACE and -v)' "$(basename "$trace")")"
        return
    fi
    xp="$(printf '%s\n' "$out" | awk '$3=="1" && /blk128shuf_xp/ {print $1; exit}')"
    bias="$(printf '%s\n' "$out" | awk '$3=="1" && /blk128bias_xr/ {print $1; exit}')"
    orig="$(printf '%s\n' "$out" | awk '/^GATE original-blk128-body/ {print $4; exit}')"
    gate="$(printf '%s\n' "$out" | awk '/^GATE original-blk128-body/ {print $NF; exit}')"
    if [ "$rc" -eq 3 ]; then
        CENSUS_ORIG=$((CENSUS_ORIG + orig))
        status="FAIL"
    else
        status="PASS"
    fi
    ROW "$(printf '  census  %-52s  xp %s / bias_xr %s @ n_tok==1, %s original  GATE %s  -> %s' \
        "$(basename "$trace")" "${xp:-0}" "${bias:-0}" "${orig:-?}" "${gate:-?}" "$status")"
}

_guard_bench() {
    local spec b c pb pc sb sc cb cc cr_b cr_c calc d band nonover v status note base_txt cand_txt
    spec="$1"
    b="$(_resolve "${spec%%,*}")"; c="$(_resolve "${spec#*,}")"
    pb="$(_prov "$b")"; pc="$(_prov "$c")"
    if [ "$pb" = missing ] || [ "$pc" = missing ]; then
        BENCH_UNPROVEN=1
        ROW "$(printf '  bench   %-52s  NOT MEASURED (missing: %s)' "$(basename "$b"),$(basename "$c")" \
            "$([ "$pb" = missing ] && printf '%s' "$(basename "$b")")$([ "$pb" = missing ] && [ "$pc" = missing ] && printf ' and ')$([ "$pc" = missing ] && printf '%s' "$(basename "$c")")")"
        return
    fi
    if [ "$pb" != ok ] || [ "$pc" != ok ]; then
        PROV_FAIL=1
        ROW "$(printf '  bench   %-52s  FAIL (provenance: %s%s%s)' "$(basename "$b"),$(basename "$c")" \
            "$([ "$pb" != ok ] && printf '%s: ' "$(basename "$b")")$([ "$pb" != ok ] && printf '%s' "$pb")$([ "$pb" != ok ] && [ "$pc" != ok ] && printf '; ')$([ "$pc" != ok ] && printf '%s: %s' "$(basename "$c")" "$pc")")"
        return
    fi
    sb="$(_bench_stat "$b")"; sc="$(_bench_stat "$c")"
    if [ -z "$sb" ] || [ -z "$sc" ]; then
        BENCH_UNPROVEN=1
        ROW "$(printf '  bench   %-52s  NOT MEASURED (no | tg64 | row in %s)' "$(basename "$b"),$(basename "$c")" \
            "$([ -z "$sb" ] && printf '%s' "$(basename "$b")")$([ -z "$sb" ] && [ -z "$sc" ] && printf ' and ')$([ -z "$sc" ] && printf '%s' "$(basename "$c")")")"
        return
    fi
    # shellcheck disable=SC2086
    set -- $sb; local bm=$1 bs=$2; set -- $sc; local cm=$1 cs=$2
    calc="$(_bench_calc "$bm" "$bs" "$cm" "$cs" "$BAR" "$MODE")"
    # shellcheck disable=SC2086
    set -- $calc; d=$1; band=$2; nonover=$3; v=$4
    cr_b="$(_content_rev "$b" bench)"; cr_c="$(_content_rev "$c" bench)"
    base_txt="$bm±$bs${cr_b:+@$cr_b}"
    cand_txt="$cm±$cs${cr_c:+@$cr_c}"
    if [ "$MODE" = equal ]; then
        if [ "$v" = LOSS ]; then BENCH_FAIL=1; status="FAIL"; else status="PASS"; fi
    else
        if [ "$v" = WIN ]; then status="PASS"; else BENCH_FAIL=1; status="FAIL"; fi
    fi
    note=""; [ "$NP" -le 1 ] && note=" [1 order]"
    ROW "$(printf '  bench   %-52s  %s -> %s  delta %+.4f %%  band %.4f %%  %s%s  -> %s' \
        "$(basename "$b"),$(basename "$c")" "$base_txt" "$cand_txt" "$d" "$band" "$v" "$note" "$status")"
}

_guard_text() {
    local spec a b pa pb out st shas sha_a sha_b ch_a ch_b status
    spec="$1"
    a="$(_resolve "${spec%%,*}")"; b="$(_resolve "${spec#*,}")"
    pa="$(_prov "$a")"; pb="$(_prov "$b")"
    if [ "$pa" = missing ] || [ "$pb" = missing ]; then
        TEXT_UNPROVEN=1
        ROW "$(printf '  text    %-52s  NOT MEASURED (missing input)' "$(basename "$a"),$(basename "$b")")"
        return
    fi
    if [ "$pa" != ok ] || [ "$pb" != ok ]; then
        PROV_FAIL=1
        ROW "$(printf '  text    %-52s  FAIL (provenance)' "$(basename "$a"),$(basename "$b")")"
        return
    fi
    out="$("$PY" -I "$_textdiff" "$a" "$b" 2>&1)"
    st="$(printf '%s\n' "$out" | grep -aoE '^(IDENTICAL|DIFFERENT)$' | tail -1)"
    if [ -z "$st" ]; then
        TEXT_UNPROVEN=1
        ROW "$(printf '  text    %-52s  NOT MEASURED (cli_text_diff.py printed no verdict)' "$(basename "$a"),$(basename "$b")")"
        return
    fi
    shas="$(printf '%s\n' "$out" | sed -nE 's/^([0-9a-f]{64})[[:space:]]+([0-9]+) chars.*/\1 \2/p')"
    # shellcheck disable=SC2086
    set -- $shas
    if [ $# -ge 4 ]; then sha_a=$1; ch_a=$2; sha_b=$3; ch_b=$4
    elif [ $# -ge 2 ]; then sha_a=$1; ch_a=$2; sha_b=$1; ch_b=$2
    else sha_a="?"; ch_a="?"; sha_b="?"; ch_b="?"; fi
    if [ "$st" = IDENTICAL ]; then status="PASS"; else TEXT_FAIL=1; status="FAIL"; fi
    ROW "$(printf '  text    %-52s  %.16s… %s chars = %.16s… %s chars  %s  -> %s' \
        "$(basename "$a"),$(basename "$b")" "$sha_a" "$ch_a" "$sha_b" "$ch_b" "$st" "$status")"
}

_guard() {
    local i code verdict reason
    for i in "${TRACES[@]}"; do _guard_census "$i"; done
    NP=${#BENCH[@]}
    for i in "${BENCH[@]}"; do _guard_bench "$i"; done
    for i in "${CLIS[@]}"; do _guard_text "$i"; done

    printf 'decode_guard: %d trace(s), %d bench pair(s), %d cli pair(s)  mode=%s bar=%.2f %%  logs=%s\n' \
        "${#TRACES[@]}" "${#BENCH[@]}" "${#CLIS[@]}" "$MODE" "$BAR" "$LOGS"
    for i in "${ROWS[@]}"; do printf '%s\n' "$i"; done

    if [ "$CENSUS_UNPROVEN" -gt 0 ]; then
        code=2; verdict="NOT MEASURED"
        reason="the census trace proves nothing (no launch-trace lines)"
    elif [ "$CENSUS_ORIG" -gt 0 ]; then
        code=3; verdict="FAIL"
        reason="$CENSUS_ORIG ORIGINAL blk128 body launch(es) at n_tok==1 -- the body regression the guard exists for"
    elif [ "$BENCH_UNPROVEN" -gt 0 ] || [ "$TEXT_UNPROVEN" -gt 0 ]; then
        code=2; verdict="NOT MEASURED"
        reason="a required bench/text input is missing or unparseable"
    elif [ "$PROV_FAIL" -gt 0 ] || [ "$BENCH_FAIL" -gt 0 ] || [ "$TEXT_FAIL" -gt 0 ]; then
        code=1; verdict="FAIL"
        reason="$( [ "$PROV_FAIL" -gt 0 ] && printf 'provenance; ' )$( [ "$BENCH_FAIL" -gt 0 ] && printf 'bench; ' )$( [ "$TEXT_FAIL" -gt 0 ] && printf 'text; ' )see the rows"
        reason="${reason%; see the rows}; see the rows"
    else
        code=0; verdict="PASS"
        reason="census: no original body at n_tok==1; bench: no regression; text: IDENTICAL"
    fi
    printf 'VERDICT: %s (exit %d) -- %s\n' "$verdict" "$code" "$reason"
    return "$code"
}

# ---------------------------------------------------------------- selftest ---

ST_CASES=0 ST_FAILS=0
ST_CHECK() { # label want_rc out rc [needle]
    local label="$1" want="$2" out="$3" rc="$4" needle="${5:-}" ok=1
    [ "$rc" -eq "$want" ] || ok=0
    if [ -n "$needle" ] && ! printf '%s' "$out" | grep -qF -- "$needle"; then ok=0; fi
    ST_CASES=$((ST_CASES + 1))
    if [ "$ok" -eq 1 ]; then
        printf '  OK   %-42s exit=%s (want %s)%s\n' "$label" "$rc" "$want" \
            "$([ -n "$needle" ] && printf "  ['%s']" "$needle")"
    else
        printf '  FAIL %-42s exit=%s (want %s)%s\n' "$label" "$rc" "$want" \
            "$([ -n "$needle" ] && printf "  ['%s' not found]" "$needle")"
        printf '%s\n' "$out" | sed 's/^/       | /'
        ST_FAILS=$((ST_FAILS + 1))
    fi
}

_selftest() {
    local L="$LOGS" d out rc need=()
    local T1="$L/h1250_flagless_1b_stderr.c16ecb4711.log"
    local B1="$L/h1249_base_1b.430216faf6.log"
    local C1="$L/h1250_flagless_bench1b.c16ecb4711.log"
    local X1="$L/h1249_text_xp.6811c6316b.log"
    local X2="$L/h1249_text_default.6811c6316b.log"
    local T27="$L/h1250_flagless_27b_stderr.c16ecb4711.log"
    local B27="$L/h1249_base_27b.430216faf6.log"
    local C27="$L/h1250_bench_27B_all.fd17540b94.log"
    local Y1="$L/h1237_i4_cli_def.ebcf9fa8d1.log"
    local Y2="$L/h1237_i4_cli_xr.ebcf9fa8d1.log"
    local PLANT="$L/h1234_engage_off.102644a76b.log"
    need=("$T1" "$B1" "$C1" "$X1" "$X2" "$T27" "$B27" "$C27" "$Y1" "$Y2" "$PLANT")
    local f m=0
    for f in "${need[@]}"; do [ -f "$f" ] || { echo "selftest: missing fixture $f" >&2; m=1; }; done
    [ "$m" -eq 0 ] || return 2

    d="$(mktemp -d "${TMPDIR:-/tmp}/decode_guard.XXXXXX")" || return 2

    echo "=== decode_guard.sh --selftest (logs $L) ==="
    echo "-- 1B PASS (census 87/34, bench 136.86, text 03af4adb): expect 0"
    out="$("$BASH" "$_self" --logs "$L" --trace "$T1" --bench "$B1,$C1" --cli "$X1,$X2" 2>&1)"; rc=$?
    ST_CHECK "1B PASS" 0 "$out" "$rc" "xp 87 / bias_xr 34"
    printf '%s' "$out" | grep -qF -- "136.86" || { echo "  FAIL 1B PASS row does not carry 136.86"; ST_FAILS=$((ST_FAILS + 1)); }
    printf '%s' "$out" | grep -qF -- "IDENTICAL" || { echo "  FAIL 1B PASS row does not carry IDENTICAL"; ST_FAILS=$((ST_FAILS + 1)); }

    echo "-- 27B PASS (mode equal: the flip is neutral on 27B): expect 0"
    out="$("$BASH" "$_self" --logs "$L" --trace "$T27" --bench "$B27,$C27" --cli "$Y1,$Y2" \
        --mode equal 2>&1)"; rc=$?
    ST_CHECK "27B PASS (equal)" 0 "$out" "$rc" "GATE (PASS)"

    echo "-- the known census plant h1234_engage_off (233 original at n_tok==1): expect 3"
    out="$("$BASH" "$_self" --logs "$L" --trace "$PLANT" --bench "$B1,$C1" --cli "$X1,$X2" 2>&1)"; rc=$?
    ST_CHECK "census plant (233)" 3 "$out" "$rc" "233 original"

    echo "-- one character of the candidate text changed: expect 1"
    cp "$X2" "$d/cli_plant.log" && sed -i 's/Paris\./Parsi./' "$d/cli_plant.log"
    out="$("$BASH" "$_self" --logs "$L" --trace "$T1" --bench "$B1,$C1" --cli "$X1,$d/cli_plant.log" 2>&1)"; rc=$?
    ST_CHECK "text plant (one character)" 1 "$out" "$rc" "DIFFERENT"

    echo "-- a bench log with no | tg64 | row is NOT MEASURED: expect 2"
    out="$("$BASH" "$_self" --logs "$L" --trace "$T1" --bench "$B1,$T1" --cli "$X1,$X2" 2>&1)"; rc=$?
    ST_CHECK "missing bench row" 2 "$out" "$rc" "NOT MEASURED"

    echo "-- a MOCK bench log is not a measurement: expect 1"
    cp "$C1" "$d/mock_bench.log"
    { echo '[gaudi-device] MOCK launcher'; cat "$C1"; } > "$d/mock_bench.log"
    out="$("$BASH" "$_self" --logs "$L" --trace "$T1" --bench "$B1,$d/mock_bench.log" --cli "$X1,$X2" 2>&1)"; rc=$?
    ST_CHECK "MOCK bench log" 1 "$out" "$rc" "MOCK launcher"

    rm -rf "$d"
    if [ "$ST_FAILS" -ne 0 ]; then
        echo "selftest: FAIL ($ST_FAILS of $ST_CASES rows)"
        return 1
    fi
    echo "selftest: PASS ($ST_CASES/$ST_CASES rows: 1B/27B PASS, census plant 3, text plant 1, missing row 2, MOCK 1)"
    return 0
}

# -------------------------------------------------------------------- main ---

case "${1:-}" in
    --selftest)
        shift
        while [ $# -gt 0 ]; do
            case "$1" in
                --logs) LOGS="$2"; shift 2 ;;
                *) echo "decode_guard --selftest: unknown option '$1'" >&2; exit 2 ;;
            esac
        done
        LOGS="$(cd "$LOGS" 2>/dev/null && pwd || printf '%s' "$LOGS")"
        PY="$(_resolve_py)" || { echo "decode_guard: no working python3/python (set PYTHON=...)" >&2; exit 2; }
        _selftest
        exit $?
        ;;
    -h|--help) _usage; exit 0 ;;
    '') _usage >&2; exit 2 ;;
esac

while [ $# -gt 0 ]; do
    case "$1" in
        --trace) TRACES+=("$2"); shift 2 ;;
        --bench)
            case "$2" in *,*) ;; *) echo "decode_guard --bench: want <baseline.log,candidate.log>, got '$2'" >&2; exit 2 ;; esac
            BENCH+=("$2"); shift 2 ;;
        --cli)
            case "$2" in *,*) ;; *) echo "decode_guard --cli: want <baseline.log,candidate.log>, got '$2'" >&2; exit 2 ;; esac
            CLIS+=("$2"); shift 2 ;;
        --bar-percent) BAR="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        --logs) LOGS="$2"; shift 2 ;;
        *) echo "decode_guard: unknown option '$1'" >&2; _usage >&2; exit 2 ;;
    esac
done

case "$MODE" in ship|equal) ;; *) echo "decode_guard --mode: want ship|equal, got '$MODE'" >&2; exit 2 ;; esac

if [ "${#TRACES[@]}" -eq 0 ] || [ "${#BENCH[@]}" -eq 0 ] || [ "${#CLIS[@]}" -eq 0 ]; then
    echo "decode_guard: needs at least one --trace, one --bench and one --cli (a missing dimension is not a pass)" >&2
    _usage >&2
    exit 2
fi

LOGS="$(cd "$LOGS" 2>/dev/null && pwd || printf '%s' "$LOGS")"
PY="$(_resolve_py)" || { echo "decode_guard: no working python3/python (set PYTHON=...)" >&2; exit 2; }
[ -f "$_census" ] || { echo "decode_guard: $_census not found" >&2; exit 2; }
[ -f "$_textdiff" ] || { echo "decode_guard: $_textdiff not found" >&2; exit 2; }

_guard
exit $?
