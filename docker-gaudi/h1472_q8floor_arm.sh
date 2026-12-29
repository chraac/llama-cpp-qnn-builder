#!/bin/bash
# h1472_q8floor_arm.sh -- one arm of the h1472 Q8_0 strip-floor sweep. Runs
# INSIDE the device container from /mnt/build_gaudi (tree build_gaudi_h1472b,
# rev 6a96d952ca). ONE arm = ONE process = ONE cell.
#
# Stage names:
#   pp<L>_<off|on>_r<1|2>    timed llama-bench cell; L in 64 96 128 160 192
#                            224 256 320 384 512 (full sweep) and 2 4 8 16 32
#                            48 (low-length extension)
#   trace128_off|trace128_on non-timed claim-trace proof at p128 (-r 1)
#   text190_off|text190_on   non-timed greedy-text run (prompt ~190 tokens,
#                            -n 32 --temp 0)
#
# off = GGML_GAUDI_Q8_KXN=0 (TPC Q8 path); on = GGML_GAUDI_Q8_KXN=1 (strip
# forced for every n_tok > 1). The BASE env is exactly the h1472 q8kxn gate
# arm env (GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1 explicit; every
# inherited GGML_GAUDI_*/GAUDI_* knob cleared first); the two routes differ
# ONLY in GGML_GAUDI_Q8_KXN. GGML_GAUDI_CLAIM_TRACE=1 is added on the trace
# arms only. All knobs are set inline on the command's env line (compose
# forwarding is not relied on).
#
# Each arm writes its canonical raw log to
#   ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1472_q8floor/<stage>.<rev>.log
# (fetched by run_device.sh to run_logs/gaudi/device/h1472_q8floor/) and
# prints the same bytes to stdout. Text arms also write
#   <stage>.stdout.txt <stage>.stderr.txt <stage>.txt
# in the same directory.
#
# usage: h1472_q8floor_arm.sh <stage> [out_tag]
set -u
STAGE="${1:-}"
KIND=""
LENGTH=""
KNOB_S=""
REP=""
case "$STAGE" in
    pp*)
        _r="${STAGE#pp}"
        LENGTH="${_r%%_*}"
        _suf="${_r#*_}"
        case "$LENGTH" in 2|4|8|16|32|48|64|96|128|160|192|224|256|320|384|512) ;; *) echo "usage: $0 <stage>" >&2; exit 2 ;; esac
        case "$_suf" in off_r1|on_r1|on_r2|off_r2) ;; *) echo "usage: $0 <stage>" >&2; exit 2 ;; esac
        KIND=bench
        KNOB_S="${_suf%%_*}"
        REP="${_suf##*_r}" ;;
    trace128_off|trace128_on)
        KIND=trace; LENGTH=128; KNOB_S="${STAGE#trace128_}"; REP=1 ;;
    text190_off|text190_on)
        KIND=text; LENGTH=190; KNOB_S="${STAGE#text190_}"; REP=1 ;;
    *)
        echo "usage: $0 <pp<L>_<off|on>_r<1|2>|trace128_off|trace128_on|text190_off|text190_on>" >&2
        exit 2 ;;
esac
case "$KNOB_S" in
    off) KNOB_VAL=0 ;;
    on)  KNOB_VAL=1 ;;
    *) echo "usage: $0 <stage>" >&2; exit 2 ;;
esac

TREE="${H1472Q_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1472b_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 h1477r2_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1472_unknown"
OUT_TAG="$(printf '%s' "${2:-h1472_q8floor}" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$OUT_TAG" ] || OUT_TAG=h1472_q8floor
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/$OUT_TAG"
mkdir -p "$OUT" || exit 1
LOG="$OUT/${STAGE}.${REV}.log"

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
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_BATCH=1"
)
EXTRA_ENV=("GGML_GAUDI_Q8_KXN=$KNOB_VAL")
case "$KIND" in
    trace) EXTRA_ENV+=("GGML_GAUDI_CLAIM_TRACE=1") ;;
esac
MODEL="$TREE/models/Qwen3.8-27B-q8.gguf"
[ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
allenv=("${BASE[@]}" "${EXTRA_ENV[@]}")

# Greedy-text prompt (~190 tokens; ~144 words), identical in both text arms.
PROMPT="Write a short essay about how coastal cities adapt to rising sea levels. Coastal cities around the world face a slow but relentless rise in sea level, and the response has to be practical rather than dramatic. Engineers raise streets, build seawalls, and restore wetlands that absorb storm surges before they reach homes. Planners limit new construction in low-lying districts and move critical facilities such as hospitals and power stations to higher ground. Residents learn evacuation routes, while insurers and municipal budgets slowly adjust to the new risk. The hardest part is not the engineering but the timetable: a seawall built today may be too low in thirty years, yet rebuilding it too early wastes money. Cities that survive well will treat adaptation as a routine public service, paid for steadily, reviewed often, and explained clearly to the people who live behind the walls."

ERR_RE='(^|[^A-Za-z])(FAIL|ERROR)([^A-Za-z]|$)|tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device|alloc failed|allocation failed|host map failed|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|DEVICE FAULT'

TMP="$(mktemp "${TMPDIR:-/tmp}/h1472_q8floor.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT
emit() { printf '%s\n' "$*" >> "$TMP"; }

emit "=== h1472 q8floor $STAGE @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
emit "arm: $STAGE kind=$KIND length=$LENGTH knob=$KNOB_S($KNOB_VAL) rep=$REP"
emit "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
emit "luts_md5: $(md5sum kernels/tpc_func_lut.bin kernels/tpc_func_lut32.bin 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
emit "dq8_obj_md5: $(md5sum kernels/dequant_q8_0_f16_gaudi2.o 2>/dev/null | tr -d '\r')"
emit "model: $MODEL"
for _e in "${allenv[@]}"; do emit "  env $_e"; done
if [ "$KIND" = text ]; then
    emit "prompt_words: $(printf '%s\n' "$PROMPT" | wc -w | tr -d ' ')"
    emit "prompt_chars: $(printf '%s' "$PROMPT" | wc -c | tr -d ' ')"
fi
emit "--- BEGIN $STAGE ---"

rc=0
if [ "$KIND" = text ]; then
    OUTF="$OUT/${STAGE}.stdout.txt"
    ERRF="$OUT/${STAGE}.stderr.txt"
    TEXTF="$OUT/${STAGE}.txt"
    emit "cmd: ./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 32 --temp 0 -ngl 99 -lm dio -st"
    rm -f "$OUTF" "$ERRF" "$TEXTF"
    env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 32 --temp 0 \
        -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF" || rc=$?
    cat "$ERRF" >> "$TMP"
    emit "CLI_RUN tag=$STAGE rc=$rc"
    python3 -I - "$OUTF" "$TEXTF" <<'PY'
import sys
try:
    o = open(sys.argv[1], encoding="utf-8", errors="replace").read()
except OSError:
    o = ""
i = o.find("\n> ")
j = o.find("\n\n[ Prompt:")
resp = o[i + 3:j] if (i >= 0 and j > i) else o
open(sys.argv[2], "w", encoding="utf-8").write(resp)
PY
    if [ -f "$TEXTF" ]; then
        tbytes=$(wc -c < "$TEXTF" | tr -d ' ')
        tsha=$(sha256sum "$TEXTF" | awk '{print $1}')
    else
        tbytes=0
        tsha=missing
    fi
    [ "$tbytes" -eq 0 ] && tempty=yes || tempty=no
    chmod 0644 "$OUTF" "$ERRF" "$TEXTF" 2>/dev/null || true
    if [ "$tempty" = yes ] && [ "$rc" = 0 ]; then rc=9; fi
else
    if [ "$KIND" = trace ]; then
        ARGS=(-p "$LENGTH" -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
    else
        ARGS=(-p "$LENGTH" -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
    fi
    emit "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
    env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null >>"$TMP" 2>&1 || rc=$?
fi

# ------------------------------------------------------------ parse and END
kn_line=$(grep -a '\[gaudi-knobs\]' "$TMP" 2>/dev/null | head -1 | tr -d '\r')
[ -n "$kn_line" ] && kn_present=yes || kn_present=no
kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
err_n=$(grep -acE "$ERR_RE" "$TMP" 2>/dev/null || true); err_n=${err_n:-0}

row=""
row_ts=""
row_spr=""
row_empty=na
case "$KIND" in
    bench)
        row=$(grep -aE "\|[[:space:]]*pp${LENGTH}[[:space:]]*\|" "$TMP" 2>/dev/null | tail -1 | tr -d '\r')
        if [ -n "$row" ]; then
            field=$(printf '%s' "$row" | awk -F'|' '{print $(NF-1)}' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
            row_ts=$(printf '%s' "$field" | awk '{print $1}')
            row_spr=$(printf '%s' "$field" | awk '{print $3}')
        fi
        case "$row_ts" in
            ''|*[!0-9.]*|*.*.*) row_empty=yes; row_ts=""; row_spr="" ;;
            *) row_empty=no ;;
        esac
        if [ "$row_empty" = yes ] && [ "$rc" = 0 ]; then rc=9; fi
        ;;
    trace)
        eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$TMP" 2>/dev/null || true); eng=${eng:-0}
        ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$TMP" 2>/dev/null || true); ref=${ref:-0}
        tot=$(grep -ac 'mme-mulmat seam: Q8 strip' "$TMP" 2>/dev/null || true); tot=${tot:-0}
        reasons=$(grep -a 'mme-mulmat seam: Q8 strip claim refused' "$TMP" 2>/dev/null \
            | sed -E 's/.*refused [^ ]+ \(([^)]*)\).*/\1/' | sort | uniq -c \
            | sed 's/^ *//' | tr '\n' ';' | sed 's/;$//')
        [ -n "$reasons" ] || reasons="(none)"
        ;;
esac

emit "--- END $STAGE rc=$rc ---"
emit "SUMMARY arm=$STAGE kind=$KIND length=$LENGTH knob=$KNOB_VAL rep=$REP rc=$rc"
emit "KNOBS_LINE_PRESENT=$kn_present"
emit "KNOB_TOKEN=$kn_tok"
emit "EXPECT_KNOB_TOKEN=GGML_GAUDI_Q8_KXN=$KNOB_VAL"
emit "ERROR_LINES=$err_n"

case "$KIND" in
    bench)
        emit "RESULT_ROW=$row"
        emit "RESULT_TS=$row_ts"
        emit "RESULT_SPREAD=$row_spr"
        emit "RESULT_EMPTY=$row_empty"
        ;;
    trace)
        emit "TRACE engaged=$eng refused=$ref q8_strip_lines=$tot reasons=$reasons"
        ;;
    text)
        emit "TEXT_FILE tag=$STAGE path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
        emit "TEXT_FILES tag=$STAGE stdout=$OUTF stderr=$ERRF"
        ;;
esac

cp "$TMP" "$LOG" 2>/dev/null || true
chmod 0644 "$LOG" 2>/dev/null || true
cat "$TMP"
exit "$rc"
