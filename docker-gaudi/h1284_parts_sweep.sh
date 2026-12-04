#!/bin/bash
# h1284 item 1 -- the 27B decode-partitions token table at the tip.
# Runs INSIDE the device container, cwd /mnt/build_gaudi (the h1238d/h1239/h1250
# `run_device.sh -- ./h1284_parts_sweep.sh <rev> <part>` form). It records; the
# table is the result (this is not an A/B and does not call ship_gate).
#
# REGIME (the plan's item 1): 27B Q4_0 models/Qwen3.8-27B-q4.gguf,
#   llama-bench -m $M27 -p 0 -n 64 -r 5 -ngl 99 -nkvo 1 -lm dio
# product (pass cache ON = the compose default), FLAGLESS EXCEPT THE ARM'S ONE
# KNOB: every inherited GGML_GAUDI_* is removed (`env -u` each) and the harness
# re-adds only the product env KERNEL_PATH / REQUIRE_LUTS / LAUNCH / PASS_CACHE
# (the same four h1251's ladder documents; they are not an arm diff). The
# `default` arm then sets NO knob at all; a numbered arm sets only
# GGML_GAUDI_DECODE_PARTS=<n> (the decode-only hint, cols <= 1).
#
# ARMS / ORDERS (pre-registered):
#   A = default 8 12 16 18 24      B = 24 18 16 12 8 default
# ONE PROCESS PER ARM, <= 2 x 27B loads per container invocation (the card host
# has 14 GB; the 15.7 GB file is loaded through the device path):
#   A1 = default 8    A2 = 12 16    A3 = 18 24        (order A, 3 containers)
#   B1 = 24 18        B2 = 16 12    B3 = 8 default    (order B, 3 containers)
#   T  = default 24  text check ONLY (llama-cli, 1 container, 2 loads)
# = 14 model loads in 7 container invocations.
#
# TEXT CHECK (plan: default and 24 only; filtered sha must be identical):
#   llama-cli -m $M27 -c 512 -p "The capital of France is" -n 64 --ignore-eos
#             -ngl 99 --temp 0 -st
# The body between the prompt echo and the `[ Prompt:` perf line is hashed after
# the validated clean(): ANSI CSI and `[gaudi-...]` chatter (incl. MID-LINE) are
# stripped first -- a raw compare reads DIFFERENT on identical text (h1234/h1246).
# The stored 27B reference is the 64-TOKEN greedy text, sha256 d7a04dbe..., 261
# chars (a 16-token run is ~65 chars and cannot reproduce it); H1284_TEXT_N
# overrides -n. The text_sha() below is build_check/h1237/i4_census/filter_cli.py
# clean() + docker-gaudi/tools/cli_text_diff.py extract(), verbatim regexes
# (the tool itself is not mounted in the device container; h1248 embeds it the
# same way). The gate is default == p24; the reference prefix/chars are recorded.
#
# READOUT (this driver only records):
#   one ARM line per bench arm: full command + env diff + tg64 mean <sd> (t/s)
#   + token_ms = 1000 / t/s + log. The caller puts the A and B cells side by side.
# Pre-registered expectations, NOT gates: 16 == 12 (launcher identity); 24 is a
# loss (h1238 -2.00/-1.89 %); 12 vs 8 is the open cell (h1229 +1.9-2.5 % old body).
#
# FAULT STOP: the first hard-fault string (the plan's list) or a non-zero
# llama-bench/llama-cli exit (or a missing card attestation / tg64 row) prints
# the offending lines and STOPS: no retry, no next arm.
#
# NO OVERWRITE: every log is <name>.<rev>[.<H1284_TAG>].log. If any log this
# part would write already exists the driver REFUSES before running anything
# and tells the caller to pass a fresh H1284_TAG.
#
# TEST SEAM (defaults keep the card behaviour): H1284_TREE=/mnt/build_gaudi,
# H1284_OUT=${RUN_LOG_PATH:-/mnt/run_logs}/gaudi, H1284_NO_WAIT=1 (skip the
# host-quiet wait). The card run sets none of them; the card-free dry run
# points the paths at a stub tree and skips the wait.
#
# Usage: ./h1284_parts_sweep.sh <rev> A1|A2|A3|B1|B2|B3|T
#   (copy this file into build_gaudi/ first: run_device.sh ships build_gaudi/ only.)
set -u

WANT_REV="${1:-}"; PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> A1|A2|A3|B1|B2|B3|T   (build_rev.txt must start with <rev>)" >&2; exit 1; }
case "$PART" in
    A1|A2|A3|B1|B2|B3|T) ;;
    *) echo "h1284: bad part '$PART' (A1|A2|A3|B1|B2|B3|T)" >&2; exit 2 ;;
esac

TREE="${H1284_TREE:-/mnt/build_gaudi}"
[ -d "$TREE" ] || { echo "h1284: not in the device container (no $TREE)" >&2; exit 1; }
cd "$TREE" || exit 1
REV="$(cat build_rev.txt 2>/dev/null | tr -d '\r\n' || echo unknown)"
case "$REV" in
    "$WANT_REV"*) ;;
    *) echo "h1284: build_rev.txt='$REV' does not start with '$WANT_REV' -- refusing (re-sync first)" >&2; exit 1 ;;
esac

OUT="${H1284_OUT:-${RUN_LOG_PATH:-/mnt/run_logs}/gaudi}"
mkdir -p "$OUT" || exit 1
TAG="${H1284_TAG:-}"
TAGSUF=""; [ -n "$TAG" ] && TAGSUF=".$TAG"
LOG="$OUT/h1284_${PART}.$REV$TAGSUF.log"

M27=models/Qwen3.8-27B-q4.gguf
BENCH_ARGS=(-p 0 -n 64 -r 5 -ngl 99 -nkvo 1 -lm dio)
CLI_PROMPT="The capital of France is"
TEXT_N="${H1284_TEXT_N:-64}"        # 64 reproduces d7a04dbe/261 (see header)
REF_SHA_PREFIX="d7a04dbe"
REF_CHARS=261
# the plan's hard-fault list, verbatim
FAULT_RE='tpc_hbw_rresp_err|AXI|CS [0-9]+ not completed|submit_at: ioctl failed|Device or resource busy|no usable device|alloc failed|page fault'

# ---- arms -------------------------------------------------------------------
case "$PART" in
    A1) ARMS=(default p8) ;;
    A2) ARMS=(p12 p16) ;;
    A3) ARMS=(p18 p24) ;;
    B1) ARMS=(p24 p18) ;;
    B2) ARMS=(p16 p12) ;;
    B3) ARMS=(p8 default) ;;
    T)  ARMS=(default p24) ;;
esac
arm_parts() {   # <arm> -> "" (default) or the DECODE_PARTS value
    case "$1" in
        default) echo "" ;;
        p8)  echo 8 ;;
        p12) echo 12 ;;
        p16) echo 16 ;;
        p18) echo 18 ;;
        p24) echo 24 ;;
        *) return 1 ;;
    esac
}
arm_envdiff() { # <arm> -> the one-knob diff vs the flagless default
    local p; p="$(arm_parts "$1")" || { echo '(unknown arm)'; return 0; }
    if [ -z "$p" ]; then
        echo '(none; flagless default -- no arm knob)'
    else
        echo "+GGML_GAUDI_DECODE_PARTS=$p"
    fi
}

# ---- product env ------------------------------------------------------------
# every inherited GGML_GAUDI_* (and the transport override) is removed; the
# harness re-adds only the four product variables. An inherited value must not
# turn a default arm into an arm, so the `-u` list is built from the live env.
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
BASE_ENV=(GGML_GAUDI_KERNEL_PATH="$TREE/kernels" GGML_GAUDI_REQUIRE_LUTS=1 \
          GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1)
RUN_ENV=()
arm_env() { # <arm>: RUN_ENV = inherited-unset + product env + this arm's one knob
    RUN_ENV=("${UNSET_ARGS[@]}" "${BASE_ENV[@]}")
    local p; p="$(arm_parts "$1")" || return 1
    [ -n "$p" ] && RUN_ENV+=("GGML_GAUDI_DECODE_PARTS=$p")
    return 0
}

BENCH_CMD=(./llama-bench -m "$M27" "${BENCH_ARGS[@]}")
CLI_CMD=(./llama-cli -m "$M27" -c 512 -p "$CLI_PROMPT" -n "$TEXT_N" \
         --ignore-eos -ngl 99 --temp 0 -st)

# ---- helpers ----------------------------------------------------------------
note() { echo "$@" | tee -a "$LOG"; }
load1() { awk '{print $1}' /proc/loadavg; }
stamp() { echo "host: load $(load1) (5m $(awk '{print $2}' /proc/loadavg) 15m $(awk '{print $3}' /proc/loadavg))  $(grep MemAvailable /proc/meminfo)"; }
wait_clean() { [ "${H1284_NO_WAIT:-0}" = 1 ] && return 0; local i=0 max="${1:-24}" l; while [ "$i" -lt "$max" ]; do l=$(load1); awk "BEGIN{exit !($l < 1.0)}" && return 0; sleep 5; i=$((i+1)); done; return 1; }
md5of() { md5sum "$1" 2>/dev/null | awk '{print $1}'; }
size_of() { stat -c %s "$1" 2>/dev/null || echo MISSING; }
strip_ansi() { sed -E 's/\x1b\[[0-9;]*m//g' "$1"; }
tg64_of() { strip_ansi "$1" | grep -a 'tg64' | grep -aoE '[0-9]+\.[0-9]+ ± [0-9]+\.[0-9]+' | tail -1; }
token_ms() { awk -v t="$1" 'BEGIN { if (t+0 > 0) printf "%.3f", 1000/t; else print "NA" }'; }

claim_logs() {  # <path>...: refuse rather than overwrite; name the fresh-tag fix
    local f
    for f in "$@"; do
        if [ -e "$f" ]; then
            echo "h1284: REFUSING: log already exists: $f" >&2
            echo "h1284: pass a fresh tag (H1284_TAG=<new>) -- it is appended to every log name; nothing was run" >&2
            exit 1
        fi
    done
}

lut_gate() {
    [ -s "$TREE/kernels/tpc_func_lut.bin" ] && [ -s "$TREE/kernels/tpc_func_lut32.bin" ] \
        || { echo "  !! LUT arena incomplete in $TREE/kernels -- refusing a model load (h525)" >&2; exit 1; }
}

attest() {  # <log>: a MOCK or a missing card line is not a measurement
    local log=$1 line
    line="$(grep -am1 '\[gaudi-device\] hlthunk launcher: card' "$log")"
    [ -n "$line" ] || { note "   !! no 'hlthunk launcher: card' attestation"; return 1; }
    grep -aq '\[gaudi-device\] MOCK launcher' "$log" && { note "   !! MOCK launcher"; return 1; }
    note "   ATTEST $line"
    return 0
}
fault_gate() {  # <log>
    local log=$1
    grep -aqE "$FAULT_RE" "$log" || return 0
    note "   !! hard-fault string in $(basename "$log")"
    return 1
}

stop_dump() {   # <log> <reason>: print the offending lines; the caller returns 1
    local log=$1 reason=$2
    note "!! h1284 STOP [$PART]: $reason -- no retry, no next arm"
    note "   offending lines from $(basename "$log"):"
    { grep -aEm3 "$FAULT_RE" "$log" 2>/dev/null || true
      tail -n 8 "$log" 2>/dev/null || true; } | sed 's/^/     /' | tee -a "$LOG"
}

header() {
    note "== h1284 item 1 (27B decode-partitions token table) rev=$REV part=$PART container=$(hostname 2>/dev/null || echo container) tag=${TAG:-<none>} =="
    note "   build_rev.txt = $REV"
    note "   model         = $M27 $(size_of "$M27") B"
    note "   binaries      = llama-bench md5=$(md5of ./llama-bench) llama-cli md5=$(md5of ./llama-cli) libggml-gaudi.so md5=$(md5of ./libggml-gaudi.so) test-backend-ops md5=$(md5of ./test-backend-ops)"
    note "   LUT           = tpc_func_lut.bin $(size_of kernels/tpc_func_lut.bin) B md5=$(md5of kernels/tpc_func_lut.bin) tpc_func_lut32.bin $(size_of kernels/tpc_func_lut32.bin) B md5=$(md5of kernels/tpc_func_lut32.bin)"
    note "   bench regime  = ./llama-bench -m $M27 ${BENCH_ARGS[*]}  (pass cache ON = compose default)"
    note "   text regime   = ./llama-cli -m $M27 -c 512 -p \"$CLI_PROMPT\" -n $TEXT_N --ignore-eos -ngl 99 --temp 0 -st"
    note "   harness env   = GGML_GAUDI_KERNEL_PATH=$TREE/kernels GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_PASS_CACHE=1 (product, not an arm diff)"
    note "   inherited GGML_GAUDI_* removed: $(( $(printf '%s\n' "${UNSET_ARGS[@]}" | grep -c '^-u$') - 1 )) vars (+GAUDI_SUBMIT)"
    note "   orders        A = default 8 12 16 18 24 | B = 24 18 16 12 8 default"
    case "$PART" in
        A1|A2|A3|B1|B2|B3) note "   this part     $PART = ${ARMS[*]} (order ${PART:0:1}, container ${PART:1}/3)" ;;
        T)  note "   this part     T = text check default vs p24 (2 llama-cli loads)" ;;
    esac
    note "   env at entry  = $(env | grep -E '^(GGML_GAUDI_|GAUDI_)' | sort | tr '\n' ' ' | cut -c1-500)"
}

bench_arm() {   # <arm>: ONE 27B load
    local arm=$1 log rc tg mean sd ms
    arm_env "$arm" || { note "!! h1284: unknown arm '$arm'"; return 1; }
    log="$OUT/h1284_bench_${PART}_${arm}.$REV$TAGSUF.log"
    wait_clean 24 || note "   (host not quiet after 120 s -- loading anyway, recorded)"
    note "== bench $arm [$PART] $(stamp)"
    note "   envdiff: $(arm_envdiff "$arm")"
    note "   CMD: env ${RUN_ENV[*]} ${BENCH_CMD[*]}"
    env "${RUN_ENV[@]}" "${BENCH_CMD[@]}" > "$log" 2>&1
    rc=$?
    note "   RUN rc=$rc log=$log  $(stamp)"
    if [ "$rc" -ne 0 ]; then stop_dump "$log" "bench $arm exited rc=$rc"; return 1; fi
    attest "$log" || { stop_dump "$log" "no card attestation"; return 1; }
    fault_gate "$log" || { stop_dump "$log" "hard-fault string"; return 1; }
    tg="$(tg64_of "$log")"
    if [ -z "$tg" ]; then stop_dump "$log" "no tg64 row (rc=0)"; return 1; fi
    mean="${tg%% *}"; sd="${tg##* }"; ms="$(token_ms "$mean")"
    note "ARM $arm part=$PART rev=$REV envdiff=\"$(arm_envdiff "$arm")\" tg64=\"$tg\" t/s token_ms=$ms cmd=\"env ${RUN_ENV[*]} ${BENCH_CMD[*]}\" log=$(basename "$log")"
    note "   $(strip_ansi "$log" | grep -am1 '^build:' || echo 'build: (none)')"
    note "   census: $(grep -am1 '\[gaudi-timing\] --- L10 census:' "$log" | sed 's/.*submitted/submitted/;s/ ---//' || true)"
    return 0
}

text_sha() {    # <log> -> "<sha256[:16]> <chars>"  (filter_cli.py clean + cli_text_diff.py extract)
    python3 -I - "$1" "$CLI_PROMPT" <<'PY'
import hashlib, re, sys
path, prompt = sys.argv[1], sys.argv[2]
s = open(path, encoding="utf-8", errors="replace").read()
# build_check/h1237/i4_census/filter_cli.py clean()
s = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s)
s = re.sub(r"\[gaudi-[^\n]*\n?", "", s)          # cache/timing lines, incl. mid-line
s = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", s)
# docker-gaudi/tools/cli_text_diff.py extract()
lines = s.splitlines()
start = next((i for i, l in enumerate(lines) if l.strip() == "> " + prompt), None)
if start is None:
    start = next((i for i, l in enumerate(lines) if l.strip().endswith(prompt)), None)
end = None
if start is not None:
    end = next((i for i, l in enumerate(lines) if i > start and l.lstrip().startswith("[ Prompt:")), None)
body = [l.rstrip() for l in lines[start + 1:end]] if (start is not None and end is not None) else []
while body and not body[0]:
    body.pop(0)
while body and not body[-1]:
    body.pop()
t = "\n".join(body)
print(f"{hashlib.sha256(t.encode('utf-8')).hexdigest()[:16]} {len(t)}")
PY
}

cli_arm() {     # <arm>: ONE 27B load (greedy text)
    local arm=$1 log rc
    arm_env "$arm" || { note "!! h1284: unknown arm '$arm'"; return 1; }
    log="$OUT/h1284_cli_${arm}.$REV$TAGSUF.log"
    wait_clean 24 || note "   (host not quiet after 120 s -- loading anyway, recorded)"
    note "== cli $arm [T] $(stamp)"
    note "   envdiff: $(arm_envdiff "$arm")"
    note "   CMD: env ${RUN_ENV[*]} ${CLI_CMD[*]}"
    env "${RUN_ENV[@]}" "${CLI_CMD[@]}" > "$log" 2>&1
    rc=$?
    note "   RUN rc=$rc log=$log  $(stamp)"
    if [ "$rc" -ne 0 ]; then stop_dump "$log" "cli $arm exited rc=$rc"; return 1; fi
    attest "$log" || { stop_dump "$log" "no card attestation"; return 1; }
    fault_gate "$log" || { stop_dump "$log" "hard-fault string"; return 1; }
    note "   $(strip_ansi "$log" | grep -aE 'Prompt: .*Generation:' | tail -1 | cut -c1-140)"
    return 0
}

text_part() {
    local sha_d chars_d sha_p chars_p ref out
    command -v python3 >/dev/null 2>&1 \
        || { note "!! h1284: python3 missing in the container (the text filter) -- refusing before any load"; exit 2; }
    cli_arm default || exit 1
    out="$(text_sha "$OUT/h1284_cli_default.$REV$TAGSUF.log")"
    read -r sha_d chars_d <<< "$out"
    if [ -z "${chars_d:-}" ] || [ "$chars_d" -le 0 ]; then
        note "!! h1284 STOP: default text is EMPTY -- refusing to hash it (sha256(\"\") is a constant)"; exit 1
    fi
    cli_arm p24 || exit 1
    out="$(text_sha "$OUT/h1284_cli_p24.$REV$TAGSUF.log")"
    read -r sha_p chars_p <<< "$out"
    if [ -z "${chars_p:-}" ] || [ "$chars_p" -le 0 ]; then
        note "!! h1284 STOP: p24 text is EMPTY -- refusing to hash it"; exit 1
    fi
    ref="MISMATCH"
    case "$sha_d" in "$REF_SHA_PREFIX"*) [ "$chars_d" -eq "$REF_CHARS" ] && ref="MATCH" ;; esac
    note "TEXT default sha=$sha_d chars=$chars_d (stored 27B reference ${REF_SHA_PREFIX}... / ${REF_CHARS} chars: $ref)"
    note "TEXT p24     sha=$sha_p chars=$chars_p"
    if [ "$sha_d" = "$sha_p" ] && [ "$chars_d" = "$chars_p" ]; then
        note "TEXT IDENTICAL (default vs p24; [gaudi-*] INFO lines stripped first, cli_text_diff extract())"
    else
        note "TEXT DIFFERENT (default vs p24) -- the plan's validity gate fails"
        note "!! h1284 STOP: text moved (no retry, no next arm)"
        exit 1
    fi
}

# ---- dispatch ---------------------------------------------------------------
if [ "$PART" = T ]; then
    claim_logs "$OUT/h1284_cli_default.$REV$TAGSUF.log" "$OUT/h1284_cli_p24.$REV$TAGSUF.log" "$LOG"
else
    claim_logs "$OUT/h1284_bench_${PART}_${ARMS[0]}.$REV$TAGSUF.log" \
               "$OUT/h1284_bench_${PART}_${ARMS[1]}.$REV$TAGSUF.log" "$LOG"
fi

[ -x ./llama-bench ] || { echo "h1284: ./llama-bench not executable in $TREE" >&2; exit 1; }
[ -f "$M27" ] || { echo "h1284: missing model $TREE/$M27" >&2; exit 1; }
[ "$PART" = T ] && { [ -x ./llama-cli ] || { echo "h1284: ./llama-cli not executable in $TREE" >&2; exit 1; }; }

lut_gate
header

if [ "$PART" = T ]; then
    text_part
else
    for a in "${ARMS[@]}"; do
        bench_arm "$a" || exit 1
    done
fi
note "[h1284 $PART] done (rev=$REV tag=${TAG:-<none>})"
