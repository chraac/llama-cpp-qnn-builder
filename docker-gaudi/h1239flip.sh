#!/bin/bash
# h1239flip -- the post-flip FLAGLESS verification of the reader-only fused
# residual body (h1239 item 4's flip commit, dev bced337d).
#
# The pre-flip gate (ac0e1b7319) measured the body through the literal "1".
# The flip's own risk is the one h1216 taught: a default-ON parse that the
# flagless transport does not reach (compose hands an UNSET host variable over
# as EMPTY). So this driver leaves the knob exactly as compose delivers it and
# checks (a) the knob's own once-per-process line says ON (default), (b) the
# xr kernel is the one that launches, (c) the token is the candidate's, and
# (d) the greedy text equals the stored pre-any-of-this default (d7a04dbe...).
# It only records; the comparisons are printed for the record.
#
# Parts (one container each; <= 2 x 27B loads per container):
#   A   bench flagless  -> cli untraced flagless                    (2 loads)
#   B   cli traced flagless (-v + Q8_TRACE=1 OP_TRACE=1)            (1 load)
#
# Transport: copy into build_gaudi/, then
#   ./docker-gaudi/run_device.sh --host <h> -- ./h1239flip.sh <rev> A|B
# Usage: ./h1239flip.sh <rev> A|B
set -u

WANT_REV="${1:-}"
PART="${2:-}"
[ -n "$WANT_REV" ] || { echo "usage: $0 <rev> A|B" >&2; exit 1; }
[ -d /mnt/build_gaudi ] || { echo "h1239flip: not in the device container" >&2; exit 1; }
cd /mnt/build_gaudi || exit 1
REV="$(cat build_rev.txt 2>/dev/null || echo unknown)"
case "$REV" in
    "$WANT_REV"*) ;;
    *) echo "h1239flip: build_rev.txt='$REV' does not start with '$WANT_REV' -- refusing (re-sync first)" >&2; exit 1 ;;
esac
case "$PART" in A|B) ;; *) echo "usage: $0 <rev> A|B" >&2; exit 2 ;; esac

OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"; mkdir -p "$OUT" || exit 1
TAG="${H1239FLIP_TAG:-}"          # a re-run suffix; nothing is ever overwritten
LOG="$OUT/h1239flip_${PART}${TAG}.$REV.log"
targets() { case "$PART" in
    A) echo "h1239flip_bench${TAG} h1239flip_cli${TAG}" ;;
    B) echo "h1239flip_trace_stdout${TAG} h1239flip_trace_stderr${TAG}" ;;
esac; }
for t in $(targets) "h1239flip_${PART}${TAG}"; do
    [ -e "$OUT/$t.$REV.log" ] && { echo "h1239flip: $OUT/$t.$REV.log exists -- nothing is overwritten (exit 4)" >&2; exit 4; }
done
: > "$LOG"
export LD_LIBRARY_PATH="/mnt/build_gaudi:${LD_LIBRARY_PATH:-}"
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
# the flagless default: the knob is NOT set here; if a previous lane exported it
# in this shell, unset it so the arm really is the transport's EMPTY.
unset GGML_GAUDI_Q4_XD_IN_PLANE_BIAS

M27=models/Qwen3.8-27B-q4.gguf
PROMPT="The capital of France is"
[ -f "$M27" ] || { echo "h1239flip: $M27 missing" >&2; exit 1; }
[ -f kernels/tpc_func_lut.bin ] && [ -f kernels/tpc_func_lut32.bin ] || { echo "  !! LUT arena incomplete" >&2; exit 1; }
note() { echo "$@" | tee -a "$LOG"; }
cnt() { local n; n=$(grep -aFc -- "$2" "$1" 2>/dev/null); echo "${n:-0}"; }
attest() { grep -aq 'hlthunk launcher: card' "$1" && ! grep -aq 'MOCK launcher' "$1"; }

if [ "$PART" = A ]; then
    bench="$OUT/h1239flip_bench.$REV.log"
    note "== bench flagless (GGML_GAUDI_Q4_XD_IN_PLANE_BIAS unset)  $(date +%H:%M:%S)"
    ./llama-bench -m "$M27" -p 512 -n 64 -r 3 -ngl 99 -lm dio > "$bench" 2>&1; rc=$?
    attest "$bench" || { echo "  !! no attestation / mock in $bench" >&2; exit 1; }
    grep -a -E '\| +(pp512|tg64) +\|' "$bench" | sed 's/^/   /' | tee -a "$LOG"
    [ "$rc" -eq 0 ] || { echo "  !! bench rc=$rc" >&2; exit 1; }

    cli="$OUT/h1239flip_cli${TAG}.$REV.log"
    note "== cli untraced flagless  $(date +%H:%M:%S)"
    ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 --temp 0 -st > "$cli" 2>&1; rc=$?
    attest "$cli" || { echo "  !! no attestation / mock in $cli" >&2; exit 1; }
    note "  cli rc=$rc bytes=$(wc -c < "$cli") log=$cli"
    [ "$rc" -eq 0 ] || exit 1
    note "  untraced disarm proof: 'launch trace:' lines=$(cnt "$cli" 'launch trace:') [gaudi-op] lines=$(cnt "$cli" '[gaudi-op]')"
else
    so="$OUT/h1239flip_trace_stdout${TAG}.$REV.log"; se="$OUT/h1239flip_trace_stderr${TAG}.$REV.log"
    note "== cli traced flagless (-v Q8_TRACE=1 OP_TRACE=1)  $(date +%H:%M:%S)"
    env GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1 \
        ./llama-cli -m "$M27" -c 512 -p "$PROMPT" -n 64 --ignore-eos -ngl 99 --temp 0 -st -v \
        > "$so" 2> "$se" </dev/null; rc=$?
    note "  cli rc=$rc stdout=$(wc -c < "$so") B stderr=$(wc -c < "$se") B"
    grep -aq 'hlthunk launcher: card' "$se" && ! grep -aq 'MOCK launcher' "$se" || { echo "  !! no attestation / mock" >&2; exit 1; }
    [ "$rc" -eq 0 ] || exit 1
    xr=$(cnt "$se" 'launch trace: ggml_gemv_q4_0_blk128bias_xr entry')
    pl=$(cnt "$se" 'launch trace: ggml_gemv_q4_0_blk128bias entry')
    note "  knob line: $(grep -a -m1 'Q4 xd-in-plane BIAS' "$se" | cut -c1-160)"
    note "  trace: blk128bias_xr=$xr blk128bias_plain=$pl"
    note "  knob ON proof: $(grep -aq 'Q4 xd-in-plane BIAS ON (default)' "$se" && echo YES || echo NO)"
    # A trace arm with no launches proves nothing (the first _v run of this part
    # passed with 0/0 because the knobs were not exported): FAIL it here.
    [ "$xr" -gt 0 ] || { echo "  !! trace arm VOID: xr launches = 0 (are Q8_TRACE/OP_TRACE set?)" >&2; exit 1; }
    note "  xr launched: YES / plain zero: $( [ "$pl" -eq 0 ] && echo YES || echo NO)"
    # a gate-shaped merged log for the text tool: stdout is the generated text
    # (the prompt echo and perf line live in stdout under -st), stderr carries the
    # instrumentation the h1246 tool strips itself -- merge stdout first, then the
    # parts of stderr a reader needs are ignored by the extractor.
    cat "$so" > "$OUT/h1239flip_trace_merged${TAG}.$REV.log"
fi
note "[h1239flip $PART] done (27B loads=$([ "$PART" = A ] && echo 2 || echo 1))"
