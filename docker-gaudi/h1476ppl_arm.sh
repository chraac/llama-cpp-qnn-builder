#!/bin/bash
# h1476ppl_arm.sh -- one arm of the h1476 llama-perplexity strip-vs-TPC check.
# Runs INSIDE the device container from /mnt/build_gaudi (the card host's
# single build slot). ONE invocation = ONE process = ONE arm.
#
# Why: the Q8_0 prefill strip route (dequant to f16, then an MME f16 GEMM) is
# the default above 256 tokens. A greedy-text pair at ~190 tokens mismatched
# between the TPC path (GGML_GAUDI_Q8_KXN=0) and the forced strip (=1). This
# check measures llama-perplexity on both routes at c192 (forced) and c512
# (shipped default), same corpus, same binary.
#
# arms:
#   c512_default  -c 512 -b 512, GGML_GAUDI_Q8_KXN unset (shipped AUTO: strip
#                 engages for n_tok > 256, i.e. at 512)
#   c512_tpc      -c 512 -b 512, GGML_GAUDI_Q8_KXN=0 (TPC Q8 path)
#   c192_strip    -c 192 -b 192, GGML_GAUDI_Q8_KXN=1 (forced strip; the length
#                 where the greedy text mismatched)
#   c192_tpc      -c 192 -b 192, GGML_GAUDI_Q8_KXN=0 (TPC Q8 path)
#
# Every arm: llama-perplexity -m <27B Q8> -f <corpus> -c C -b C --chunks 60
# -ngl 99 -lm dio -v, with GGML_GAUDI_BATCH=1 and GGML_GAUDI_CLAIM_TRACE=1
# (correctness run, not a timing one). Every inherited GGML_GAUDI_*/GAUDI_*
# knob is cleared first; all knobs are set inline on the command's env line.
#
# The launcher passes (inside the container, via `env`):
#   H1476PPL_SRC_TREE, H1476PPL_SRC_REV, H1476PPL_EXP_PPL,
#   H1476PPL_EXP_LIB, H1476PPL_EXP_OBJ
# and the arm gates the slot's llama-perplexity / libggml-gaudi.so /
# kernels/dequant_q8_0_f16_gaudi2.o md5s against the expected values before
# spending time on a run. The launcher re-gates from the fetched raw log.
#
# The arm prints its canonical raw log to stdout; the launcher captures it to
#   ${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476ppl/<arm>.<rev>.log
# and fetches it back. The arm FAILS LOUDLY (non-zero rc,
# END rc=9) when the corpus/model is missing, when the tool aborts, when the
# final perplexity line is absent, when the per-chunk count != 60, when the
# knobs line / Q8_KXN token is wrong, or when the Q8 strip ENGAGED count does
# not match the arm's route (must be > 0 in c512_default and c192_strip, 0 in
# the two tpc arms). An empty result is never a pass.
#
# usage: h1476ppl_arm.sh <c512_default|c512_tpc|c192_strip|c192_tpc>
set -u
STAGE="${1:-}"

CTX=""
BATCH=""
KNOB_VALUE=""
EXPECT_KNOB_TOKEN=""
EXPECT_ENGAGED_POSITIVE=0
case "$STAGE" in
    c512_default)
        CTX=512; BATCH=512; KNOB_VALUE="unset"
        EXPECT_KNOB_TOKEN="GGML_GAUDI_Q8_KXN=(unset)"
        EXPECT_ENGAGED_POSITIVE=1 ;;
    c512_tpc)
        CTX=512; BATCH=512; KNOB_VALUE="0"
        EXPECT_KNOB_TOKEN="GGML_GAUDI_Q8_KXN=0"
        EXPECT_ENGAGED_POSITIVE=0 ;;
    c192_strip)
        CTX=192; BATCH=192; KNOB_VALUE="1"
        EXPECT_KNOB_TOKEN="GGML_GAUDI_Q8_KXN=1"
        EXPECT_ENGAGED_POSITIVE=1 ;;
    c192_tpc)
        CTX=192; BATCH=192; KNOB_VALUE="0"
        EXPECT_KNOB_TOKEN="GGML_GAUDI_Q8_KXN=0"
        EXPECT_ENGAGED_POSITIVE=0 ;;
    *)
        echo "usage: $0 <c512_default|c512_tpc|c192_strip|c192_tpc>" >&2
        exit 2 ;;
esac

CHUNKS_EXPECTED=60
TREE="${H1476PPL_TREE:-/mnt/build_gaudi}"
cd "$TREE" || { echo "STOP: tree missing: $TREE" >&2; exit 1; }
DEF_REV="$(head -n 1 h1476ppl_rev.txt 2>/dev/null | tr -d '\r\n')"
[ -n "$DEF_REV" ] || DEF_REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n')"
SRC_TREE="${H1476PPL_SRC_TREE:-build_gaudi_h1476_ppl}"
REV="${H1476PPL_SRC_REV:-$DEF_REV}"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1476ppl_unknown"

MODEL="$TREE/models/Qwen3.8-27B-q8.gguf"
CORPUS="${H1476PPL_CORPUS:-/mnt/run_logs/_card2b_assets/h1363_ppl_corpus.txt}"
CORPUS_SHA_EXPECTED="e06513a4d5384ba24b131297501d55308a289a18ebfd6e443bf40b2f4b86afad"
KOBJ="$TREE/kernels/dequant_q8_0_f16_gaudi2.o"
PPL_BIN="$TREE/llama-perplexity"
ARM_TIMEOUT_S="${H1476PPL_ARM_TIMEOUT_S:-1800}"

# ------------------------------------------------------------ loud preconditions
for f in "$PPL_BIN" "$TREE/libggml-gaudi.so" "$KOBJ" "$MODEL"; do
    if [ ! -f "$f" ]; then
        echo "STOP: required file missing: $f" >&2
        exit 1
    fi
done
if [ ! -f "$CORPUS" ]; then
    echo "STOP: corpus missing: $CORPUS (set H1476PPL_CORPUS)" >&2
    exit 1
fi
if [ ! -s "$CORPUS" ]; then
    echo "STOP: corpus empty: $CORPUS" >&2
    exit 1
fi
CORPUS_SHA="$(sha256sum "$CORPUS" | awk '{print $1}' | tr -d '\r')"
CORPUS_BYTES="$(wc -c < "$CORPUS" | tr -d ' ')"

# ------------------------------------------------------------ md5 gates
GOT_PPL="$(md5sum "$PPL_BIN" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
GOT_LIB="$(md5sum "$TREE/libggml-gaudi.so" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
GOT_OBJ="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
if [ -n "${H1476PPL_EXP_PPL:-}" ] && [ "$GOT_PPL" != "$H1476PPL_EXP_PPL" ]; then
    echo "STOP: slot llama-perplexity md5=$GOT_PPL expected=$H1476PPL_EXP_PPL (slot tree does not match $SRC_TREE)" >&2
    exit 20
fi
if [ -n "${H1476PPL_EXP_LIB:-}" ] && [ "$GOT_LIB" != "$H1476PPL_EXP_LIB" ]; then
    echo "STOP: slot libggml-gaudi.so md5=$GOT_LIB expected=$H1476PPL_EXP_LIB (slot tree does not match $SRC_TREE)" >&2
    exit 20
fi
if [ -n "${H1476PPL_EXP_OBJ:-}" ] && [ "$GOT_OBJ" != "$H1476PPL_EXP_OBJ" ]; then
    echo "STOP: slot dequant object md5=$GOT_OBJ expected=$H1476PPL_EXP_OBJ (slot tree does not match $SRC_TREE)" >&2
    exit 20
fi

# ------------------------------------------------------------ env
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
    "GGML_GAUDI_CLAIM_TRACE=1"
)
EXTRA_ENV=()
case "$KNOB_VALUE" in
    unset) ;;  # shipped default: GGML_GAUDI_Q8_KXN is left UNSET
    *) EXTRA_ENV+=("GGML_GAUDI_Q8_KXN=$KNOB_VALUE") ;;
esac
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})
ARGS=(-m "$MODEL" -f "$CORPUS" -c "$CTX" -b "$BATCH" --chunks "$CHUNKS_EXPECTED" -ngl 99 -lm dio -v)

TMP="$(mktemp "${TMPDIR:-/tmp}/h1476ppl.XXXXXX")" || exit 1
trap 'rm -f "$TMP"' EXIT

{
    echo "=== h1476ppl $STAGE @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
    echo "arm: $STAGE ctx=$CTX batch=$BATCH knob_value=$KNOB_VALUE"
    echo "source_tree: $SRC_TREE"
    echo "source_rev: $REV"
    echo "binary_md5: $(md5sum "$PPL_BIN" "$TREE/libggml-gaudi.so" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
    echo "kernel_obj: $KOBJ"
    echo "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
    echo "model: $MODEL"
    echo "model_bytes: $(wc -c < "$MODEL" | tr -d ' ')"
    echo "corpus: $CORPUS"
    echo "corpus_sha256: $CORPUS_SHA"
    echo "corpus_bytes: $CORPUS_BYTES"
    if [ "$CORPUS_SHA" != "$CORPUS_SHA_EXPECTED" ]; then
        echo "WARN: corpus sha256 $CORPUS_SHA != expected h1363 sha256 $CORPUS_SHA_EXPECTED (same corpus is used in all four arms)"
    fi
    echo "cmd: ./llama-perplexity ${ARGS[*]}"
    for _e in "${allenv[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $STAGE ---"
} >> "$TMP"

rc=0
timeout "$ARM_TIMEOUT_S" env "${allenv[@]}" ./llama-perplexity "${ARGS[@]}" </dev/null >> "$TMP" 2>&1 || rc=$?

# ------------------------------------------------------------ parse
ANSI_RE='s/\x1b\[[0-9;]*m//g'
kn_line=$(grep -a '\[gaudi-knobs\]' "$TMP" 2>/dev/null | head -1 | sed -E "$ANSI_RE" | tr -d '\r')
[ -n "$kn_line" ] && kn_present=yes || kn_present=no
kn_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_Q8_KXN=[^ ]*' | head -1)
kn_batch_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_BATCH=[^ ]*' | head -1)
kn_trace_tok=$(printf '%s' "$kn_line" | grep -ao 'GGML_GAUDI_CLAIM_TRACE=[^ ]*' | head -1)
eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$TMP" 2>/dev/null || true); eng=${eng:-0}
ref=$(grep -ac 'mme-mulmat seam: Q8 strip claim refused' "$TMP" 2>/dev/null || true); ref=${ref:-0}

# Per-chunk values: llama-perplexity LOG("[%d]%.4lf,", ...) prints them as
# [1]v,[2]v,...,[N]v,. Under -v the common logger's timestamp prefix and
# concurrent ggml-gaudi log lines can split that stream across physical lines
# (e.g. "[1]v,<ts> I ggml-gaudi: ..." then "[2]v,[3]v,..."), so the tokens
# "[i]v," are matched anywhere in the log and reassembled in index order; the
# raw physical lines are kept verbatim as well.
chunk_raw_lines=$(grep -aE '\[[0-9]+\][0-9]+\.[0-9]+,' "$TMP" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r')
chunk_lines_raw=0
[ -n "$chunk_raw_lines" ] && chunk_lines_raw=$(printf '%s\n' "$chunk_raw_lines" | wc -l | tr -d ' ')
chunk_line=""
if [ -n "$chunk_raw_lines" ]; then
    chunk_line=$(printf '%s\n' "$chunk_raw_lines" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | tr -d '\r' | tr -d '\n')
fi
chunk_count=0
chunk_seq_ok=no
chunk_md5=""
if [ -n "$chunk_line" ]; then
    chunk_count=$(printf '%s\n' "$chunk_line" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | wc -l | tr -d ' ')
    chunk_md5=$(printf '%s' "$chunk_line" | sha256sum | awk '{print $1}')
    if printf '%s\n' "$chunk_line" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' \
            | sed -E 's/^\[([0-9]+)\].*/\1/' \
            | awk -v n="$CHUNKS_EXPECTED" '{ if ($1 != NR) bad=1 } END { if (NR != n) bad=1; exit (bad ? 1 : 0) }'; then
        chunk_seq_ok=yes
    fi
fi

final_line=$(grep -a 'Final estimate: PPL' "$TMP" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tail -1)
final_val=""
final_err=""
if [ -n "$final_line" ]; then
    final_val=$(printf '%s' "$final_line" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')
    final_err=$(printf '%s' "$final_line" | sed -nE 's/.*\+\/- ([0-9.]+).*/\1/p')
fi
case "$final_val" in
    ''|*[!0-9.]*|*.*.*) final_ok=no; final_val="" ;;
    *) final_ok=yes ;;
esac

# ------------------------------------------------------------ loud self-gate
gate_fail=""
[ "$rc" = 0 ] || gate_fail="$gate_fail rc=$rc"
[ "$kn_present" = yes ] || gate_fail="$gate_fail knobs_line_missing"
if [ "$kn_present" = yes ]; then
    [ "$kn_tok" = "$EXPECT_KNOB_TOKEN" ] || gate_fail="$gate_fail knob_token=${kn_tok:-missing}(want:$EXPECT_KNOB_TOKEN)"
    [ "$kn_batch_tok" = "GGML_GAUDI_BATCH=1" ] || gate_fail="$gate_fail batch_token=${kn_batch_tok:-missing}"
    [ "$kn_trace_tok" = "GGML_GAUDI_CLAIM_TRACE=1" ] || gate_fail="$gate_fail trace_token=${kn_trace_tok:-missing}"
fi
if [ "$EXPECT_ENGAGED_POSITIVE" = 1 ]; then
    [ "$eng" -gt 0 ] || gate_fail="$gate_fail strip_not_engaged(engaged=$eng)"
else
    [ "$eng" -eq 0 ] || gate_fail="$gate_fail strip_engaged_in_tpc_arm(engaged=$eng)"
fi
[ "$final_ok" = yes ] || gate_fail="$gate_fail final_ppl_missing"
[ "$chunk_count" = "$CHUNKS_EXPECTED" ] || gate_fail="$gate_fail chunks=$chunk_count(want:$CHUNKS_EXPECTED)"
[ "$chunk_seq_ok" = yes ] || gate_fail="$gate_fail chunks_sequence_bad"
if [ "$rc" = 0 ] && [ -n "$gate_fail" ]; then rc=9; fi

# ------------------------------------------------------------ END block
{
    echo "--- END $STAGE rc=$rc ---"
    echo "SUMMARY arm=$STAGE ctx=$CTX batch=$BATCH knob_value=$KNOB_VALUE rc=$rc"
    echo "GATE_FAIL:${gate_fail:- none}"
    echo "KNOBS_LINE_PRESENT=$kn_present"
    echo "KNOBS_LINE=$kn_line"
    echo "KNOB_TOKEN=$kn_tok"
    echo "EXPECT_KNOB_TOKEN=$EXPECT_KNOB_TOKEN"
    echo "KNOB_BATCH_TOKEN=$kn_batch_tok"
    echo "KNOB_TRACE_TOKEN=$kn_trace_tok"
    echo "Q8_STRIP_ENGAGED=$eng"
    echo "Q8_STRIP_REFUSED=$ref"
    echo "EXPECT_ENGAGED_POSITIVE=$EXPECT_ENGAGED_POSITIVE"
    echo "PPL_CHUNKS=$chunk_count"
    echo "PPL_CHUNKS_EXPECTED=$CHUNKS_EXPECTED"
    echo "PPL_CHUNKS_SEQ_OK=$chunk_seq_ok"
    echo "PPL_CHUNK_LINES_RAW=$chunk_lines_raw"
    echo "PPL_CHUNK_LINE_MD5=$chunk_md5"
    echo "PPL_CHUNK_LINE=$chunk_line"
    echo "PPL_CHUNK_RAW_LINES:"
    printf '%s\n' "$chunk_raw_lines"
    echo "PPL_CHUNK_RAW_LINES_END"
    echo "PPL_FINAL_LINE=$final_line"
    echo "PPL_FINAL=$final_val"
    echo "PPL_FINAL_ERR=$final_err"
} >> "$TMP"

cat "$TMP"
exit "$rc"
