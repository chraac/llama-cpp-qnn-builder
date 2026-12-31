#!/bin/bash
# h1477qp Q8 strip pair-pass / SRAM-B card arms (run inside the device
# container from /mnt/build_gaudi, the card host's single build slot).
# One invocation = one process = one arm.
#
# Stage names (the launcher builds them from H1477QP_VARIANTS, default w1024):
#   <kind>_off                       lane binary, both knobs unset (shipped path)
#   <kind>_pair_hbm_<w512|w1024|w2048>  Q8_KXN_PAIR=1 + Q4_KXN_STRIP_ROWS=<w>
#   <kind>_pair_sram_<w...>          + Q8_KXN_SRAM=<MiB> (pair B in SRAM)
#   ctrl_<kind>                      base-dev control tree, flagless default
# <kind> in pp32 pp64 pp128 pp256 pp512 pp1024 tg64 pp1b32 pp1b512 tg1b16
#          text327 trace ops
#
# The launcher syncs the stage's tree into the slot and passes
#   H1477QP_SRC_TREE H1477QP_SRC_REV H1477QP_EXP_LIB H1477QP_EXP_OBJ
#   H1477QP_SRAM_MIB (for pair_sram arms)
# The slot's libggml-gaudi.so and kernels/dequant_q8_0_f16_gaudi2.o md5s are
# gated against the expected values before any run, so an unswapped or
# half-swapped slot aborts the arm instead of measuring the wrong tree.
#
# Base env: every inherited GGML_GAUDI_*/GAUDI_* knob is cleared, then
# GGML_GAUDI_BATCH=1 and GGML_GAUDI_LAUNCH_TIMING=1 are set explicitly (pass
# cache stays at its default ON); the opt-in arm knobs are passed only in the
# env array of the measured process, so docker-compose-run.yml needs no edit.
set -u
STAGE="${1:-}"
SIDE=""
KIND=""
VAR=""
case "$STAGE" in
    ctrl_*)
        SIDE=ctrl
        KIND="${STAGE#ctrl_}" ;;
    *_off)
        SIDE=off
        KIND="${STAGE%_off}" ;;
    *_pair_hbm_w*)
        SIDE=pair_hbm
        KIND="${STAGE%_pair_hbm_w*}"
        VAR="${STAGE##*_pair_hbm_w}" ;;
    *_pair_sram_w*)
        SIDE=pair_sram
        KIND="${STAGE%_pair_sram_w*}"
        VAR="${STAGE##*_pair_sram_w}" ;;
    *)
        echo "usage: $0 <kind>_off | <kind>_pair_{hbm,sram}_w{512,1024,2048} | ctrl_<kind>" >&2
        exit 2 ;;
esac
case "$KIND" in
    pp32|pp64|pp128|pp256|pp512|pp1024|tg64|pp1b32|pp1b512|tg1b16|text327|trace|ops) ;;
    *) echo "unknown kind: $KIND" >&2; exit 2 ;;
esac
ROWS=""
if [ "$SIDE" = pair_hbm ] || [ "$SIDE" = pair_sram ]; then
    case "$VAR" in
        512)  ROWS=512 ;;
        1024) ROWS=1024 ;;
        2048) ROWS=2048 ;;
        *) echo "unknown variant: $VAR" >&2; exit 2 ;;
    esac
fi
if [ "$SIDE" = ctrl ]; then
    case "$KIND" in pp32|pp512|tg64) ;; *) echo "ctrl only supports pp32 pp512 tg64" >&2; exit 2 ;; esac
fi

TREE="${H1477QP_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
SRC_TREE="${H1477QP_SRC_TREE:-}"
EXP_LIB="${H1477QP_EXP_LIB:-}"
EXP_OBJ="${H1477QP_EXP_OBJ:-}"
if [ "$SIDE" = ctrl ]; then
    DEF_REV_FILE="q8psram_ctrl_rev.txt"
else
    DEF_REV_FILE="q8psram_prod_rev.txt"
fi
DEF_REV="$(head -n 1 "$DEF_REV_FILE" 2>/dev/null | tr -d '\r\n')"
REV="${H1477QP_SRC_REV:-$DEF_REV}"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1477qp_unknown"
[ -n "$SRC_TREE" ] || SRC_TREE="$DEF_REV_FILE"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477qp"
mkdir -p "$OUT" || exit 1

KP="$TREE/kernels"
KOBJ="$KP/dequant_q8_0_f16_gaudi2.o"

# SRAM MiB for a pair_sram arm: explicit H1477QP_SRAM_MIB (passed by the
# launcher or set by hand), else the per-variant default that fits the 27B
# Q8 shapes this variant targets: w512 -> 40 (2x17 MiB for K=17408; 2x5 MiB
# for K=5120), w1024 -> 24 (2x10 MiB for K=5120; K=17408 needs 68 MiB and
# stays on HBM), w2048 -> 40 (2x20 MiB for K=5120).
SRAM_MIB="${H1477QP_SRAM_MIB:-}"
if [ "$SIDE" = pair_sram ] && [ -z "$SRAM_MIB" ]; then
    case "$VAR" in
        512)  SRAM_MIB=40 ;;
        1024) SRAM_MIB=24 ;;
        2048) SRAM_MIB=40 ;;
    esac
fi

for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\|GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    unset "$_k"
done
unset GGML_SCHED_DEBUG

BASE=(
    "LD_LIBRARY_PATH=$TREE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$KP"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_LAUNCH_TIMING=1"
    "GGML_GAUDI_BATCH=1"
)
EXTRA_ENV=()
EXP_Q8_PAIR="(unset)"
EXP_Q8_SRAM="(unset)"
EXP_STRIP_ROWS="(unset)"
case "$SIDE" in
    off|ctrl) ;;
    pair_hbm)
        EXTRA_ENV+=("GGML_GAUDI_Q8_KXN_PAIR=1" "GGML_GAUDI_Q4_KXN_STRIP_ROWS=$ROWS")
        EXP_Q8_PAIR=1
        EXP_STRIP_ROWS="$ROWS" ;;
    pair_sram)
        EXTRA_ENV+=("GGML_GAUDI_Q8_KXN_PAIR=1" "GGML_GAUDI_Q8_KXN_SRAM=$SRAM_MIB" \
            "GGML_GAUDI_Q4_KXN_STRIP_ROWS=$ROWS")
        EXP_Q8_PAIR=1
        EXP_Q8_SRAM="$SRAM_MIB"
        EXP_STRIP_ROWS="$ROWS" ;;
esac

MODEL=""
case "$KIND" in
    pp512|pp32|pp64|pp128|pp256|pp1024|tg64|text327|trace)
        MODEL="$TREE/models/Qwen3.8-27B-q8.gguf" ;;
    pp1b32|pp1b512|tg1b16)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf" ;;
    ops)
        MODEL="" ;;
esac
if [ "$KIND" = trace ]; then
    EXTRA_ENV+=("GGML_GAUDI_CLAIM_TRACE=1")
fi
if [ "$KIND" != ops ]; then
    [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
fi
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})

# Long prompt (>300 tokens; 274 words; 327 tokens with the 27B BPE vocab,
# verbatim from h1477u4_arm.sh so text arms are comparable across lanes).
PROMPT="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."

echo "=== h1477qp $STAGE side=$SIDE kind=$KIND variant=${VAR:-none} src_tree=$SRC_TREE rev=$REV @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "arm: $STAGE side=$SIDE kind=$KIND variant=${VAR:-none}"
echo "source_tree: $SRC_TREE"
echo "source_rev: $REV"
echo "kernel_path: $KP"
echo "kernel_obj: $KOBJ"
echo "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
echo "kernel_obj_md5_expected: $EXP_OBJ $KOBJ"
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./gaudi-bringup ./llama-perplexity ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: ${MODEL:-(none)}"
echo "arm_env: side=$SIDE variant=${VAR:-none} rows=${ROWS:-none} sram_mib=${SRAM_MIB:-none} exp_pair=$EXP_Q8_PAIR exp_sram=$EXP_Q8_SRAM exp_rows=$EXP_STRIP_ROWS"
echo "q8_kxn_env: $(env | grep -c '^GGML_GAUDI_Q8_KXN=' || true)"
echo "q8_pair_env: $(env | grep -c '^GGML_GAUDI_Q8_KXN_PAIR=' || true)"
echo "q8_sram_env: $(env | grep -c '^GGML_GAUDI_Q8_KXN_SRAM=' || true)"

got_obj="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
got_lib="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}' | tr -d '\r')"
if [ -z "$EXP_OBJ" ] || [ -z "$EXP_LIB" ]; then
    echo "STOP: expected md5s not passed (H1477QP_EXP_OBJ='$EXP_OBJ' H1477QP_EXP_LIB='$EXP_LIB')"
    exit 20
fi
if [ "$got_obj" != "$EXP_OBJ" ] || [ "$got_lib" != "$EXP_LIB" ]; then
    echo "STOP: slot tree does not match side=$SIDE obj=${got_obj:-missing} expected=$EXP_OBJ lib=${got_lib:-missing} expected=$EXP_LIB"
    exit 20
fi

knob_line_of() { # <raw-log>
    awk '!f && /\[gaudi-knobs\]/ { f=1; print; next }
         f { if ($0 ~ /^[ ]*(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=/) { print; next } exit }' \
        "$1" 2>/dev/null | sed -E 's/\x1b\[[0-9;]*m//g' | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//'
}
knob_tok() { # <knob-line-or-text> <name>
    printf '%s' "$1" | grep -aoE "${2}=(\(unset\)|[0-9]+|[A-Za-z_]+)" | head -1
}
knob_tok_raw() { # <file> <name>
    grep -aoE "${2}=(\(unset\)|[0-9]+|[A-Za-z_]+)" "$1" 2>/dev/null | head -1
}

if [ "$KIND" = text327 ]; then
    OUTF="$OUT/${STAGE}.stdout.txt"
    ERRF="$OUT/${STAGE}.stderr.txt"
    TEXTF="$OUT/${STAGE}.txt"
    echo "prompt_words: $(printf '%s\n' "$PROMPT" | wc -w | tr -d ' ')"
    echo "prompt_chars: $(printf '%s' "$PROMPT" | wc -c | tr -d ' ')"
    echo "cmd: ./llama-cli -m $MODEL -c 512 -p \"$PROMPT\" -n 64 --temp 0 -ngl 99 -lm dio -st"
    for _e in "${allenv[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $STAGE ---"
    rm -f "$OUTF" "$ERRF" "$TEXTF"
    env "${allenv[@]}" ./llama-cli -m "$MODEL" -c 512 -p "$PROMPT" -n 64 --temp 0 \
        -ngl 99 -lm dio -st </dev/null >"$OUTF" 2>"$ERRF"
    rc=$?
    cat "$ERRF"
    echo "CLI_RUN tag=$STAGE rc=$rc"
    python3 -I - "$OUTF" "$TEXTF" <<'PY'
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
    if [ -f "$TEXTF" ]; then
        tbytes=$(wc -c < "$TEXTF" | tr -d ' ')
        tsha=$(sha256sum "$TEXTF" | awk '{print $1}')
    else
        tbytes=0
        tsha=missing
    fi
    if [ "$tbytes" -eq 0 ]; then tempty=yes; else tempty=no; fi
    kn_line="$(knob_line_of "$ERRF")"
    [ -n "$kn_line" ] && kn_present=yes || kn_present=no
    kn_pair="$(knob_tok "$kn_line" GGML_GAUDI_Q8_KXN_PAIR)"
    [ -n "$kn_pair" ] || kn_pair="$(knob_tok "$(cat "$ERRF" 2>/dev/null)" GGML_GAUDI_Q8_KXN_PAIR)"
    kn_sram="$(knob_tok "$kn_line" GGML_GAUDI_Q8_KXN_SRAM)"
    [ -n "$kn_sram" ] || kn_sram="$(knob_tok "$(cat "$ERRF" 2>/dev/null)" GGML_GAUDI_Q8_KXN_SRAM)"
    kn_rows="$(knob_tok "$kn_line" GGML_GAUDI_Q4_KXN_STRIP_ROWS)"
    [ -n "$kn_rows" ] || kn_rows="$(knob_tok "$(cat "$ERRF" 2>/dev/null)" GGML_GAUDI_Q4_KXN_STRIP_ROWS)"
    kn_batch="$(knob_tok "$kn_line" GGML_GAUDI_BATCH)"
    [ -n "$kn_batch" ] || kn_batch="$(knob_tok "$(cat "$ERRF" 2>/dev/null)" GGML_GAUDI_BATCH)"
    gate_fail=""
    [ "$rc" = 0 ] || gate_fail="$gate_fail rc=$rc"
    [ "$kn_batch" = "GGML_GAUDI_BATCH=1" ] || gate_fail="$gate_fail batch_token=${kn_batch:-missing}"
    if [ "$SIDE" != ctrl ]; then
        [ "$kn_present" = yes ] || gate_fail="$gate_fail knobs_line_missing"
        [ "$kn_pair" = "GGML_GAUDI_Q8_KXN_PAIR=$EXP_Q8_PAIR" ] || gate_fail="$gate_fail pair_token=${kn_pair:-missing}"
        [ "$kn_sram" = "GGML_GAUDI_Q8_KXN_SRAM=$EXP_Q8_SRAM" ] || gate_fail="$gate_fail sram_token=${kn_sram:-missing}"
        [ "$kn_rows" = "GGML_GAUDI_Q4_KXN_STRIP_ROWS=$EXP_STRIP_ROWS" ] || gate_fail="$gate_fail rows_token=${kn_rows:-missing}"
    fi
    if [ "$rc" = 0 ] && [ -n "$gate_fail" ]; then rc=9; fi
    echo "TEXT_KNOBS_LINE=$kn_line"
    echo "ARM_ENV_ECHO side=$SIDE variant=${VAR:-none} rows=${ROWS:-none} sram_mib=${SRAM_MIB:-none} pair=$kn_pair sram=$kn_sram rows=$kn_rows batch=$kn_batch"
    echo "GATE_FAIL:${gate_fail:- none}"
    echo "TEXT_FILE tag=$STAGE path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
    echo "TEXT_FILES tag=$STAGE stdout=$OUTF stderr=$ERRF"
    echo "--- END $STAGE rc=$rc ---"
    exit $rc
fi

if [ "$KIND" = trace ]; then
    CTX=512
    CHUNKS_EXPECTED=1
    PPL_BIN="$TREE/llama-perplexity"
    CORPUS="${H1477QP_TRACE_CORPUS:-${RUN_LOG_PATH:-/mnt/run_logs}/h1477qp_trace_corpus.txt}"
    ARM_TIMEOUT_S="${H1477QP_TRACE_TIMEOUT_S:-900}"
    for f in "$PPL_BIN" "$MODEL"; do
        [ -f "$f" ] || { echo "STOP: required file missing: $f" >&2; exit 1; }
    done
    if [ ! -s "$CORPUS" ]; then
        echo "STOP: trace corpus missing/empty: $CORPUS" >&2
        exit 1
    fi
    CORPUS_SHA="$(sha256sum "$CORPUS" | awk '{print $1}' | tr -d '\r')"
    CORPUS_BYTES="$(wc -c < "$CORPUS" | tr -d ' ')"
    ARGS=(-m "$MODEL" -f "$CORPUS" -c "$CTX" -b "$CTX" --chunks "$CHUNKS_EXPECTED" -ngl 99 -lm dio -v)
    echo "corpus: $CORPUS"
    echo "corpus_sha256: $CORPUS_SHA"
    echo "corpus_bytes: $CORPUS_BYTES"
    echo "cmd: ./llama-perplexity ${ARGS[*]}"
    for _e in "${allenv[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $STAGE ---"
    TMP="$(mktemp "${TMPDIR:-/tmp}/h1477qptr.XXXXXX")" || exit 1
    trap 'rm -f "$TMP"' EXIT
    rc=0
    timeout "$ARM_TIMEOUT_S" env "${allenv[@]}" ./llama-perplexity "${ARGS[@]}" </dev/null > "$TMP" 2>&1 || rc=$?
    ANSI_RE='s/\x1b\[[0-9;]*m//g'
    kn_line=$(knob_line_of "$TMP")
    [ -n "$kn_line" ] && kn_present=yes || kn_present=no
    kn_tok=$(knob_tok_raw "$TMP" GGML_GAUDI_Q8_KXN)
    [ -n "$kn_tok" ] || kn_tok=$(knob_tok "$kn_line" GGML_GAUDI_Q8_KXN)
    kn_pair=$(knob_tok_raw "$TMP" GGML_GAUDI_Q8_KXN_PAIR)
    [ -n "$kn_pair" ] || kn_pair=$(knob_tok "$kn_line" GGML_GAUDI_Q8_KXN_PAIR)
    kn_sram=$(knob_tok_raw "$TMP" GGML_GAUDI_Q8_KXN_SRAM)
    [ -n "$kn_sram" ] || kn_sram=$(knob_tok "$kn_line" GGML_GAUDI_Q8_KXN_SRAM)
    kn_rows=$(knob_tok_raw "$TMP" GGML_GAUDI_Q4_KXN_STRIP_ROWS)
    [ -n "$kn_rows" ] || kn_rows=$(knob_tok "$kn_line" GGML_GAUDI_Q4_KXN_STRIP_ROWS)
    kn_batch=$(knob_tok_raw "$TMP" GGML_GAUDI_BATCH)
    [ -n "$kn_batch" ] || kn_batch=$(knob_tok "$kn_line" GGML_GAUDI_BATCH)
    kn_timing=$(knob_tok_raw "$TMP" GGML_GAUDI_LAUNCH_TIMING)
    [ -n "$kn_timing" ] || kn_timing=$(knob_tok "$kn_line" GGML_GAUDI_LAUNCH_TIMING)
    kn_trace=$(knob_tok_raw "$TMP" GGML_GAUDI_CLAIM_TRACE)
    [ -n "$kn_trace" ] || kn_trace=$(knob_tok "$kn_line" GGML_GAUDI_CLAIM_TRACE)
    eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$TMP" 2>/dev/null || true); eng=${eng:-0}
    peng=$(grep -ac 'mme-mulmat seam: Q8 strip pair ENGAGED' "$TMP" 2>/dev/null || true); peng=${peng:-0}
    sramn=$(grep -ac 'SRAM B' "$TMP" 2>/dev/null || true); sramn=${sramn:-0}
    sram_on=$(grep -ac 'sram_b ON' "$TMP" 2>/dev/null || true); sram_on=${sram_on:-0}
    pclaim=$(grep -ac 'mme-mulmat seam: Q8 strip pair claim' "$TMP" 2>/dev/null || true); pclaim=${pclaim:-0}
    pstr=$(grep -a 'mme-mulmat seam: Q8 strip pair claim' "$TMP" 2>/dev/null | sed -E "$ANSI_RE" | head -1 | tr -d '\r')
    final_line=$(grep -a 'Final estimate: PPL' "$TMP" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tail -1)
    final_val=""
    if [ -n "$final_line" ]; then
        final_val=$(printf '%s' "$final_line" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')
    fi
    case "$final_val" in
        ''|*[!0-9.]*|*.*.*) final_ok=no; final_val="" ;;
        *) final_ok=yes ;;
    esac
    gate_fail=""
    [ "$rc" = 0 ] || gate_fail="$gate_fail rc=$rc"
    [ "$kn_batch" = "GGML_GAUDI_BATCH=1" ] || gate_fail="$gate_fail batch_token=${kn_batch:-missing}"
    [ "$kn_timing" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || gate_fail="$gate_fail timing_token=${kn_timing:-missing}"
    [ "$kn_trace" = "GGML_GAUDI_CLAIM_TRACE=1" ] || gate_fail="$gate_fail trace_token=${kn_trace:-missing}"
    if [ "$SIDE" != ctrl ]; then
        [ "$kn_present" = yes ] || gate_fail="$gate_fail knobs_line_missing"
        [ "$kn_tok" = "GGML_GAUDI_Q8_KXN=(unset)" ] || gate_fail="$gate_fail knob_token=${kn_tok:-missing}"
        [ "$kn_pair" = "GGML_GAUDI_Q8_KXN_PAIR=$EXP_Q8_PAIR" ] || gate_fail="$gate_fail pair_token=${kn_pair:-missing}"
        [ "$kn_sram" = "GGML_GAUDI_Q8_KXN_SRAM=$EXP_Q8_SRAM" ] || gate_fail="$gate_fail sram_token=${kn_sram:-missing}"
        [ "$kn_rows" = "GGML_GAUDI_Q4_KXN_STRIP_ROWS=$EXP_STRIP_ROWS" ] || gate_fail="$gate_fail rows_token=${kn_rows:-missing}"
    fi
    [ "$eng" -gt 0 ] || gate_fail="$gate_fail strip_not_engaged(engaged=$eng)"
    case "$SIDE" in
        off)
            [ "$peng" = 0 ] || gate_fail="$gate_fail off_has_pair_markers(pair=$peng)"
            [ "$sramn" = 0 ] || gate_fail="$gate_fail off_has_sram_markers(sram=$sramn)" ;;
        pair_hbm)
            [ "$peng" -gt 0 ] || gate_fail="$gate_fail pair_not_engaged(pair=$peng)"
            [ "$pclaim" -gt 0 ] || gate_fail="$gate_fail pair_claim_missing"
            [ "$sramn" = 0 ] || gate_fail="$gate_fail pair_hbm_has_sram_markers(sram=$sramn)" ;;
        pair_sram)
            [ "$peng" -gt 0 ] || gate_fail="$gate_fail pair_not_engaged(pair=$peng)"
            [ "$pclaim" -gt 0 ] || gate_fail="$gate_fail pair_claim_missing"
            [ "$sramn" -gt 0 ] || gate_fail="$gate_fail sram_not_engaged(sram=$sramn)"
            [ "$sram_on" -gt 0 ] || gate_fail="$gate_fail sram_fit_refused(sram_on=$sram_on)" ;;
    esac
    [ "$final_ok" = yes ] || gate_fail="$gate_fail final_ppl_missing"
    if [ "$rc" = 0 ] && [ -n "$gate_fail" ]; then rc=9; fi
    cat "$TMP"
    echo "SUMMARY arm=$STAGE side=$SIDE kind=$KIND variant=${VAR:-none} ctx=$CTX rc=$rc"
    echo "GATE_FAIL:${gate_fail:- none}"
    echo "KNOBS_LINE=$kn_line"
    echo "KNOB_TOKEN=$kn_tok"
    echo "KNOB_PAIR_TOKEN=$kn_pair"
    echo "KNOB_SRAM_TOKEN=$kn_sram"
    echo "KNOB_ROWS_TOKEN=$kn_rows"
    echo "KNOB_BATCH_TOKEN=$kn_batch"
    echo "KNOB_TIMING_TOKEN=$kn_timing"
    echo "KNOB_TRACE_TOKEN=$kn_trace"
    echo "ARM_ENV_ECHO side=$SIDE variant=${VAR:-none} rows=${ROWS:-none} sram_mib=${SRAM_MIB:-none} pair=$kn_pair sram=$kn_sram rows=$kn_rows batch=$kn_batch timing=$kn_timing trace=$kn_trace"
    echo "Q8_STRIP_ENGAGED=$eng"
    echo "Q8_STRIP_PAIR_ENGAGED=$peng"
    echo "SRAM_B_MARKERS=$sramn"
    echo "SRAM_B_CLAIM_LINES=$sram_on"
    echo "PAIR_CLAIM_LINE=$pstr"
    echo "PPL_FINAL_LINE=$final_line"
    echo "PPL_FINAL=$final_val"
    echo "--- END $STAGE rc=$rc ---"
    exit $rc
fi

if [ "$KIND" = ops ]; then
    echo "cmd: /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT"
    for _e in "${allenv[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $STAGE ---"
    cp ./test-backend-ops /tmp/test-backend-ops || exit 1
    chmod +x /tmp/test-backend-ops || exit 1
    TMP="$(mktemp "${TMPDIR:-/tmp}/h1477qpop.XXXXXX")" || exit 1
    trap 'rm -f "$TMP"' EXIT
    env "${allenv[@]}" /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null > "$TMP" 2>&1
    rc=$?
    cat "$TMP"
    kn_line=$(knob_line_of "$TMP")
    kn_pair=$(knob_tok_raw "$TMP" GGML_GAUDI_Q8_KXN_PAIR)
    [ -n "$kn_pair" ] || kn_pair=$(knob_tok "$kn_line" GGML_GAUDI_Q8_KXN_PAIR)
    kn_sram=$(knob_tok_raw "$TMP" GGML_GAUDI_Q8_KXN_SRAM)
    [ -n "$kn_sram" ] || kn_sram=$(knob_tok "$kn_line" GGML_GAUDI_Q8_KXN_SRAM)
    kn_rows=$(knob_tok_raw "$TMP" GGML_GAUDI_Q4_KXN_STRIP_ROWS)
    [ -n "$kn_rows" ] || kn_rows=$(knob_tok "$kn_line" GGML_GAUDI_Q4_KXN_STRIP_ROWS)
    kn_batch=$(knob_tok_raw "$TMP" GGML_GAUDI_BATCH)
    [ -n "$kn_batch" ] || kn_batch=$(knob_tok "$kn_line" GGML_GAUDI_BATCH)
    gate_fail=""
    [ "$kn_batch" = "GGML_GAUDI_BATCH=1" ] || gate_fail="$gate_fail batch_token=${kn_batch:-missing}"
    if [ "$SIDE" != ctrl ]; then
        [ "$kn_pair" = "GGML_GAUDI_Q8_KXN_PAIR=$EXP_Q8_PAIR" ] || gate_fail="$gate_fail pair_token=${kn_pair:-missing}"
        [ "$kn_sram" = "GGML_GAUDI_Q8_KXN_SRAM=$EXP_Q8_SRAM" ] || gate_fail="$gate_fail sram_token=${kn_sram:-missing}"
        [ "$kn_rows" = "GGML_GAUDI_Q4_KXN_STRIP_ROWS=$EXP_STRIP_ROWS" ] || gate_fail="$gate_fail rows_token=${kn_rows:-missing}"
    fi
    if [ "$rc" = 0 ] && [ -n "$gate_fail" ]; then rc=9; fi
    echo "KNOBS_LINE=$kn_line"
    echo "ARM_ENV_ECHO side=$SIDE variant=${VAR:-none} rows=${ROWS:-none} sram_mib=${SRAM_MIB:-none} pair=$kn_pair sram=$kn_sram rows=$kn_rows batch=$kn_batch"
    echo "GATE_FAIL:${gate_fail:- none}"
    echo "--- END $STAGE rc=$rc ---"
    exit $rc
fi

case "$KIND" in
    pp512)  ARGS=(-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp32)   ARGS=(-p 32 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp64)   ARGS=(-p 64 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp128)  ARGS=(-p 128 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp256)  ARGS=(-p 256 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp1024) ARGS=(-p 1024 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    tg64)   ARGS=(-p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp1b32) ARGS=(-p 32 -n 0 -r 5 -ngl 99 -lm dio -v) ;;
    pp1b512) ARGS=(-p 512 -n 0 -r 5 -ngl 99 -lm dio -v) ;;
    tg1b16) ARGS=(-p 0 -n 16 -r 5 -ngl 99 -lm dio -v) ;;
    *) echo "no args for kind $KIND" >&2; exit 2 ;;
esac
echo "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
for _e in "${allenv[@]}"; do echo "  env $_e"; done
echo "--- BEGIN $STAGE ---"
env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
rc=$?
echo "ARM_ENV_ECHO side=$SIDE variant=${VAR:-none} rows=${ROWS:-none} sram_mib=${SRAM_MIB:-none}"
echo "--- END $STAGE rc=$rc ---"
exit $rc
