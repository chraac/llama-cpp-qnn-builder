#!/bin/bash
# h1477u4 Q8_0 dequant unroll_count(4) product landing A/B arms (run inside the
# device container from /mnt/build_gaudi, the card host's single build slot).
# One invocation = one process = one arm.
#
# The launcher syncs the side's product tree into the slot and passes
#   H1477U4_SRC_TREE=build_gaudi_u2ctrl (old) | build_gaudi_h1477u4prod (new)
#   H1477U4_SRC_REV=<rev>
# The slot's libggml-gaudi.so and kernels/dequant_q8_0_f16_gaudi2.o md5s are
# gated against the side's expected values before any run, so an unswapped or
# half-swapped slot aborts the arm instead of measuring the wrong tree.
#
# Base env as h1477r2 (BATCH=1 + LAUNCH_TIMING=1); every inherited
# GGML_GAUDI_*/GAUDI_* knob is cleared first and GGML_GAUDI_Q8_KXN is left
# unset (flagless proof: both sides are the product default).
#
# stages:
#   pp32_{old,new}|pp64_{old,new}|pp128_{old,new}|pp256_{old,new}   27B Q8 bench
#   pp512_{old,new}_r{1,2}|pp1024_{old,new}|tg64_{old,new}          27B Q8 bench
#   pp1b32_{old,new}|pp1b512_{old,new}|tg1b16_{old,new}             1B Q8_0 guards
#   text327_{old,new}                                               27B Q8 greedy text (327-tok prompt)
#   trace_{old,new}                                                 27B Q8 ppl c512 1-chunk CLAIM_TRACE=1 (strip engagement)
#   ops_new                                                         test-backend-ops MUL_MAT battery
#   rung_new                                                        gaudi-bringup dequant_q8_0_f16 (DQ8B)
set -u
STAGE="${1:-}"
SIDE=""
KIND=""
case "$STAGE" in
    pp32_old|pp64_old|pp128_old|pp256_old|pp512_old_r1|pp512_old_r2|\
    pp1024_old|tg64_old|pp1b32_old|pp1b512_old|tg1b16_old|\
    text327_old|trace_old)
        SIDE=old ;;
    pp32_new|pp64_new|pp128_new|pp256_new|pp512_new_r1|pp512_new_r2|\
    pp1024_new|tg64_new|pp1b32_new|pp1b512_new|tg1b16_new|\
    text327_new|trace_new|ops_new|rung_new)
        SIDE=new ;;
    *)
        echo "usage: $0 <pp32|pp64|pp128|pp256|pp1024|tg64>_{old,new} | pp512_{old,new}_r{1,2} | pp1b32|pp1b512|tg1b16_{old,new} | text327_{old,new} | trace_{old,new} | ops_new | rung_new" >&2
        exit 2 ;;
esac
case "$STAGE" in
    pp512_*)   KIND=pp512 ;;
    pp32_*)    KIND=pp32 ;;
    pp64_*)    KIND=pp64 ;;
    pp128_*)   KIND=pp128 ;;
    pp256_*)   KIND=pp256 ;;
    pp1024_*)  KIND=pp1024 ;;
    tg64_*)    KIND=tg64 ;;
    pp1b32_*)  KIND=pp1b32 ;;
    pp1b512_*) KIND=pp1b512 ;;
    tg1b16_*)  KIND=tg1b16 ;;
    text327_*) KIND=text ;;
    trace_*)   KIND=trace ;;
    ops_new)   KIND=ops ;;
    rung_new)  KIND=rung ;;
esac

TREE="${H1477U4_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
if [ "$SIDE" = old ]; then
    SRC_TREE="${H1477U4_SRC_TREE:-build_gaudi_u2ctrl}"
    DEF_REV="$(head -n 1 h1477u4_rev.txt 2>/dev/null | tr -d '\r\n')"
    EXP_OBJ="095440575458ea232ac6e99d281cc49c"
    EXP_LIB="3375f1c44a274cd346a64a438c04b6f3"
else
    SRC_TREE="${H1477U4_SRC_TREE:-build_gaudi_h1477u4prod}"
    DEF_REV="$(head -n 1 h1477u4_rev.txt 2>/dev/null | tr -d '\r\n')"
    EXP_OBJ="1979e0662e4d86fdc3762a563d2028b6"
    EXP_LIB="3375f1c44a274cd346a64a438c04b6f3"
fi
REV="${H1477U4_SRC_REV:-$DEF_REV}"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1477u4_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477u4"
mkdir -p "$OUT" || exit 1

KP="$TREE/kernels"
KOBJ="$KP/dequant_q8_0_f16_gaudi2.o"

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
MODEL=""
case "$KIND" in
    pp512|pp32|pp64|pp128|pp256|pp1024|tg64|text|trace)
        MODEL="$TREE/models/Qwen3.8-27B-q8.gguf" ;;
    pp1b32|pp1b512|tg1b16)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf" ;;
    ops|rung)
        MODEL="" ;;
esac
if [ "$KIND" = trace ]; then
    EXTRA_ENV+=("GGML_GAUDI_CLAIM_TRACE=1")
fi
if [ "$KIND" != ops ] && [ "$KIND" != rung ]; then
    [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
fi
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})

# Long prompt (>300 tokens; 274 words). Identical in both text arms (verbatim
# from h1476_kxn_arm.sh). Measured with the model's own ggml BPE vocab: 327
# tokens, leaving room for -n 64 in -c 512.
PROMPT="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."

echo "=== h1477u4 $STAGE side=$SIDE kind=$KIND src_tree=$SRC_TREE rev=$REV @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "arm: $STAGE side=$SIDE kind=$KIND"
echo "source_tree: $SRC_TREE"
echo "source_rev: $REV"
echo "kernel_path: $KP"
echo "kernel_obj: $KOBJ"
echo "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
echo "kernel_obj_md5_expected: $EXP_OBJ $KOBJ"
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./gaudi-bringup ./llama-perplexity ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: ${MODEL:-(none)}"
echo "q8_kxn_env: $(env | grep -c '^GGML_GAUDI_Q8_KXN=' || true)"

got_obj="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
got_lib="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}' | tr -d '\r')"
if [ "$got_obj" != "$EXP_OBJ" ] || [ "$got_lib" != "$EXP_LIB" ]; then
    echo "STOP: slot tree does not match side=$SIDE obj=${got_obj:-missing} expected=$EXP_OBJ lib=${got_lib:-missing} expected=$EXP_LIB"
    exit 20
fi

if [ "$KIND" = text ]; then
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
    echo "TEXT_FILE tag=$STAGE path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
    echo "TEXT_FILES tag=$STAGE stdout=$OUTF stderr=$ERRF"
    echo "--- END $STAGE rc=$rc ---"
    exit $rc
fi

if [ "$KIND" = trace ]; then
    CTX=512
    CHUNKS_EXPECTED=1
    PPL_BIN="$TREE/llama-perplexity"
    CORPUS="${H1477U4_TRACE_CORPUS:-${RUN_LOG_PATH:-/mnt/run_logs}/h1477u4_trace_corpus.txt}"
    ARM_TIMEOUT_S="${H1477U4_TRACE_TIMEOUT_S:-900}"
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
    TMP="$(mktemp "${TMPDIR:-/tmp}/h1477u4tr.XXXXXX")" || exit 1
    trap 'rm -f "$TMP"' EXIT
    rc=0
    timeout "$ARM_TIMEOUT_S" env "${allenv[@]}" ./llama-perplexity "${ARGS[@]}" </dev/null > "$TMP" 2>&1 || rc=$?
    ANSI_RE='s/\x1b\[[0-9;]*m//g'
    kn_line=$(awk '!f && /\[gaudi-knobs\]/ { f=1; print; next } f { if ($0 ~ /^[ ]*(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=/) { print; next } exit }' "$TMP" 2>/dev/null | sed -E "$ANSI_RE" | tr -d '\r' | tr '\n' ' ' | sed 's/ *$//')
    [ -n "$kn_line" ] && kn_present=yes || kn_present=no
    kn_tok=$(grep -aoE 'GGML_GAUDI_Q8_KXN=(\(unset\)|[0-9]+|[A-Za-z_]+)' "$TMP" 2>/dev/null | head -1)
    [ -n "$kn_tok" ] || kn_tok=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_Q8_KXN=(\(unset\)|[0-9]+|[A-Za-z_]+)' | head -1)
    kn_batch_tok=$(grep -aoE 'GGML_GAUDI_BATCH=([0-9]+|[A-Za-z_]+|\(unset\))' "$TMP" 2>/dev/null | head -1)
    [ -n "$kn_batch_tok" ] || kn_batch_tok=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_BATCH=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)
    kn_timing_tok=$(grep -aoE 'GGML_GAUDI_LAUNCH_TIMING=([0-9]+|[A-Za-z_]+|\(unset\))' "$TMP" 2>/dev/null | head -1)
    [ -n "$kn_timing_tok" ] || kn_timing_tok=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_LAUNCH_TIMING=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)
    kn_trace_tok=$(grep -aoE 'GGML_GAUDI_CLAIM_TRACE=([0-9]+|[A-Za-z_]+|\(unset\))' "$TMP" 2>/dev/null | head -1)
    [ -n "$kn_trace_tok" ] || kn_trace_tok=$(printf '%s' "$kn_line" | grep -aoE 'GGML_GAUDI_CLAIM_TRACE=([0-9]+|[A-Za-z_]+|\(unset\))' | head -1)
    env_echo_q8=0
    env_echo_batch=0
    env_echo_timing=0
    env_echo_trace=0
    for _e in "${allenv[@]}"; do
        case "$_e" in
            GGML_GAUDI_Q8_KXN=*) env_echo_q8=$((env_echo_q8 + 1)) ;;
        esac
        if [ "$_e" = "GGML_GAUDI_BATCH=1" ]; then env_echo_batch=1; fi
        if [ "$_e" = "GGML_GAUDI_LAUNCH_TIMING=1" ]; then env_echo_timing=1; fi
        if [ "$_e" = "GGML_GAUDI_CLAIM_TRACE=1" ]; then env_echo_trace=1; fi
    done
    eng=$(grep -ac 'mme-mulmat seam: Q8 strip ENGAGED' "$TMP" 2>/dev/null || true); eng=${eng:-0}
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
    [ "$kn_present" = yes ] || gate_fail="$gate_fail knobs_line_missing"
    [ "$kn_tok" = "GGML_GAUDI_Q8_KXN=(unset)" ] || gate_fail="$gate_fail knob_token=${kn_tok:-missing}"
    [ "$kn_batch_tok" = "GGML_GAUDI_BATCH=1" ] || gate_fail="$gate_fail batch_token=${kn_batch_tok:-missing}"
    [ "$kn_timing_tok" = "GGML_GAUDI_LAUNCH_TIMING=1" ] || gate_fail="$gate_fail timing_token=${kn_timing_tok:-missing}"
    [ "$kn_trace_tok" = "GGML_GAUDI_CLAIM_TRACE=1" ] || gate_fail="$gate_fail trace_token=${kn_trace_tok:-missing}"
    if [ "$env_echo_q8" = 0 ] && [ "$env_echo_batch" = 1 ] && [ "$env_echo_timing" = 1 ] && [ "$env_echo_trace" = 1 ]; then
        :
    else
        gate_fail="$gate_fail env_echo_mismatch(q8=$env_echo_q8,batch=$env_echo_batch,timing=$env_echo_timing,trace=$env_echo_trace)"
    fi
    [ "$eng" -gt 0 ] || gate_fail="$gate_fail strip_not_engaged(engaged=$eng)"
    [ "$final_ok" = yes ] || gate_fail="$gate_fail final_ppl_missing"
    if [ "$rc" = 0 ] && [ -n "$gate_fail" ]; then rc=9; fi
    cat "$TMP"
    echo "SUMMARY arm=$STAGE ctx=$CTX rc=$rc"
    echo "GATE_FAIL:${gate_fail:- none}"
    echo "KNOBS_LINE=$kn_line"
    echo "KNOB_TOKEN=$kn_tok"
    echo "KNOB_BATCH_TOKEN=$kn_batch_tok"
    echo "KNOB_TIMING_TOKEN=$kn_timing_tok"
    echo "KNOB_TRACE_TOKEN=$kn_trace_tok"
    echo "ARM_ENV_ECHO q8_kxn_vars=$env_echo_q8 batch=$env_echo_batch timing=$env_echo_timing trace=$env_echo_trace"
    echo "Q8_STRIP_ENGAGED=$eng"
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
    env "${allenv[@]}" /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT </dev/null
    rc=$?
    echo "--- END $STAGE rc=$rc ---"
    exit $rc
fi

if [ "$KIND" = rung ]; then
    echo "cmd: ./gaudi-bringup dequant_q8_0_f16"
    for _e in "${allenv[@]}"; do echo "  env $_e"; done
    echo "--- BEGIN $STAGE ---"
    timeout 1800 env "${allenv[@]}" ./gaudi-bringup dequant_q8_0_f16 </dev/null
    rc=$?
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
esac
echo "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
for _e in "${allenv[@]}"; do echo "  env $_e"; done
echo "--- BEGIN $STAGE ---"
env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
rc=$?
echo "--- END $STAGE rc=$rc ---"
exit $rc
