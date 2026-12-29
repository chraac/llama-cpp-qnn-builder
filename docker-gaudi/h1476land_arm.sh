#!/bin/bash
# h1476land Q8_0 dequant r4 landing A/B arms (run inside the device container
# from /mnt/build_gaudi, the card host's single build slot). One invocation =
# one process = one arm.
#
# The launcher syncs the side's product tree into the slot and passes
#   H1476LAND_SRC_TREE=build_gaudi_h1472b (old) | build_gaudi_h1476_land (new)
#   H1476LAND_SRC_REV=<rev>
# The slot's libggml-gaudi.so and kernels/dequant_q8_0_f16_gaudi2.o md5s are
# gated against the side's expected values before any run, so an unswapped or
# half-swapped slot aborts the arm instead of measuring the wrong tree.
#
# Base env as h1476_kxn (BATCH=1 + LAUNCH_TIMING=1); every inherited
# GGML_GAUDI_*/GAUDI_* knob is cleared first and GGML_GAUDI_Q8_KXN is left
# unset (flagless proof: both sides are the product default). The mixed
# fixture adds GGML_GAUDI_WEIGHT_ON_DEVICE=1.
#
# stages:
#   pp512_old_r1|pp512_old_r2|pp512_new_r1|pp512_new_r2  27B Q8 pp512 bench
#   pp1024_old|pp1024_new                                27B Q8 pp1024 bench
#   tg64_old|tg64_new                                    27B Q8 tg64 bench
#   pp1b_old|pp1b_new                                    1B Q8_0 pp512 bench
#   mixed_old|mixed_new                                  mixed F8/Q8 fixture pp512
#   text27_old|text27_new                                27B Q8 greedy text (327-tok prompt)
#   ops_new                                              test-backend-ops MUL_MAT battery
set -u
STAGE="${1:-}"
SIDE=""
KIND=""
case "$STAGE" in
    pp512_old_r1|pp512_old_r2|pp1024_old|tg64_old|pp1b_old|mixed_old|text27_old)
        SIDE=old ;;
    pp512_new_r1|pp512_new_r2|pp1024_new|tg64_new|pp1b_new|mixed_new|text27_new|ops_new)
        SIDE=new ;;
    *) echo "usage: $0 <pp512_{old,new}_r{1,2}|pp1024_{old,new}|tg64_{old,new}|pp1b_{old,new}|mixed_{old,new}|text27_{old,new}|ops_new>" >&2; exit 2 ;;
esac
case "$STAGE" in
    pp512_*)  KIND=pp512 ;;
    pp1024_*) KIND=pp1024 ;;
    tg64_*)   KIND=tg64 ;;
    pp1b_*)   KIND=pp1b ;;
    mixed_*)  KIND=mixed ;;
    text27_*) KIND=text ;;
    ops_new)  KIND=ops ;;
esac

TREE="${H1476LAND_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
if [ "$SIDE" = old ]; then
    SRC_TREE="${H1476LAND_SRC_TREE:-build_gaudi_h1472b}"
    DEF_REV="$(head -n 1 h1472b_rev.txt 2>/dev/null | tr -d '\r\n')"
    EXP_OBJ="3a83275929deff35d56899d5b996ca51"
    EXP_LIB="ed9e201b9de6c5b17f9d5af683e7b8d8"
else
    SRC_TREE="${H1476LAND_SRC_TREE:-build_gaudi_h1476_land}"
    DEF_REV="$(head -n 1 h1476land_rev.txt 2>/dev/null | tr -d '\r\n')"
    EXP_OBJ="1f629733e1fe41593e15009275700d77"
    EXP_LIB="55e6434b04b383608bee92c2296d4f7f"
fi
REV="${H1476LAND_SRC_REV:-$DEF_REV}"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1476land_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476land"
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
    pp512|pp1024|tg64|text)
        MODEL="$TREE/models/Qwen3.8-27B-q8.gguf" ;;
    pp1b)
        MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf" ;;
    mixed)
        MODEL="$TREE/../fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        [ -f "$MODEL" ] || MODEL="/mnt/fixtures_h1405/h1405_qwen4_lossless_l0_23_f8_l24_39_q8.gguf"
        EXTRA_ENV+=("GGML_GAUDI_WEIGHT_ON_DEVICE=1") ;;
    ops)
        MODEL="" ;;
esac
if [ "$KIND" != ops ]; then
    [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
fi
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})

# Long prompt (>300 tokens; 274 words). Identical in both text arms. Measured
# with the model's own ggml BPE vocab: 327 tokens, leaving room for -n 64 in -c 512.
PROMPT="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."

echo "=== h1476land $STAGE side=$SIDE kind=$KIND src_tree=$SRC_TREE rev=$REV @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "arm: $STAGE side=$SIDE kind=$KIND"
echo "source_tree: $SRC_TREE"
echo "source_rev: $REV"
echo "kernel_path: $KP"
echo "kernel_obj: $KOBJ"
echo "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
echo "kernel_obj_md5_expected: $EXP_OBJ $KOBJ"
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: ${MODEL:-(none)}"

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
    if [ "$tbytes" -eq 0 ]; then tempty=yes; else tempty=no; fi
    echo "TEXT_FILE tag=$STAGE path=$TEXTF sha256=$tsha bytes=$tbytes empty=$tempty"
    echo "TEXT_FILES tag=$STAGE stdout=$OUTF stderr=$ERRF"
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

case "$KIND" in
    pp512)  ARGS=(-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp1024) ARGS=(-p 1024 -n 0 -r 3 -ngl 99 -nkvo 0 -lm dio -v) ;;
    tg64)   ARGS=(-p 512 -n 64 -r 3 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp1b)   ARGS=(-p 512 -n 0 -r 5 -ngl 99 -lm dio -v) ;;
    mixed)  ARGS=(-p 512 -n 0 -r 3 -ngl 99 -nkvo 0 -lm mmap -v) ;;
esac
echo "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
for _e in "${allenv[@]}"; do echo "  env $_e"; done
echo "--- BEGIN $STAGE ---"
env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
rc=$?
echo "--- END $STAGE rc=$rc ---"
exit $rc
