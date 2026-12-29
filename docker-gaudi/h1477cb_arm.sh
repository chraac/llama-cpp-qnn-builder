#!/bin/bash
# h1477cb Q8 strip CB-residency gate arms (run inside the device container from
# /mnt/build_gaudi, the card host's single build slot). One invocation = one
# process = one arm. All arms use the SAME product tree
# (build_gaudi_h1477_cb2, lane h1477-strip-cb-resident rebased on dev tip
# 3b1a84d80a); only the knob differs:
#   off arms: GGML_GAUDI_MME_CB_RESIDENT=0 (legacy shared slot-3 path)
#   on arms : GGML_GAUDI_MME_CB_RESIDENT unset (default ON)
# The launcher syncs the product tree into the slot and passes
#   H1477CB_SRC_TREE=build_gaudi_h1477_cb2
#   H1477CB_SRC_REV=<rev>
# The slot's libggml-gaudi.so and kernels/dequant_q8_0_f16_gaudi2.o md5s are
# gated against the lane's expected values before any run, so an unswapped or
# half-swapped slot aborts the arm instead of measuring the wrong tree.
#
# Base env as h1476land (BATCH=1 + LAUNCH_TIMING=1); every inherited
# GGML_GAUDI_*/GAUDI_* knob is cleared first and GGML_GAUDI_Q8_KXN is left
# unset (flagless proof: the product default).
#
# stages:
#   pp32_off_r1|pp32_off_r2|pp32_on_r1|pp32_on_r2      27B Q8 pp32 bench
#   pp64_off|pp64_on                                   27B Q8 pp64 bench
#   pp512_off_r1|pp512_off_r2|pp512_on_r1|pp512_on_r2  27B Q8 pp512 bench
#   text327_off|text327_on                             27B Q8 greedy text (~327-tok prompt)
#   ops_on                                             test-backend-ops MUL_MAT battery (knob unset)
#   ops_trace_on                                       same battery + GGML_GAUDI_CLAIM_TRACE=1
#   rung_on                                            gaudi-bringup dequant_q8_0_f16 (DQ8B)
set -u
STAGE="${1:-}"
KNOB=""
KIND=""
case "$STAGE" in
    pp32_off_r1|pp32_off_r2|pp32_on_r1|pp32_on_r2)     KIND=pp32 ;;
    pp64_off|pp64_on)                                  KIND=pp64 ;;
    pp512_off_r1|pp512_off_r2|pp512_on_r1|pp512_on_r2) KIND=pp512 ;;
    text327_off|text327_on)                            KIND=text ;;
    ops_on)                                            KIND=ops ;;
    ops_trace_on)                                      KIND=ops_trace ;;
    rung_on)                                           KIND=rung ;;
    *)
        echo "usage: $0 <pp32_{off,on}_r{1,2}|pp64_{off,on}|pp512_{off,on}_r{1,2}|text327_{off,on}|ops_on|ops_trace_on|rung_on>" >&2
        exit 2 ;;
esac
case "$STAGE" in
    *_off|*_off_*) KNOB=off ;;
    *)             KNOB=on ;;
esac

TREE="${H1477CB_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
SRC_TREE="${H1477CB_SRC_TREE:-build_gaudi_h1477_cb2}"
DEF_REV="$(head -n 1 h1477cb_rev.txt 2>/dev/null | tr -d '\r\n')"
REV="${H1477CB_SRC_REV:-$DEF_REV}"
REV="$(printf '%s' "$REV" | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1477cb_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1477cb"
mkdir -p "$OUT" || exit 1

KP="$TREE/kernels"
KOBJ="$KP/dequant_q8_0_f16_gaudi2.o"
EXP_OBJ="095440575458ea232ac6e99d281cc49c"
EXP_LIB="3375f1c44a274cd346a64a438c04b6f3"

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
if [ "$KNOB" = off ]; then
    EXTRA_ENV+=("GGML_GAUDI_MME_CB_RESIDENT=0")
fi
if [ "$KIND" = ops_trace ]; then
    EXTRA_ENV+=("GGML_GAUDI_CLAIM_TRACE=1")
fi
allenv=("${BASE[@]}" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"})
MODEL=""
case "$KIND" in
    pp512|pp32|pp64|text) MODEL="$TREE/models/Qwen3.8-27B-q8.gguf" ;;
esac
if [ -n "$MODEL" ]; then
    [ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }
fi

# Long prompt (>300 tokens; 274 words). Identical in both text arms (verbatim
# from h1476_kxn_arm.sh). Measured with the model's own ggml BPE vocab: 327
# tokens, leaving room for -n 64 in -c 512.
PROMPT="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."

echo "=== h1477cb $STAGE knob=$KNOB kind=$KIND src_tree=$SRC_TREE rev=$REV @ $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "arm: $STAGE knob=$KNOB kind=$KIND"
echo "source_tree: $SRC_TREE"
echo "source_rev: $REV"
echo "knob: GGML_GAUDI_MME_CB_RESIDENT=$([ "$KNOB" = off ] && echo 0 || echo '(unset)')"
echo "kernel_path: $KP"
echo "kernel_obj: $KOBJ"
echo "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
echo "kernel_obj_md5_expected: $EXP_OBJ $KOBJ"
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./gaudi-bringup ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: ${MODEL:-(none)}"
echo "q8_kxn_env: $(env | grep -c '^GGML_GAUDI_Q8_KXN=' || true)"

got_obj="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
got_lib="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}' | tr -d '\r')"
if [ "$got_obj" != "$EXP_OBJ" ] || [ "$got_lib" != "$EXP_LIB" ]; then
    echo "STOP: slot tree does not match lane obj=${got_obj:-missing} expected=$EXP_OBJ lib=${got_lib:-missing} expected=$EXP_LIB"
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

if [ "$KIND" = ops ] || [ "$KIND" = ops_trace ]; then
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
    pp512) ARGS=(-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp64)  ARGS=(-p 64 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    pp32)  ARGS=(-p 32 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
esac
echo "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
for _e in "${allenv[@]}"; do echo "  env $_e"; done
echo "--- BEGIN $STAGE ---"
env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
rc=$?
echo "--- END $STAGE rc=$rc ---"
exit $rc
