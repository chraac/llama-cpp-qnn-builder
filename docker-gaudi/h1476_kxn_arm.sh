#!/bin/bash
# h1476 Q8 dequant r4 in-product A/B arms (run inside the device container
# from /mnt/build_gaudi; product tree build_gaudi_h1472b, rev 6a96d952ca).
#
# The product binary hardcodes kernel name dequant_q8_0_f16. The shipped arms
# use the tree's own kernels/; the r4 arms point GGML_GAUDI_KERNEL_PATH at a
# copy of the product kernels with dequant_q8_0_f16_gaudi2.o replaced by the
# h1476 r4 object (under /mnt/run_logs/gaudi/h1476_kxn/kernels_r4).
#
# Base env as h1472_q8kxn (BATCH=1 + LAUNCH_TIMING=1); every inherited
# GGML_GAUDI_*/GAUDI_* knob is cleared first, GGML_GAUDI_Q8_KXN is left unset
# (default AUTO route). One invocation = one process = one arm.
#
# stages:
#   pp27_ship_1|pp27_r4_1|pp27_r4_2|pp27_ship_2   27B Q8 pp512 bench
#   text27_ship|text27_r4                        27B Q8 greedy text (>300 tok prompt)
#   pp1b_ship|pp1b_r4                            1B Q8_0 pp512 bench
#   ops_mulmat_r4                                test-backend-ops MUL_MAT (r4 kernels)
set -u
STAGE="${1:-}"
ARM_KIND=""
KIND=""
case "$STAGE" in
    pp27_ship_1|pp27_ship_2) ARM_KIND=shipped; KIND=bench27 ;;
    pp27_r4_1|pp27_r4_2)     ARM_KIND=r4;      KIND=bench27 ;;
    text27_ship)             ARM_KIND=shipped; KIND=text ;;
    text27_r4)               ARM_KIND=r4;      KIND=text ;;
    pp1b_ship)               ARM_KIND=shipped; KIND=bench1b ;;
    pp1b_r4)                 ARM_KIND=r4;      KIND=bench1b ;;
    ops_mulmat_r4)           ARM_KIND=r4;      KIND=ops ;;
    *) echo "usage: $0 <pp27_ship_1|pp27_r4_1|pp27_r4_2|pp27_ship_2|text27_ship|text27_r4|pp1b_ship|pp1b_r4|ops_mulmat_r4>" >&2; exit 2 ;;
esac

TREE="${H1476_KXN_TREE:-/mnt/build_gaudi}"
cd "$TREE" || exit 1
REV="$(head -n 1 h1472b_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV="h1472_unknown"
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi/h1476_kxn"
mkdir -p "$OUT" || exit 1

if [ "$ARM_KIND" = r4 ]; then
    KP="${H1476_KXN_R4_KERNELS:-/mnt/run_logs/gaudi/h1476_kxn/kernels_r4}"
    EXP_MD5="e9e2b4090e6d167fae8a2c8d79ec2e57"
else
    KP="$TREE/kernels"
    EXP_MD5="3a83275929deff35d56899d5b996ca51"
fi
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
allenv=("${BASE[@]}")

# Long prompt (>300 tokens; 274 words). Identical in both text arms. Measured
# with the model's own ggml BPE vocab: 327 tokens, leaving room for -n 64 in -c 512.
PROMPT="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."

case "$KIND" in
    bench27|text|ops) MODEL="$TREE/models/Qwen3.8-27B-q8.gguf" ;;
    bench1b)          MODEL="$TREE/models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf" ;;
esac
[ -f "$MODEL" ] || { echo "model missing: $MODEL" >&2; exit 1; }

echo "=== h1476 kxn $STAGE arm=$ARM_KIND @ rev=$REV $(date -u +%FT%TZ) host=$(hostname 2>/dev/null) tree=$TREE ==="
echo "arm: $STAGE arm_kind=$ARM_KIND kind=$KIND"
echo "kernel_path: $KP"
echo "kernel_obj: $KOBJ"
echo "kernel_obj_md5: $(md5sum "$KOBJ" 2>/dev/null | tr -d '\r')"
echo "kernel_obj_md5_expected: $EXP_MD5 $KOBJ"
echo "binary_md5: $(md5sum ./llama-bench ./llama-cli ./test-backend-ops ./libggml-gaudi.so ./libscal.so ./libhl_logger.so 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "luts_md5: $(md5sum "$KP/tpc_func_lut.bin" "$KP/tpc_func_lut32.bin" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
echo "model: $MODEL"

got_md5="$(md5sum "$KOBJ" 2>/dev/null | awk '{print $1}' | tr -d '\r')"
if [ "$got_md5" != "$EXP_MD5" ]; then
    echo "STOP: kernel object md5 mismatch got=${got_md5:-missing} expected=$EXP_MD5 path=$KOBJ"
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
    bench27) ARGS=(-p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v) ;;
    bench1b) ARGS=(-p 512 -n 0 -r 5 -ngl 99 -lm dio -v) ;;
esac
echo "cmd: ./llama-bench -m $MODEL ${ARGS[*]}"
for _e in "${allenv[@]}"; do echo "  env $_e"; done
echo "--- BEGIN $STAGE ---"
env "${allenv[@]}" ./llama-bench -m "$MODEL" "${ARGS[@]}" </dev/null
rc=$?
echo "--- END $STAGE rc=$rc ---"
exit $rc
