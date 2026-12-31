#!/bin/bash
# Container-side one-shot flagless STORE_PARTS A/B arm (Q8_STRIP_STORE_PARTS
# removed via env -u on every arm; both trees use their compiled-in default).
# Usage: H1492_FLAG_TAG=<tag> H1492_FLAG_KIND=<pp|tg64|text> bash ./h1492_flag_arm.sh
set -u
TAG="${H1492_FLAG_TAG:?need tag}"
KIND="${H1492_FLAG_KIND:?need kind}"
OUT="/mnt/run_logs/gaudi/h1492flag_${H1492_FLAG_RUN_ID:-default}"
mkdir -p "$OUT"
LOG="$OUT/$TAG.log"
SUM="$OUT/$TAG.summary.txt"

# Clean environment: drop all inherited GGML_GAUDI_*/GAUDI_* then set explicit set.
CLEAR=()
while IFS='=' read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)

BENCH_ARGS=()
if [ "$KIND" = pp ]; then
    BENCH_ARGS=(-p 128,256,512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
    CMD=(./llama-bench -m models/Qwen3.8-27B-q8.gguf "${BENCH_ARGS[@]}")
elif [ "$KIND" = pp512 ]; then
    CMD=(./llama-bench -m models/Qwen3.8-27B-q8.gguf -p 512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
elif [ "$KIND" = tg64 ]; then
    CMD=(./llama-bench -m models/Qwen3.8-27B-q8.gguf -p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
else
    PROMPT327="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."
    CMD=(./llama-cli -m models/Qwen3.8-27B-q8.gguf -c 512 -p "$PROMPT327" -n 64 --temp 0 -ngl 99 -lm dio -st)
fi

{
    echo "=== h1492 flag ab tag=$TAG kind=$KIND @ $(date -u +%FT%TZ) ==="
    md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./test-backend-ops ./kernels/dequant_q8_0_f16_gaudi2.o
    printf 'cmd:'; printf ' %q' "${CMD[@]}"; echo
} > "$LOG"

rc=0
timeout 1200 env "${CLEAR[@]}" -u GGML_GAUDI_Q8_STRIP_STORE_PARTS -u GGML_GAUDI_Q8_KXN -u GGML_GAUDI_CAST_BODY \
    LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib \
    GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
    GGML_GAUDI_REQUIRE_DEVICE=1 GGML_GAUDI_REQUIRE_LUTS=1 \
    GGML_GAUDI_LAUNCH_TIMING=1 GGML_GAUDI_BATCH=1 \
    bash -c 'o=$1; e=$2; shift 2; "$@" > "$o" 2> "$e"' _ "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" "${CMD[@]}" || rc=$?
cat "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" >> "$LOG"
echo "--- END $TAG rc=$rc ---" >> "$LOG"

FAULTS=$(grep -acE 'Compute error|MOCK launcher|page fault|device fault|\[PROF FAIL\]' "$LOG" || true)
SP_VAL=$(grep -aoE 'GGML_GAUDI_Q8_STRIP_STORE_PARTS=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
Q8_VAL=$(grep -aoE 'GGML_GAUDI_Q8_KXN=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
BATCH_VAL=$(grep -aoE 'GGML_GAUDI_BATCH=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
HL225=$(grep -ac 'hlthunk launcher' "$LOG" || true)
MOCK=$(grep -ac 'MOCK launcher' "$LOG" || true)
{
    echo "TAG=$TAG"
    echo "KIND=$KIND"
    echo "ARM_RC=$rc"
    echo "LIB_SO_MD5=$(md5sum ./libggml-gaudi.so | awk '{print $1}')"
    echo "KNOB_SP=${SP_VAL:-missing}"
    echo "KNOB_Q8KXN=${Q8_VAL:-missing}"
    echo "KNOB_BATCH=${BATCH_VAL:-missing}"
    echo "HL225_LINES=$HL225"
    echo "MOCK_LINES=$MOCK"
    echo "FAULT_LINES=$FAULTS"
    echo "BENCH_ROWS:"
    grep -aE '\|[[:space:]]*(pp[0-9]+|tg[0-9]+)[[:space:]]*\|' "$LOG" || true
    if [ "$KIND" = text ]; then
        TXT="$OUT/${TAG}_text.txt"
        python3 - "$OUT/$TAG" "$TXT" <<'PY'
import sys
o = open(sys.argv[1] + ".stdout", encoding="utf-8", errors="replace").read()
i = o.find("\n> ")
j = o.find("\n\n[ Prompt:")
resp = o[i + 3:j] if (i >= 0 and j > i) else o
import re
resp = re.sub(r'\x1b\[[0-9;]*m', '', resp)
resp = "".join(l for l in resp.splitlines(keepends=True) if not l.lstrip().startswith("[gaudi"))
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(resp)
PY
        echo "TEXT_BYTES=$(wc -c < "$TXT" | tr -d ' ')"
        echo "TEXT_SHA=$(sha256sum "$TXT" | awk '{print $1}')"
    fi
} > "$SUM"
exit 0
