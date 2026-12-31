#!/bin/bash
# Container-side flagless Q8 n=4 shape-window A/B arm:
# control = dev b871e1d (floor 8), candidate = small-N window n_tok>=4 for nrb<32 & k>=4096.
# All Q8 knobs UNSET via env -u on BOTH arms (compiled-in defaults only).
# Usage: H1497_Q4_TAG=<tag> H1497_Q4_KIND=<pp|tg64|text|ppl4|trace|battery> H1497_Q4_RUN_ID=<id> bash ./h1497_q4flag_arm.sh
set -u
cd /mnt/build_gaudi || exit 1
TAG="${H1497_Q4_TAG:?need tag}"
KIND="${H1497_Q4_KIND:?need kind}"
OUT="/mnt/run_logs/gaudi/h1497q4_${H1497_Q4_RUN_ID:-default}"
mkdir -p "$OUT" || exit 1
LOG="$OUT/$TAG.log"

CLEAR=()
while IFS='=' read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)

ENV_FLAGS=(-u GGML_GAUDI_Q4_STRIP_STORE_PARTS -u GGML_GAUDI_Q8_STRIP_STORE_PARTS -u GGML_GAUDI_Q4_KXN -u GGML_GAUDI_Q8_KXN -u GGML_GAUDI_HOST_ACT_STAGE -u GGML_GAUDI_PASS_CACHE)
BASE=(LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 GGML_GAUDI_REQUIRE_LUTS=1 GGML_GAUDI_BATCH=1 GGML_GAUDI_LAUNCH_TIMING=1)
TO=1200

if [ "$KIND" = pp ]; then
    CMD=(./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 64,128,256,512 -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
elif [ "$KIND" = tg64 ]; then
    CMD=(./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
elif [ "$KIND" = text ]; then
    PROMPT327="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."
    CMD=(./llama-cli -m models/Qwen3.8-27B-q4.gguf -c 512 -p "$PROMPT327" -n 64 --temp 0 -ngl 99 -lm dio -st)
elif [ "$KIND" = ppl4 ]; then
    CMD=(./llama-perplexity -m models/Qwen3.8-27B-q4.gguf -f /mnt/run_logs/_assets/h1363_ppl_corpus.txt -c 512 -b 512 --chunks 4 -ngl 99 -lm dio -v)
    TO=1800
elif [ "$KIND" = trace ]; then
    CMD=(./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 256 -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
elif [ "$KIND" = battery ]; then
    CMD=(./test-backend-ops test -b GAUDI0 -o MUL_MAT)
    TO=1800
else
    echo "unknown KIND=$KIND" >&2
    exit 2
fi

TRACE_VAL=()
if [ "$KIND" = trace ]; then
    TRACE_VAL=(GGML_GAUDI_CLAIM_TRACE=1)
fi

{
    echo "=== h1497 q4 flag ab tag=$TAG kind=$KIND @ $(date -u +%FT%TZ) ==="
    md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./kernels/dequant_q8_0_f16_gaudi2.o
    printf 'cmd:'; printf ' %q' "${CMD[@]}"; echo
} > "$LOG"

rc=0
timeout "$TO" env "${CLEAR[@]}" "${ENV_FLAGS[@]}" "${TRACE_VAL[@]}" "${BASE[@]}" \
    bash -c 'o=$1; e=$2; shift 2; "$@" > "$o" 2> "$e"' _ "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" "${CMD[@]}" </dev/null || rc=$?
cat "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" >> "$LOG"
echo "--- END $TAG rc=$rc ---" >> "$LOG"

FAULTS=$(grep -acE 'Compute error|MOCK launcher|\[PROF FAIL\]|page fault|device fault|tpc_hbw_rresp_err|completion STALLED|no usable device|exceeds LUT cache' "$LOG" || true)
SP_VAL=$(grep -aoE 'GGML_GAUDI_Q8_STRIP_STORE_PARTS=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
Q8_VAL=$(grep -aoE 'GGML_GAUDI_Q8_KXN=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
Q4K_VAL=$(grep -aoE 'GGML_GAUDI_Q4_KXN=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
HS_VAL=$(grep -aoE 'GGML_GAUDI_HOST_ACT_STAGE=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
BA_VAL=$(grep -aoE 'GGML_GAUDI_BATCH=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
Q4_ENG=$(grep -ac 'mme-mulmat seam: strip ENGAGED' "$LOG" || true)
Q4_PARTS_VAL=$(grep -aoE 'GGML_GAUDI_Q4_STRIP_STORE_PARTS=[^[:space:]]+' "$LOG" | tail -1 | cut -d= -f2-)
BAT_LINE=$(grep -aE '[0-9]+/[0-9]+ tests passed' "$LOG" | tail -1 | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' || true)
PPL_FINAL_LINE=$(grep -a 'Final estimate: PPL' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
PPL_FINAL=$(printf '%s\n' "$PPL_FINAL_LINE" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')
CL=$(grep -aE '\[[0-9]+\][0-9]+\.[0-9]+,' "$LOG" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | tr -d '\r\n' || true)
CC=0
[ -n "$CL" ] && CC=$(printf '%s' "$CL" | grep -oE '\[[0-9]+\][0-9]+\.[0-9]+,' | wc -l | tr -d ' ')
SEQ_OK=no
if [ "$KIND" = ppl4 ] && [ "$CC" = 4 ]; then
    if printf '%s\n' "$CL" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | sed -E 's/^\[([0-9]+)\].*/\1/' \
       | awk '{ if ($1 != NR) bad=1 } END { if (NR != 4) bad=1; exit (bad ? 1 : 0) }'; then
        SEQ_OK=yes
    fi
fi
PPL_CHUNKS_SHA=$(printf '%s\n' "$CL" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | sha256sum | awk '{print $1}')

{
    echo "TAG=$TAG"
    echo "KIND=$KIND"
    echo "ARM_RC=$rc"
    echo "LIB_SO_MD5=$(md5sum ./libggml-gaudi.so | awk '{print $1}')"
    echo "DEQ_OBJ_MD5=$(md5sum ./kernels/dequant_q8_0_f16_gaudi2.o | awk '{print $1}')"
    echo "DEQ4_OBJ_MD5=$(md5sum ./kernels/dequant_q4_0_f16_blk128_gaudi2.o | awk '{print $1}')"
    echo "TBO_MD5=$(md5sum ./test-backend-ops | awk '{print $1}')"
    echo "KNOB_SP=${SP_VAL:-missing}"
    echo "KNOB_Q8KXN=${Q8_VAL:-missing}"
    echo "KNOB_Q4KXN=${Q4K_VAL:-missing}"
    echo "KNOB_HOST_STAGE=${HS_VAL:-missing}"
    echo "KNOB_BATCH=${BA_VAL:-missing}"
    echo "HL225_LINES=$(grep -ac 'hlthunk launcher' "$LOG" || true)"
    echo "MOCK_LINES=$(grep -ac 'MOCK launcher' "$LOG" || true)"
    echo "FAULT_LINES=$FAULTS"
    echo "KNOB_Q4SP=${Q4_PARTS_VAL:-missing}"
    echo "Q4_ENG=$Q4_ENG"
    echo "BAT_LINE=$BAT_LINE"
    echo "PPL_FINAL=$PPL_FINAL"
    echo "PPL_CHUNK_COUNT=$CC"
    echo "PPL_CHUNK_SEQ_OK=$SEQ_OK"
    echo "PPL_CHUNKS_SHA=$PPL_CHUNKS_SHA"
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
    echo "BENCH_ROWS:"
    grep -aE '\|[[:space:]]*(pp[0-9]+|tg[0-9]+)[[:space:]]*\|' "$LOG" || true
} > "$OUT/$TAG.summary.txt"
exit 0
