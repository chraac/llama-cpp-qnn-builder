#!/bin/bash
# h1505_arm.sh -- container-side arm for lane p3-listcache-k2 Phase 2.
# Staged by h1505_launch.sh to <remote>/run_logs/h1505_arm.sh and invoked via
# run_device.sh -- env H1505_M=<mode> H1505_T=<tag> H1505_R=<run> ... bash /mnt/run_logs/h1505_arm.sh
# All GGML_GAUDI_*/GAUDI_* inherited vars are cleared for the child; only the
# arm's explicit knobs (H1505_L/H1505_P/H1505_K/H1505_C) are set (child env).
# Writes $OUT/$TAG.{log,stdout,stderr,summary.txt} under /mnt/run_logs/gaudi/h1505_<R>/.
set -u
cd /mnt/build_gaudi || exit 1
MODE="${H1505_M:?need mode}"
TAG="${H1505_T:?need tag}"
RUN="${H1505_R:-default}"
OUT="/mnt/run_logs/gaudi/h1505_${RUN}"
mkdir -p "$OUT" || exit 1
LOG="$OUT/$TAG.log"

CLEAR=()
while IFS='=' read -r k _; do
    case "$k" in GGML_GAUDI_*|GAUDI_*) CLEAR+=(-u "$k") ;; esac
done < <(env)

COMMON=(LD_LIBRARY_PATH=/mnt/build_gaudi:/usr/local/lib GGML_GAUDI_LAUNCH=hlthunk \
        GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 \
        GGML_GAUDI_REQUIRE_LUTS=1)

MODEL=""
case "${H1505_G:-}" in
    q4) MODEL="models/Qwen3.8-27B-q4.gguf" ;;
    q8) MODEL="models/Qwen3.8-27B-q8.gguf" ;;
esac

TO=1200
CMD=()
ENV=()

PROMPT327="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."

if [ "$MODE" = md5 ]; then
    CMD=(bash -c 'md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./gaudi-bringup ./kernels/dequant_q8_0_f16_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_gaudi2.o; echo "build_rev=$(cat build_rev.txt 2>/dev/null)"; echo LDD_PPL; ldd ./llama-perplexity; echo LDD_BENCH; ldd ./llama-bench; echo LDD_CLI; ldd ./llama-cli; echo LDD_TBO; ldd ./test-backend-ops; echo LDD_BRINGUP; ldd ./gaudi-bringup; echo VERSION; ./llama-bench --version 2>&1 | head -4')
    TO=120
else
    if [ "$MODE" = rv ] || [ "$MODE" = rt ]; then
        # rung arms: match h1499 env exactly (no LAUNCH_TIMING)
        ENV=("${CLEAR[@]}" "${COMMON[@]}" GGML_GAUDI_BATCH=1)
    else
        # product arms: match h1498 env (LAUNCH_TIMING on)
        ENV=("${CLEAR[@]}" "${COMMON[@]}" GGML_GAUDI_BATCH=1 GGML_GAUDI_LAUNCH_TIMING=1)
    fi
    if [ "${H1505_L:-}" = 0 ]; then ENV+=("GGML_GAUDI_SCAL_PASS_LIST_CACHE=0"); fi
    if [ "${H1505_P:-}" = 1 ]; then ENV+=("GGML_GAUDI_SCAL_PASS_TIMING=1"); fi
    if [ -n "${H1505_K:-}" ]; then ENV+=("GGML_GAUDI_Q4_KXN_STRIP_ROWS=${H1505_K}"); fi
    if [ "${H1505_C:-}" = 1 ]; then ENV+=("GGML_GAUDI_CLAIM_TRACE=1"); fi

    case "$MODE" in
        rv)
            CMD=(./gaudi-bringup q8_sram_weight arms=verify rows=all ntoks=all verify=1 timing=0)
            TO=1800
            ;;
        rt)
            ARMS="${H1505_A:?need arms}"
            ROWS="${H1505_O:-1024,2048,3072,3584,4096}"
            NTOKS="${H1505_N:-2}"
            CMD=(./gaudi-bringup q8_sram_weight arms="$ARMS" rows="$ROWS" ntoks="$NTOKS" runs=20 warmup=5 passes=3 verify=0 timing=1)
            TO=900
            ;;
        pre)
            CMD=(./llama-bench -m "$MODEL" -p 128 -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
            TO=1200
            ;;
        pp)
            QS="${H1505_Q:-128,256,512}"
            CMD=(./llama-bench -m "$MODEL" -p "$QS" -n 0 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
            TO=2400
            ;;
        tg)
            CMD=(./llama-bench -m "$MODEL" -p 0 -n 64 -r 5 -ngl 99 -nkvo 0 -lm dio -v)
            TO=1800
            ;;
        tx)
            CMD=(./llama-cli -m "$MODEL" -c 512 -p "$PROMPT327" -n 64 --temp 0 -ngl 99 -lm dio -st)
            TO=1800
            ;;
        ppl)
            B="${H1505_B:-16}"
            CMD=(./llama-perplexity -m "$MODEL" -f /mnt/run_logs/_assets/h1363_ppl_corpus.txt -c 512 -b "$B" -ub "$B" --chunks 4 -ngl 99 -lm dio -v)
            TO=2400
            ;;
        bat)
            CMD=(./test-backend-ops test -b GAUDI0 -o MUL_MAT)
            TO=2400
            ;;
        *)
            echo "unknown H1505_M=$MODE" >&2
            exit 2
            ;;
    esac
fi

{
    echo "=== h1505 arm tag=$TAG mode=$MODE @ $(date -u +%FT%TZ) ==="
    echo "child_env: ${ENV[*]:-<none>}"
    md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./gaudi-bringup ./kernels/dequant_q8_0_f16_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_gaudi2.o
    echo "build_rev=$(cat build_rev.txt 2>/dev/null)"
    printf 'cmd:'; printf ' %q' "${CMD[@]}"; echo
} > "$LOG"

rc=0
if [ "$MODE" = md5 ]; then
    timeout "$TO" bash -c 'o=$1; e=$2; shift 2; "$@" > "$o" 2> "$e"' _ "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" "${CMD[@]}" </dev/null || rc=$?
else
    timeout "$TO" env "${ENV[@]}" bash -c 'o=$1; e=$2; shift 2; "$@" > "$o" 2> "$e"' _ "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" "${CMD[@]}" </dev/null || rc=$?
fi
cat "$OUT/$TAG.stdout" "$OUT/$TAG.stderr" >> "$LOG"
echo "--- END $TAG rc=$rc ---" >> "$LOG"

FAULTS=$(grep -acE 'Compute error|MOCK launcher|\[PROF FAIL\]|page fault|device fault|tpc_hbw_rresp_err|completion STALLED|no usable device|exceeds LUT cache|PMMU|SRAM_SAFETY_FAIL|HMMU' "$LOG" || true)
KNOBLINE=$(grep -a '^\[gaudi-knobs\]' "$LOG" | tail -1 || true)
knob() { printf '%s\n' "$KNOBLINE" | grep -aoE "GGML_GAUDI_$1=[^ ]*" | tail -1 | cut -d= -f2-; }
K_Q4ROWS=$(knob Q4_KXN_STRIP_ROWS)
K_Q4SP=$(knob Q4_STRIP_STORE_PARTS)
K_Q8SP=$(knob Q8_STRIP_STORE_PARTS)
K_Q4KXN=$(knob Q4_KXN)
K_Q8KXN=$(knob Q8_KXN)
K_LST=$(knob SCAL_PASS_LIST_CACHE)
K_PT=$(knob SCAL_PASS_TIMING)
K_MLST=$(knob MME_LIST_CACHE)
K_PC=$(knob PASS_CACHE)
K_BA=$(knob BATCH)
K_LA=$(knob LAUNCH)
K_CT=$(knob CLAIM_TRACE)
L10_FINAL=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
L10_CENSUS=$(grep -a 'L10 census' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
SCAL_LINES=$(grep -ac '\[gaudi-scal-cache\]' "$LOG" || true)
SCAL_FINAL=$(grep -a 'scal list cache FINAL' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
SCAL_TIMING=$(grep -a '^\[scal-pass-timing\]' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
COPY_BYTES=$(grep -a 'copy bytes:' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
LUT_LINE=$(grep -a 'TPC function LUT arena' "$LOG" | head -1 || true)
VP=$(grep -ac '^VERIFY_PASS ' "$LOG" || true)
VBAD=$(grep -a '^VERIFY_PASS ' "$LOG" | grep -acE 'mismatches=[1-9]|hbm_bitdiff=[1-9]|outside_bad=[1-9]|sram_outside_bad=[1-9]|b_mismatches=[1-9]' || true)
SRAMSAFE_LINE=$(grep -a '^SRAMSAFE status=' "$LOG" | head -1 || true)
FAIL_LINES=$(grep -ac '^\[SRAMWT FAIL\]' "$LOG" || true)
DONE_LINE=$(grep -a '^\[SRAMWT DONE\]' "$LOG" | tail -1 || true)
PASS_MARKER=$(grep -a '^\[SRAMWT PASS\]\|^\[SRAMWT FAIL\]' "$LOG" | tail -1 || true)
SWSUM_N=$(grep -ac '^SWSUM ' "$LOG" || true)
SWDERIV_N=$(grep -ac '^SWDERIV ' "$LOG" || true)
K2_LINES=$(grep -ac 'K=2 cumulative pair' "$LOG" || true)
K2_ENGAGED=$(grep -ac 'strip ENGAGED' "$LOG" || true)
CLAIM_REFUSED=$(grep -ac 'strip claim refused' "$LOG" || true)
BAT_LINE=$(grep -aE '[0-9]+/[0-9]+ tests passed' "$LOG" | tail -1 | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' || true)
PPL_FINAL_LINE=$(grep -a 'Final estimate: PPL' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
PPL_FINAL=$(printf '%s\n' "$PPL_FINAL_LINE" | sed -nE 's/.*PPL = ([0-9.]+).*/\1/p')
CL=$(grep -aE '\[[0-9]+\][0-9]+\.[0-9]+,' "$LOG" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | tr -d '\r\n' || true)
CC=0
[ -n "$CL" ] && CC=$(printf '%s' "$CL" | grep -oE '\[[0-9]+\][0-9]+\.[0-9]+,' | wc -l | tr -d ' ')
SEQ_OK=no
if [ "$MODE" = ppl ] && [ "$CC" = 4 ]; then
    if printf '%s\n' "$CL" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | sed -E 's/^\[([0-9]+)\].*/\1/' \
       | awk '{ if ($1 != NR) bad=1 } END { if (NR != 4) bad=1; exit (bad ? 1 : 0) }'; then
        SEQ_OK=yes
    fi
fi
PPL_CHUNKS_SHA=$(printf '%s\n' "$CL" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | sha256sum | awk '{print $1}')
PPL_CHUNKS_RAW=$(printf '%s' "$CL" | grep -aoE '\[[0-9]+\][0-9]+\.[0-9]+,' | paste -sd' ' - | tr -d '\r')
TEXT_BYTES=missing
TEXT_SHA=missing
if [ "$MODE" = tx ]; then
    TXT="$OUT/${TAG}_text.txt"
    python3 - "$OUT/$TAG" "$TXT" <<'PY'
import re
import sys
o = open(sys.argv[1] + ".stdout", encoding="utf-8", errors="replace").read()
i = o.find("\n> ")
j = o.find("\n\n[ Prompt:")
resp = o[i + 3:j] if (i >= 0 and j > i) else o
resp = re.sub(r'\x1b\[[0-9;]*m', '', resp)
resp = "".join(l for l in resp.splitlines(keepends=True) if not l.lstrip().startswith("[gaudi"))
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(resp)
PY
    TEXT_BYTES=$(wc -c < "$TXT" | tr -d ' ')
    TEXT_SHA=$(sha256sum "$TXT" | awk '{print $1}')
fi

{
    echo "TAG=$TAG"
    echo "MODE=$MODE"
    echo "ARM_RC=$rc"
    echo "LIB_SO_MD5=$(md5sum ./libggml-gaudi.so | awk '{print $1}')"
    echo "BENCH_MD5=$(md5sum ./llama-bench | awk '{print $1}')"
    echo "CLI_MD5=$(md5sum ./llama-cli | awk '{print $1}')"
    echo "PPL_MD5=$(md5sum ./llama-perplexity | awk '{print $1}')"
    echo "TBO_MD5=$(md5sum ./test-backend-ops | awk '{print $1}')"
    echo "BRINGUP_MD5=$(md5sum ./gaudi-bringup | awk '{print $1}')"
    echo "DEQ_OBJ_MD5=$(md5sum ./kernels/dequant_q8_0_f16_gaudi2.o | awk '{print $1}')"
    echo "DEQ4_OBJ_MD5=$(md5sum ./kernels/dequant_q4_0_f16_blk128_gaudi2.o | awk '{print $1}')"
    echo "BUILD_REV=$(cat build_rev.txt 2>/dev/null | tr -d '\r\n')"
    echo "KNOB_LINE_PRESENT=$([ -n "$KNOBLINE" ] && echo yes || echo no)"
    echo "KNOB_Q4ROWS=${K_Q4ROWS:-missing}"
    echo "KNOB_Q4SP=${K_Q4SP:-missing}"
    echo "KNOB_Q8SP=${K_Q8SP:-missing}"
    echo "KNOB_Q4KXN=${K_Q4KXN:-missing}"
    echo "KNOB_Q8KXN=${K_Q8KXN:-missing}"
    echo "KNOB_LIST_CACHE=${K_LST:-missing}"
    echo "KNOB_PASS_TIMING=${K_PT:-missing}"
    echo "KNOB_MME_LIST_CACHE=${K_MLST:-missing}"
    echo "KNOB_PASS_CACHE=${K_PC:-missing}"
    echo "KNOB_BATCH=${K_BA:-missing}"
    echo "KNOB_LAUNCH=${K_LA:-missing}"
    echo "KNOB_CLAIM_TRACE=${K_CT:-missing}"
    echo "HL225_LINES=$(grep -ac 'hlthunk launcher' "$LOG" || true)"
    echo "MOCK_LINES=$(grep -ac 'MOCK launcher' "$LOG" || true)"
    echo "FAULT_LINES=$FAULTS"
    echo "LUT_LINE=$LUT_LINE"
    echo "L10_FINAL=$L10_FINAL"
    echo "L10_CENSUS=$L10_CENSUS"
    echo "SCAL_CACHE_LINES=$SCAL_LINES"
    echo "SCAL_LIST_CACHE_FINAL=$SCAL_FINAL"
    echo "SCAL_PASS_TIMING_LINE=$SCAL_TIMING"
    echo "COPY_BYTES_LINE=$COPY_BYTES"
    echo "K2_LINES=$K2_LINES"
    echo "K2_ENGAGED=$K2_ENGAGED"
    echo "CLAIM_REFUSED=$CLAIM_REFUSED"
    echo "VERIFY_PASS=$VP"
    echo "VERIFY_PASS_BAD=$VBAD"
    echo "SRAMSAFE_LINE=$SRAMSAFE_LINE"
    echo "FAIL_LINES=$FAIL_LINES"
    echo "DONE_LINE=$DONE_LINE"
    echo "PASS_MARKER=$PASS_MARKER"
    echo "SWSUM_N=$SWSUM_N"
    echo "SWDERIV_N=$SWDERIV_N"
    echo "BAT_LINE=$BAT_LINE"
    echo "PPL_FINAL=$PPL_FINAL"
    echo "PPL_CHUNK_COUNT=$CC"
    echo "PPL_CHUNK_SEQ_OK=$SEQ_OK"
    echo "PPL_CHUNKS_SHA=$PPL_CHUNKS_SHA"
    echo "PPL_CHUNKS_RAW=$PPL_CHUNKS_RAW"
    echo "TEXT_BYTES=$TEXT_BYTES"
    echo "TEXT_SHA=$TEXT_SHA"
    echo "BENCH_ROWS:"
    grep -aE '\|[[:space:]]*(pp[0-9]+|tg[0-9]+)[[:space:]]*\|' "$LOG" || true
} > "$OUT/$TAG.summary.txt"
exit 0
