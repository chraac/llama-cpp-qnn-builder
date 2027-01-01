#!/bin/bash
# h1500_arm.sh -- container-side arm for lane p3-l10-reloc (h1500 Item 0 trace + Items 2/3).
# Staged by h1500_launch.sh to <remote>/run_logs/h1500_arm.sh and invoked via
# run_device.sh -- env H1500_M=<mode> H1500_T=<tag> H1500_R=<run> ... bash /mnt/run_logs/h1500_arm.sh
# All GGML_GAUDI_*/GAUDI_* inherited vars are cleared for the child; only the
# arm's explicit knobs (H1500_K=1 -> GGML_GAUDI_L10_RELOC=1) are set (child env).
# Writes $OUT/$TAG.{log,stdout,stderr,summary.txt} under /mnt/run_logs/gaudi/h1500_<R>/.
# imgdump .bin payloads go under /mnt/run_logs/_assets/ (NOT fetched per arm by
# run_device.sh, which only pulls run_logs/gaudi/) so later arms do not re-tar them.
set -u
cd /mnt/build_gaudi || exit 1
MODE="${H1500_M:?need mode}"
TAG="${H1500_T:?need tag}"
RUN="${H1500_R:-default}"
OUT="/mnt/run_logs/gaudi/h1500_${RUN}"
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
case "${H1500_G:-q8}" in
    q8) MODEL="models/Qwen3.8-27B-q8.gguf" ;;
    1b) MODEL="models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf" ;;
esac

TO=1800
CMD=()
ENV=()

PROMPT327="The history of computing stretches across centuries, from mechanical calculating machines and punched-card tabulators to vacuum-tube mainframes, integrated circuits, and modern data centers. Each transition changed not only how quickly numbers could be processed but also who could afford to organize information at scale. Early room-sized computers demanded careful scheduling, because a single operator error could waste hours of expensive machine time. Later, time-sharing systems let many users work interactively on the same processor, and microprocessors eventually placed a complete computer on a single desk. Networks then connected those desks, turning isolated programs into shared services and creating new questions about privacy, reliability, and energy use. Today, engineers designing new machines face familiar trade-offs: performance against cost, generality against specialization, and convenience against control. Explain what the next major shift in computing might look like and why it could matter. Consider hardware advances such as specialized accelerators, memory systems that move data less often, and packaging that brings chips closer together. Consider software trends as well, including open standards, reproducible builds, smaller models, and tools that help programmers understand complex systems. Finally, discuss how institutions should evaluate promises of dramatic improvement, so that careful measurements and transparent benchmarks remain central to engineering decisions. A useful answer should separate near-term improvements that can be tested on ordinary workloads from speculative ideas that require new manufacturing processes, new programming models, or new social arrangements. It should also name concrete examples and explain which trade-offs would be acceptable to users and which would not. Mention at least two recent examples, and keep the explanation concise enough for a general technical audience while still being specific about mechanisms."

if [ "$MODE" = md5 ]; then
    CMD=(bash -c 'md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./gaudi-bringup ./kernels/dequant_q8_0_f16_gaudi2.o ./kernels/dequant_q4_0_f16_blk128_gaudi2.o ./kernels/tpc_func_lut.bin ./kernels/tpc_func_lut32.bin; ls -la libscal.so libhl_logger.so; echo "build_rev=$(cat build_rev.txt 2>/dev/null)"; for b in llama-bench llama-cli llama-perplexity test-backend-ops gaudi-bringup; do echo "LDD $b"; LD_LIBRARY_PATH=/mnt/build_gaudi ldd ./$b | grep "not found" || true; done')
    TO=120
else
    if [ "$MODE" = smoke ]; then
        ENV=("${CLEAR[@]}" "${COMMON[@]}" GGML_GAUDI_BATCH=1)
    else
        ENV=("${CLEAR[@]}" "${COMMON[@]}" GGML_GAUDI_BATCH=1 GGML_GAUDI_LAUNCH_TIMING=1)
    fi
    if [ "${H1500_K:-}" = "1" ]; then ENV+=("GGML_GAUDI_L10_RELOC=1"); fi

    case "$MODE" in
        smoke)
            CMD=(./gaudi-bringup smoke)
            TO=600
            ;;
        pp)
            Q="${H1500_Q:-512}"
            N="${H1500_N:-0}"
            NR="${H1500_NR:-5}"
            CMD=(./llama-bench -m "$MODEL" -p "$Q" -n "$N" -r "$NR" -ngl 99 -nkvo 0 -lm dio -v)
            TO=2400
            ;;
        tx)
            CMD=(./llama-cli -m "$MODEL" -c 512 -p "$PROMPT327" -n 64 --temp 0 -ngl 99 -lm dio -st)
            TO=1800
            ;;
        ppl)
            B="${H1500_B:-16}"
            CMD=(./llama-perplexity -m "$MODEL" -f /mnt/run_logs/_assets/h1363_ppl_corpus.txt -c 512 -b "$B" -ub "$B" --chunks 4 -ngl 99 -lm dio -v)
            TO=2400
            ;;
        bat)
            CMD=(./test-backend-ops test -b GAUDI0 -o MUL_MAT)
            TO=2400
            ;;
        imgdump)
            DDIR="/mnt/run_logs/_assets/h1500_img_${RUN}_${TAG}"
            mkdir -p "$DDIR" || exit 1
            ENV+=("GGML_GAUDI_IMG_HASH=$OUT/${TAG}_img.csv")
            ENV+=("GGML_GAUDI_IMG_DUMP=$DDIR")
            ENV+=("GGML_GAUDI_IMG_DUMP_RANGE=${H1500_DR:-0:32}")
            CMD=(./llama-bench -m "$MODEL" -p "${H1500_Q:-512}" -n 0 -r 1 -ngl 99 -nkvo 0 -lm dio -v)
            TO=1800
            ;;
        *)
            echo "unknown H1500_M=$MODE" >&2
            exit 2
            ;;
    esac
fi

{
    echo "=== h1500 arm tag=$TAG mode=$MODE @ $(date -u +%FT%TZ) ==="
    echo "child_env: ${ENV[*]:-<none>}"
    md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./llama-perplexity ./test-backend-ops ./gaudi-bringup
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
K_L10R=$(knob L10_RELOC)
K_PC=$(knob PASS_CACHE)
K_BA=$(knob BATCH)
K_LA=$(knob LAUNCH)
L10_FINAL=$(grep -a 'L10 pass cache FINAL' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
L10_CENSUS=$(grep -a 'L10 census' "$LOG" | tail -1 | sed -E 's/\x1b\[[0-9;]*m//g' || true)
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

IMG_HASH_LINES=0
IMG_BIN_FILES=0
IMG_BIN_BYTES=0
IMG_PAIRS_EQHASH=0
IMG_PAIRS_DIFFSIZE=0
IMG_PAIRS_COMPARED=0
if [ "$MODE" = imgdump ]; then
    CSV="$OUT/${TAG}_img.csv"
    DDIR="/mnt/run_logs/_assets/h1500_img_${RUN}_${TAG}"
    [ -f "$CSV" ] && IMG_HASH_LINES=$(wc -l < "$CSV" | tr -d ' ')
    IMG_BIN_FILES=$(ls "$DDIR"/img_*.bin 2>/dev/null | wc -l | tr -d ' ')
    IMG_BIN_BYTES=$(du -sb "$DDIR" 2>/dev/null | awk '{print $1}')
    python3 - "$CSV" "$DDIR" "$OUT/${TAG}_imgdiff.txt" <<'PY'
import os, sys, glob
from collections import Counter
csv, ddir, out = sys.argv[1], sys.argv[2], sys.argv[3]
meta = {}
if os.path.exists(csv):
    for line in open(csv):
        p = line.strip().split(",")
        if len(p) == 3:
            meta[int(p[0])] = (int(p[1]), p[2])
imgs = {}
for f in glob.glob(os.path.join(ddir, "img_*.bin")):
    n = int(os.path.basename(f)[4:-4])
    imgs[n] = open(f, "rb").read()
keys = sorted(imgs)
size_groups = {}
for k in keys:
    size_groups.setdefault(len(imgs[k]), []).append(k)
eqhash = 0
pairs_eq = 0
diffsize = 0
offset_counts = Counter()
phase = Counter()
pair_rows = []
compared = 0
for idx, i in enumerate(keys):
    for j in keys[idx+1:]:
        if len(imgs[i]) != len(imgs[j]):
            continue
        pairs_eq += 1
        hi = meta.get(i, (0, None))[1]
        hj = meta.get(j, (0, None))[1]
        if hi is not None and hi == hj:
            eqhash += 1
            continue
        if compared >= 40:
            continue
        compared += 1
        a, b = imgs[i], imgs[j]
        m8 = len(a) // 8 * 8
        va = memoryview(a[:m8]).cast("Q")
        vb = memoryview(b[:m8]).cast("Q")
        bad_words = [w for w in range(len(va)) if va[w] != vb[w]]
        ndiff = 0
        for w in bad_words:
            base = w * 8
            aw, bw = va[w], vb[w]
            for byte_i in range(8):
                if ((aw >> (8*byte_i)) & 0xFF) != ((bw >> (8*byte_i)) & 0xFF):
                    off = base + byte_i
                    offset_counts[off] += 1
                    phase[off % 8] += 1
                    ndiff += 1
        pair_rows.append((i, j, len(a), ndiff, len(bad_words)))
        if ndiff > len(a) * 0.25:
            diffsize += 1
with open(out, "w") as f:
    f.write(f"files={len(keys)} csv_rows={len(meta)} equal_size_pairs={pairs_eq} equal_hash_pairs={eqhash} diff_bytes_pairs_gt25pct={diffsize} compared={compared}\n")
    f.write("phase_mod8 " + " ".join(f"{m}:{phase[m]}" for m in range(8)) + "\n")
    f.write("pair_rows i j nbytes diff_bytes diff_qwords\n")
    for r in pair_rows[:40]:
        f.write("pair %d %d %d %d %d\n" % r)
    f.write("top_offsets off count (top 200)\n")
    for off, c in offset_counts.most_common(200):
        f.write(f"off {off} {c}\n")
PY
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
    echo "KNOB_L10_RELOC=${K_L10R:-missing}"
    echo "KNOB_PASS_CACHE=${K_PC:-missing}"
    echo "KNOB_BATCH=${K_BA:-missing}"
    echo "KNOB_LAUNCH=${K_LA:-missing}"
    echo "HL225_LINES=$(grep -ac 'hlthunk launcher\|^card: HL225' "$LOG" || true)"
    echo "MOCK_LINES=$(grep -ac 'MOCK launcher' "$LOG" || true)"
    echo "FAULT_LINES=$FAULTS"
    echo "L10_FINAL=$L10_FINAL"
    echo "L10_CENSUS=$L10_CENSUS"
    echo "BAT_LINE=$BAT_LINE"
    echo "PPL_FINAL=$PPL_FINAL"
    echo "PPL_CHUNK_COUNT=$CC"
    echo "PPL_CHUNK_SEQ_OK=$SEQ_OK"
    echo "PPL_CHUNKS_SHA=$PPL_CHUNKS_SHA"
    echo "PPL_CHUNKS_RAW=$PPL_CHUNKS_RAW"
    echo "TEXT_BYTES=$TEXT_BYTES"
    echo "TEXT_SHA=$TEXT_SHA"
    echo "IMG_HASH_LINES=$IMG_HASH_LINES"
    echo "IMG_BIN_FILES=$IMG_BIN_FILES"
    echo "IMG_BIN_BYTES=${IMG_BIN_BYTES:-0}"
    echo "BENCH_ROWS:"
    grep -aE '\|[[:space:]]*(pp[0-9]+|tg[0-9]+)[[:space:]]*\|' "$LOG" || true
} > "$OUT/$TAG.summary.txt"
exit 0
