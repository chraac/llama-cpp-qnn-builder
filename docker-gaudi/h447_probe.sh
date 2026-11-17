#!/bin/bash
# h447 -- deployment scaling pp32..pp1024 and the reproducibility band (card slot 3).
#
# WHY THIS DRIVER EXISTS
#   Every §7 conclusion in the deck is pp32 (and tg16). Real serving prefills
#   hundreds of tokens. h441 also showed identical binaries moving 0.5-2.3 %
#   between sessions, so a cross-session pp512 number is unmeasurable. This
#   driver takes the column sweep, one profiling carrier at pp512, and the
#   per-cell band, all at one rev.
#
# IDENTITY (verify before running)
#   dev    h:/code/cpp/ml/llama.cpp @ b4baab5fc, clean
#   build  build_gaudi_h445 (PROFILING=on; PROFILE is OFF for every arm below
#          except prof512, so the sweep is the shipped code path)
#   card   chraac@192.168.1.115, HL-225
#
# ARMS (one model load per invocation -- llama-bench takes a -p list)
#   sweep1    27B -p 32,128,256,512,1024 -n 0 -r 2   (forward)
#   sweep2    same, list reversed                      (reversed pair)
#   prof512   27B -p 512 -n 0 -r 1, PROFILE on        (device row only)
#   band      27B -p 32 -n 16 -r 5; 1B Q4_K_M -n 16 -r 5; 3B -p 32 -r 5
#             -> the 4 band cells, one container pass; run twice, container 2
#   sum       read every log, print the sweep, the law inputs and the band
#
# BAND METHOD (item 2)
#   N=5 repeats inside each invocation (-r 5); the same arm is run in two
#   separate containers. The report states within-container sd (from the row's
#   +- ) and the between-container delta. The minimum measurable delta per cell
#   class is max(2 x sd_within, |delta_between|) at ~95 %.
#
# A MOCK line or a missing [gaudi-device] attestation voids a run.
# Usage: ./h447_probe.sh sweep1|sweep2|prof512|band|sum
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
M3=models/meta-llama_Meta-Llama-3.2-3B-Instruct-Q4_0.gguf
M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
TAG="${H447_TAG:-a}"

attest() {
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1; fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! MOCK LAUNCHER -- not a Gaudi2 run" >&2; return 1; fi
  return 0
}

bench27() { # $1=log $2.. bench args
  local log="$1"; shift
  ./llama-bench -m "$M27" -ngl 99 -nkvo 1 -lm dio "$@" > "$log" 2>&1
  attest "$log" || return 1
  grep -E 'qwen35' "$log" | tail -6
}

case "${1:-}" in
  sweep1)
    echo "=== h447 sweep forward (rev $REV) ==="
    bench27 "$OUT/h447_sweep1.$REV.log" -p 32,128,256,512,1024 -n 0 -r 2
    ;;
  sweep2)
    echo "=== h447 sweep reversed (rev $REV) ==="
    bench27 "$OUT/h447_sweep2.$REV.log" -p 512,256,128,32 -n 0 -r 2   # pp1024 is excluded: it does not run (h447 outcome)
    ;;
  prof512)
    echo "=== h447 profiling carrier pp512 (rev $REV) ==="
    rm -f "$OUT/h447_prof512.$REV.csv"
    GGML_GAUDI_PROFILE="$OUT/h447_prof512.$REV.csv" \
      bench27 "$OUT/h447_prof512.$REV.log" -p 512 -n 0 -r 1
    echo "profile rows: $(wc -l < "$OUT/h447_prof512.$REV.csv" 2>/dev/null || echo 0)"
    ;;
  band)
    echo "=== h447 band, container pass $TAG (rev $REV) ==="
    bench27 "$OUT/h447_band27.$TAG.$REV.log" -p 32 -n 16 -r 5
    ./llama-bench -m "$M1" -ngl 99 -nkvo 1 -lm dio -p 0 -n 16 -r 5 \
      > "$OUT/h447_band1b.$TAG.$REV.log" 2>&1
    attest "$OUT/h447_band1b.$TAG.$REV.log" || exit 1
    grep -E 'llama|Q4_K_M' "$OUT/h447_band1b.$TAG.$REV.log" | tail -2
    ./llama-bench -m "$M3" -ngl 99 -nkvo 1 -lm dio -p 32 -n 0 -r 5 \
      > "$OUT/h447_band3b.$TAG.$REV.log" 2>&1
    attest "$OUT/h447_band3b.$TAG.$REV.log" || exit 1
    grep -E 'llama' "$OUT/h447_band3b.$TAG.$REV.log" | tail -2
    ;;
  sum)
    echo "=== h447 sweep (rev $REV) ==="
    for f in "$OUT"/h447_sweep{1,2}."$REV".log; do
      echo "-- $(basename "$f")"
      grep -E 'qwen35' "$f" | sed -E 's/.*\| (pp[0-9]+) *\| *([0-9.]+ ± [0-9.]+) *\|/  \1  \2/'
    done
    echo "=== h447 band (rev $REV) ==="
    for f in "$OUT"/h447_band*."$REV".log; do
      printf '  %-28s ' "$(basename "$f")"
      grep -E '\| (pp[0-9]+|tg[0-9]+) \|' "$f" | grep -oE '(pp[0-9]+|tg[0-9]+) *\| *[0-9.]+ ± [0-9.]+' | tr '\n' ' '
      echo
    done
    ;;
  *)
    echo "usage: $0 sweep1|sweep2|prof512|band|sum" >&2; exit 2
    ;;
esac
