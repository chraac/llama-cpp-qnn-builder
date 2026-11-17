#!/bin/bash
# h448 -- the regime recipe: gate the live pair, name the collapse (card slot 4).
#
# WHY THIS DRIVER EXISTS
#   h443's 8-cell matrix separated the -nkvo axis from the claims axis. The one
#   live pair is `-nkvo 0` + claims ON (decode 9.43, pp32 68.00) against the
#   shipped `-nkvo 1` claims OFF (8.77 / 69.71): +7.5 % decode, -2.45 % prefill.
#   This driver re-measures the pair in ONE container at the round tip and runs
#   the gates the recipe needs: greedy text, and the split census that names the
#   7.19 collapse.
#
# IDENTITY
#   dev b4baab5fc; tree build_gaudi_h445 (PROFILING=on, PROFILE off everywhere)
#   card chraac@192.168.1.115. Claims ON = EXTRA=1 DELTA=1; OFF = both EMPTY.
#
# ARMS
#   cand     27B -p 32 -n 16 -r 2 -nkvo 0, claims ON   (the candidate recipe)
#   ship     27B -p 32 -n 16 -r 2 -nkvo 1, claims OFF  (the shipped control)
#   text     ctx-free greedy: llama-cli -n 32 --temp 0 -nkvo 0, claims ON, x2
#   collapse SCHED_DEBUG=2 split census at -nkvo 1, claims ON vs OFF (-n 1)
#
# Usage: ./h448_probe.sh cand|ship|text|collapse
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
ON="GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1"
OFF="GGML_GAUDI_CLAIM_EXTRA= GGML_GAUDI_CLAIM_DELTA="

attest() {
  grep -q '\[gaudi-device\] hlthunk launcher: card' "$1" || {
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1; }
  grep -q '\[gaudi-device\] MOCK launcher' "$1" && {
    echo "  !! MOCK LAUNCHER" >&2; return 1; }
  return 0
}

case "${1:-}" in
  cand)
    echo "=== h448 candidate: -nkvo 0 + claims ON (rev $REV) ==="
    env $ON ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo 0 -r 2 -lm dio \
      > "$OUT/h448_cand.$REV.log" 2>&1
    attest "$OUT/h448_cand.$REV.log" || exit 1
    grep -E 'qwen35' "$OUT/h448_cand.$REV.log" | tail -2
    ;;
  ship)
    echo "=== h448 control: -nkvo 1 + claims OFF (rev $REV) ==="
    env $OFF ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio \
      > "$OUT/h448_ship.$REV.log" 2>&1
    attest "$OUT/h448_ship.$REV.log" || exit 1
    grep -E 'qwen35' "$OUT/h448_ship.$REV.log" | tail -2
    ;;
  text)
    echo "=== h448 text gate: candidate recipe, greedy x2 (rev $REV) ==="
    for i in 1 2; do
      env $ON ./llama-cli -m "$M27" -p France -n 32 -ngl 99 -nkvo --temp 0 -c 512 \
        > "$OUT/h448_text$i.$REV.log" 2>&1
      attest "$OUT/h448_text$i.$REV.log" || exit 1
      sed -n '/^> France$/,/^Exiting/p' "$OUT/h448_text$i.$REV.log" \
        | grep -v -E 't/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' \
        | sha256sum | cut -c1-16 | sed "s/^/  run $i: /"
    done
    ;;
  collapse)
    echo "=== h448 collapse census at -nkvo 1 (rev $REV) ==="
    for c in off on; do
      if [ "$c" = on ]; then E="$ON"; else E="$OFF"; fi
      env $E GGML_SCHED_DEBUG=2 ./llama-bench -m "$M27" -p 0 -n 1 -ngl 99 -nkvo 1 \
        -r 1 -lm dio -v > "$OUT/h448_collapse_$c.$REV.log" 2>&1
      attest "$OUT/h448_collapse_$c.$REV.log" || exit 1
      printf '  claims %-3s : ' "$c"
      python3 - "$OUT/h448_collapse_$c.$REV.log" <<'PY'
import sys, re
txt=open(sys.argv[1], encoding='utf-8', errors='replace').read()
g=txt.split('## SPLIT #0')
last=g[-1]
n_cpu=last.count(': CPU #'); n_g=last.count(': GAUDI #')
cpu=re.findall(r'node #\s*\d+ \(\s*(\w+)\):[^\n]*\[CPU\]', last)
print(f"CPU {n_cpu} GAUDI {n_g} | CPU ops " + " ".join(f"{k}:{cpu.count(k)}" for k in ('SCALE','CPY','GET_ROWS','SILU','SIGMOID','CONCAT','SSM_CONV','GATED_DELT','CONT')))
PY
    done
    ;;
  *)
    echo "usage: $0 cand|ship|text|collapse" >&2; exit 2
    ;;
esac
