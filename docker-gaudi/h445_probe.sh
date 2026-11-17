#!/bin/bash
# h445 -- the non-device bill: native decomposition + segment census (card slot 1).
#
# WHY THIS DRIVER EXISTS
#   h435 priced the profiling carrier at 123.208 ms/token (device 63.188 +
#   in-graph host 35.888 + gaps 24.132) but the profiling tree runs 11 % slow,
#   so the host/gap rows are UPPER BOUNDS. This driver takes the same split on
#   the round-tip tree and separates the profiler's own cost from the bill.
#
# IDENTITY (verify before running)
#   dev    h:/code/cpp/ml/llama.cpp @ b4baab5fc, clean -- no source edit
#   build  build_gaudi_h445, -DGGML_GAUDI_PROFILING=on, build_rev.txt = dev tip
#   card   chraac@192.168.1.115, HL-225
#
# ARMS
#   ops      test-backend-ops -o MUL_MAT (gate: 532/532 before any load)
#   clean    27B `-p 32 -n 16`, LAUNCH_TIMING only, no profiler, no sched dump
#            -> the true wall token (one load yields BOTH pp32 and tg16 rows)
#   prof     same, plus GGML_GAUDI_PROFILE=<csv> and GGML_SCHED_DEBUG=2 -v
#            -> per-pass device spans + the split dump for the census
#   sum      read both logs + the CSV, print the decomposition and the
#            print-cost correction (clean vs prof wall delta)
#
# DECOMPOSITION (the plan's item 0)
#   token_ms      = llama-bench tg16 eval ms/token (clean arm)
#   device_ms     = sum of `pass` dur_us in the profile CSV / 1000
#   non_device_ms = token_ms - device_ms
#   prof_cost_ms  = token_ms(prof) - token_ms(clean)   <- the profiler's own
#   the bill is stated as non_device_ms with prof_cost_ms as its uncertainty.
#
# A MOCK line or a missing [gaudi-device] attestation voids a run.
# Usage: ./h445_probe.sh ops|clean|prof|sum
set -u
cd /mnt/build_gaudi || exit 1
REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
OUT="${RUN_LOG_PATH:-/mnt/run_logs}/gaudi"
mkdir -p "$OUT"
M27=models/Qwen3.8-27B-q4.gguf
PROF="$OUT/h445_prof.$REV.csv"

attest() {
  if ! grep -q '\[gaudi-device\] hlthunk launcher: card' "$1"; then
    echo "  !! NO DEVICE ATTESTATION" >&2; return 1; fi
  if grep -q '\[gaudi-device\] MOCK launcher' "$1"; then
    echo "  !! MOCK LAUNCHER -- not a Gaudi2 run" >&2; return 1; fi
  return 0
}

case "${1:-}" in
  ops)
    echo "=== h445 ops gate (rev $REV) ==="
    cp ./test-backend-ops /tmp/test-backend-ops && chmod +x /tmp/test-backend-ops
    /tmp/test-backend-ops test -b GAUDI0 -o MUL_MAT 2>&1 | tee "$OUT/h445_ops.$REV.log" | tail -6
    ;;

  clean)
    echo "=== h445 clean arm (rev $REV) ==="
    GGML_GAUDI_LAUNCH_TIMING=1 \
    GGML_GAUDI_PROFILE= \
    ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio \
      > "$OUT/h445_clean.$REV.log" 2>&1
    attest "$OUT/h445_clean.$REV.log" || exit 1
    grep -E '\| (pp32|tg16)|qwen35' "$OUT/h445_clean.$REV.log" | tail -4
    grep -E '^\[gaudi-timing\]' "$OUT/h445_clean.$REV.log" | tail -14
    ;;

  prof)
    echo "=== h445 profiled arm + sched dump (rev $REV) ==="
    rm -f "$PROF"
    GGML_GAUDI_LAUNCH_TIMING=1 \
    GGML_GAUDI_PROFILE="$PROF" \
    GGML_SCHED_DEBUG=2 \
    ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio -v \
      > "$OUT/h445_prof.$REV.log" 2>&1
    attest "$OUT/h445_prof.$REV.log" || exit 1
    grep -E 'qwen35' "$OUT/h445_prof.$REV.log" | tail -2
    echo "profile rows: $(wc -l < "$PROF" 2>/dev/null || echo 0) -> $PROF"
    ;;

  prof2)
    # the decomposition arm: profiler ON, no sched dump, no -v. The `prof` arm
    # above exists only for the census; its dump inflates the host and can
    # stretch pass spans (a pass runs submit -> retire).
    echo "=== h445 profiled arm, no dump (rev $REV) ==="
    rm -f "$OUT/h445_prof2.$REV.csv"
    GGML_GAUDI_LAUNCH_TIMING=1 \
    GGML_GAUDI_PROFILE="$OUT/h445_prof2.$REV.csv" \
    ./llama-bench -m "$M27" -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 -lm dio \
      > "$OUT/h445_prof2.$REV.log" 2>&1
    attest "$OUT/h445_prof2.$REV.log" || exit 1
    grep -E 'qwen35' "$OUT/h445_prof2.$REV.log" | tail -2
    echo "profile rows: $(wc -l < "$OUT/h445_prof2.$REV.csv" 2>/dev/null || echo 0)"
    ;;

  sum)
    echo "=== h445 decomposition (rev $REV) ==="
    python3 - "$OUT/h445_clean.$REV.log" "$OUT/h445_prof.$REV.log" "$PROF" <<'PY'
import sys, re
clean, prof, csv = sys.argv[1:4]

def rows(path):
    out = {}
    for ln in open(path, errors='replace'):
        m = re.search(r'\|\s+t(pp32|tg16)\s*\|.*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|', ln)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out

c, p = rows(clean), rows(prof)
dev = None
try:
    tot = 0.0
    for ln in open(csv, errors='replace'):
        f = ln.rstrip('\n').split(',')
        if f and f[0] == 'pass':
            tot += float(f[3])
    dev = tot / 1000.0
except Exception as e:
    print("  no profile csv:", e)

print(f"{'arm':6} {'pp32 t/s':>12} {'tg16 t/s':>12}")
for k in ('pp32', 'tg16'):
    a = f"{c[k][0]:.3f}±{c[k][1]:.3f}" if k in c else "not measured"
    b = f"{p[k][0]:.3f}±{p[k][1]:.3f}" if k in p else "not measured"
    print(f"{k:6} {a:>12} {b:>12}")
if 'tg16' in c:
    tok = 1000.0 / c['tg16'][0]
    print(f"token_ms (clean tg16) = {tok:.3f}")
    if dev is not None:
        print(f"device_ms (sum pass)   = {dev:.3f}  over the whole run (pp32+tg16)")
        print("NOTE: the CSV covers both rows; per-token device needs the")
        print("      profiled run's own token_ms, not the clean one.")
    if 'tg16' in p:
        ptok = 1000.0 / p['tg16'][0]
        print(f"token_ms (prof tg16)   = {ptok:.3f}")
        print(f"prof_cost_ms           = {ptok - tok:+.3f}")
PY
    ;;

  *)
    echo "usage: $0 ops|clean|prof|sum" >&2; exit 2
    ;;
esac
