#!/bin/bash
# h1177 -- per-quant MUL_MAT coverage: parse a `test-backend-ops perf` log and
# price Q4_0 / Q8_0 / Q4_K at one DECODE shape (m=4096,n=1,k=14336, tg GEMV) and
# one PREFILL shape (m=4096,n=512,k=14336, pp GEMM).  CARD-FREE: it reads the
# fetched perf log (run_logs/gaudi/device/test-backend-ops-perf-gaudi-GAUDI0.<rev>.log).
#
# Usage:
#   bash docker-gaudi/h1177_quant.sh [perf-log]      # default: newest GAUDI0 perf log
#
# Decision (per the plan):
#   decode-shape Q4_0 vs Q8_0 within +/-5 %  -> op-insensitive (model ratio is bytes/fill)
#   decode-shape Q4_0 > Q8_0 by > 10 %        -> the op path is the effect
#   prefill ordering differs from decode      -> keep the two cells separate
set -u
_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${1:-}"
if [ -z "$LOG" ]; then
    LOG="$(ls -t "$_dir"/../run_logs/gaudi/device/test-backend-ops-perf-gaudi-GAUDI0.*.log 2>/dev/null | head -1)"
fi
[ -n "$LOG" ] && [ -f "$LOG" ] || { echo "h1177: no perf log (pass one as \$1, or run the perf pass first)"; exit 1; }

PY="${PY:-python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
echo "== h1177 quant op-cell  log=$LOG  parser=$("$PY" --version 2>&1) =="

"$PY" -I - "$LOG" <<'PYEOF'
import re, sys

path = sys.argv[1]
TYPES = ["q4_0", "q8_0", "q4_K"]
SHAPES = {"decode": (4096, 1, 14336), "prefill": (4096, 512, 14336)}
ansi = re.compile(r"\x1b\[[0-9;]*m")
rx = re.compile(r"type_a=([A-Za-z0-9_]+),type_b=([A-Za-z0-9_]+),m=(\d+),n=(\d+),k=(\d+)")
rx_run = re.compile(r"(\d+)\s+runs\s*-\s*([\d.]+)\s+us/run")
rx_fl = re.compile(r"([\d.]+)\s+([GT])FLOPS")

# data[(shape, type)] = (runs, us_per_run, tflops)
data = {}
raw_lines = 0
for line in open(path, encoding="utf-8", errors="replace"):
    line = ansi.sub("", line)
    if "MUL_MAT(" not in line:
        continue
    raw_lines += 1
    m = rx.search(line)
    if not m:
        continue
    ta = m.group(1); mm = int(m.group(3)); nn = int(m.group(4)); kk = int(m.group(5))
    mr = rx_run.search(line)
    if not mr:
        continue  # "not supported" / no timing
    runs = int(mr.group(1)); us = float(mr.group(2))
    mf = rx_fl.search(line)
    tflops = float(mf.group(1)) / (1000.0 if mf.group(2) == "G" else 1.0) if mf else float("nan")
    for sname, (sm, sn, sk) in SHAPES.items():
        if (mm, nn, kk) == (sm, sn, sk) and ta in TYPES:
            data[(sname, ta)] = (runs, us, tflops, nn)

print("  parsed lines with MUL_MAT: %d ; targeted cells found: %d/6" % (raw_lines, len(data)))

def tps(row):
    # n tokens (B columns) per run / us per run -> tokens/s
    return row[3] * 1e6 / row[1]

for sname, (sm, sn, sk) in SHAPES.items():
    print("")
    label = "DECODE (tg GEMV) m=%d,n=%d,k=%d" % (sm, sn, sk) if sname == "decode" else "PREFILL (pp GEMM) m=%d,n=%d,k=%d" % (sm, sn, sk)
    print("  %s" % label)
    print("    type  |  runs  |  us/run  |  tok/s   |  TFLOPS")
    rows = {}
    for t in TYPES:
        row = data.get((sname, t))
        if not row:
            print("    %-5s |  MISSING (type not timed at this shape)" % t)
            continue
        rows[t] = row
        print("    %-5s | %6d | %8.2f | %8.2f | %7.3f" % (t, row[0], row[1], tps(row), row[2]))
    # ratios
    if "q4_0" in rows and "q8_0" in rows:
        r = tps(rows["q4_0"]) / tps(rows["q8_0"])
        if abs(r - 1.0) <= 0.05:
            verdict = "op-INSENSITIVE (within +/-5%)"
        elif r > 1.10:
            verdict = "op-PATH (Q4_0 > Q8_0 by >10%)"
        elif r < 0.90:
            verdict = "op-PATH (Q4_0 < Q8_0 by >10%)"
        else:
            verdict = "INTERMEDIATE (5-10% one way)"
        print("    Q4_0/Q8_0 tok/s ratio = %.4f  ->  %s" % (r, verdict))

print("")
print("  NOTE: op-level t/s is not the model t/s; it maps shape->shape (decode=GEMV, prefill=GEMM).")
PYEOF
