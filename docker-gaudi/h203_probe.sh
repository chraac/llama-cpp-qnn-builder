#!/bin/bash
# h203 -- the pp512 class table at the tip, from a profiling rebuild.
# h200 Falsifier B: GGML_GAUDI_PROFILE is inert on a plain build because
# GGML_GAUDI_PROFILING is a compile-time option (OFF). This driver builds the
# profiling tree at the current tip and runs ONE pp512 graph.
#
# The question: every census so far is pp32 (h174: total 7988.0 us/layer,
# MUL_MAT 70.50 %, GATED_DELT 15.61 %). Prefill is ~94.93 t/s pp512 at
# adafbd985, and the block-count lever moved it +8.94 % (h173), but no one has
# asked where a pp512 token's device time goes. This lane measures the class
# table on the profiling binary and says whether the prefill frontier is
# weight-bound (closed) or carries a removable class.
#
# Pre-registered (h176 plan):
#   prediction  MUL_MAT >= 85 % of attributed device time, GATED_DELT < 5 %.
#   falsifier   GATED_DELT >= 15 % OR any non-MUL_MAT class >= 10 % -> the
#               prefill token has a removable class; name it rank-1.
#
# Method note (this is NOT the h174 method): the h174 parser matches the
# delta layer by its five pp32 split-graph compositions (DELTA_COMPS is
# hardcoded to n=32 shapes). At n=512 the split set changes, so this script
# falls back to a SHARE-ONLY table: sum dev_us per class over every profiled
# table in the run and name the denominator. Do not force the pp32 composition
# set onto pp512.
#
# Arms:
#   --build   build the profiled tree at <builder>/build_gaudi_prof_h203
#   --run     sync it to the card and run ONE profiled 27B pp512 graph
#   --parse   parse the fetched [dev X / host Y] tables into a share table
#   --all     --build --run --parse (default)
#
# Options:
#   --host <user@host>   ssh target (default $GAUDI_HOST or chraac@192.168.1.115)
#   --log <path>         parse this log instead of the newest fetched pp512 log
#   --out <path>         write the CSV here (default run_logs/gaudi/device/)
#
# Traps (each one cost a session):
#  - --output must be ABSOLUTE; docker_compose_compile.sh mkdir's it before
#    cd'ing to docker-gaudi/ (h130 correction b).
#  - --cmake-options REPLACES the defaults (h130 correction a): pass
#    LLAMA_CURL/BUILD_WEBUI back in with the profiler.
#  - the LUT arena (tpc_func_lut*.bin) is runtime data, not a build product
#    (h59). Copy it from the shipped build_gaudi/kernels/.
#  - BOTH claim knobs are mandatory or the delta tower runs on the CPU and the
#    table is vacuously empty.
#  - GGML_GAUDI_BATCH=0 is the per-op carrier (literal "0" is the off switch).
#  - -r 3 = 1 warmup + 3 measured in ONE process; the pp512 4th-context page
#    leak concerns a sweep of >3 -p points, not repeated runs of one graph.
#  - nothing is written to the container's /tmp; run_device tees into
#    /mnt/run_logs/gaudi and fetches it.
#
# Validate without a card:
#   bash docker-gaudi/h176_probe.sh --parse --log <some fetched log> --out /tmp/x.csv
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
PROF="$ROOT/build_gaudi_prof_h203"
LOGDIR="$ROOT/run_logs/gaudi/device"
HOST="${GAUDI_HOST:-chraac@192.168.1.115}"
MODEL="models/Qwen3.8-27B-q4.gguf"
PYTHON="${PYTHON:-python}"

do_build=0
do_run=0
do_parse=0
LOG=''
OUT=''

while [ $# -gt 0 ]; do
    case "$1" in
        --build) do_build=1; shift ;;
        --run)   do_run=1; shift ;;
        --parse) do_parse=1; shift ;;
        --all)   do_build=1; do_run=1; do_parse=1; shift ;;
        --host)  HOST="$2"; shift 2 ;;
        --log)   LOG="$2"; shift 2 ;;
        --out)   OUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
done
if [ $((do_build + do_run + do_parse)) -eq 0 ]; then
    do_build=1
    do_run=1
    do_parse=1
fi

echo "h176 pp512 prefill census lane: build=$do_build run=$do_run parse=$do_parse"
echo "  builder   : $ROOT"
echo "  prof tree : $PROF"
echo "  host      : $HOST"
echo "  log dir   : $LOGDIR"

# ---------------------------------------------------------------------------
# build: profiled tree at an ABSOLUTE path, LUT arena copied, profiler gated
# ---------------------------------------------------------------------------
build_arm() {
    echo "=== BUILD profiled tree ==="
    bash "$ROOT/docker-gaudi/docker_compose_compile.sh" \
        --output "$PROF" \
        --cmake-options "-DLLAMA_CURL=off -DLLAMA_BUILD_WEBUI=off -DGGML_GAUDI_PROFILING=on" \
        || { echo "FAIL: docker_compose_compile.sh exited $?"; return 1; }
    if [ ! -f "$PROF/llama-bench" ]; then
        echo "FAIL: $PROF/llama-bench missing after the build"
        return 1
    fi

    local luts=("$ROOT"/build_gaudi/kernels/tpc_func_lut*.bin)
    if [ ! -e "${luts[0]}" ]; then
        echo "FAIL: no tpc_func_lut*.bin in $ROOT/build_gaudi/kernels"
        return 1
    fi
    mkdir -p "$PROF/kernels" || return 1
    cp "${luts[@]}" "$PROF/kernels/" || return 1
    echo "LUT arena: $(printf '%s ' "${luts[@]##*/}")"

    local n
    n=$(grep -a -c "Gaudi Timings" "$PROF/libggml-gaudi.so" 2>/dev/null || true)
    if [ "${n:-0}" -le 0 ]; then
        echo "FAIL: no 'Gaudi Timings' string in $PROF/libggml-gaudi.so"
        echo "      the profiler was not compiled in -- check -DGGML_GAUDI_PROFILING=on"
        return 1
    fi
    echo "profiling gate: 'Gaudi Timings' x${n} in libggml-gaudi.so"
    echo "build_rev: $(cat "$PROF/build_rev.txt" 2>/dev/null || echo unknown)"
}

# ---------------------------------------------------------------------------
# run: one profiled 27B pp512 graph (single `--` command; run_device tees it)
# ---------------------------------------------------------------------------
run_arm() {
    echo "=== RUN 27B pp512 (profiled) ==="
    bash "$ROOT/docker-gaudi/run_device.sh" \
        --host "$HOST" \
        --build-dir "$PROF" \
        --env GGML_GAUDI_BATCH=0 \
        --env GGML_GAUDI_PERF_LOGGER=1 \
        --env GGML_GAUDI_CLAIM_EXTRA=1 \
        --env GGML_GAUDI_CLAIM_DELTA=1 \
        -- ./llama-bench -m "$MODEL" -p 512 -n 0 -ngl 99 -nkvo 0 -lm dio -v -r 3 \
        || { echo "FAIL: run_device.sh exited $?"; return 1; }
    echo "logs fetched into $LOGDIR"
}

# ---------------------------------------------------------------------------
# parse: share-only class table (pp512 split set is not the pp32 set)
# ---------------------------------------------------------------------------
parse_arm() {
    local log="$LOG"
    if [ -z "$log" ]; then
        log=$(ls -1t "$LOGDIR"/._llama-bench_*27B-q4.gguf*-p_512_*.log 2>/dev/null | head -n 1)
    fi
    if [ -z "$log" ] || [ ! -f "$log" ]; then
        echo "FAIL: no profiled 27B pp512 log found under $LOGDIR"
        echo "      expected ._llama-bench_<cmd>.<rev>.log from the --run arm; pass --log PATH"
        return 1
    fi

    local out="$OUT"
    if [ -z "$out" ]; then
        local b rev
        b="$(basename "$log")"
        b="${b%.log}"
        rev="${b##*.}"
        [ -z "$rev" ] && rev=unknown
        out="$LOGDIR/h203_pp512_class_table.${rev}.csv"
    fi

    if ! command -v "$PYTHON" >/dev/null 2>&1; then
        echo "FAIL: '$PYTHON' not found (set PYTHON=...)"
        return 1
    fi

    cd "$ROOT" || return 1
    local log_arg="$log" out_arg="$out"
    case "$log_arg" in
        "$ROOT"/*) log_arg="${log_arg#"$ROOT"/}" ;;
        *)
            if command -v cygpath >/dev/null 2>&1; then
                log_arg="$(cygpath -w "$log_arg")"
            fi
            ;;
    esac
    case "$out_arg" in
        "$ROOT"/*) out_arg="${out_arg#"$ROOT"/}" ;;
        *)
            if command -v cygpath >/dev/null 2>&1; then
                out_arg="$(cygpath -w "$out_arg")"
            fi
            ;;
    esac

    "$PYTHON" -I - "$log_arg" "$out_arg" <<'PY'
import re
import sys
from collections import defaultdict

LOG, CSV = sys.argv[1], sys.argv[2]
LAYERS = 48                 # 27B delta layers

row_re = re.compile(
    r'^(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us'
    r'(?: \((?:[^)]*)\))?(?:\s+\[dev ([\d.]+) / host ([\d.]+)\])?\s*$')

tables = []
cur = None
with open(LOG, encoding='utf-8', errors='replace') as f:
    for line in f:
        line = line.rstrip('\n')
        if line.startswith('Gaudi Timings:'):
            cur = []
            tables.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith('Total time:'):
            cur = None
            continue
        m = row_re.match(line)
        if m:
            sig = m.group(1)
            n = int(m.group(2))
            dev = float(m.group(5)) if m.group(5) is not None else 0.0
            cur.append((sig, n, dev))

if not tables:
    sys.exit("FAIL: no 'Gaudi Timings:' tables in %s -- GGML_GAUDI_PERF_LOGGER was not "
             "on, or the build has no profiler" % LOG)

dev_rows = sum(1 for t in tables for _s, _n, d in t if d > 0)
gd_n = sum(n for t in tables for s, n, _d in t if s.startswith('GATED_DELTA'))
mm_rows = sum(1 for t in tables for s, _n, _d in t if s.startswith('MUL_MAT'))

if dev_rows == 0:
    sys.exit("FAIL: no '[dev X / host Y]' rows -- the table has no device attribution. "
             "A per-op device number needs GGML_GAUDI_BATCH=0.")
if mm_rows == 0:
    sys.exit("FAIL: 0 MUL_MAT rows -- this is not a model graph.")
if gd_n == 0:
    sys.exit("FAIL: 0 GATED_DELTA_NET rows -- the delta tower ran on the CPU. "
             "GGML_GAUDI_CLAIM_EXTRA=1 and GGML_GAUDI_CLAIM_DELTA=1 are both mandatory.")
if gd_n % LAYERS != 0:
    print("WARN: GATED_DELTA_NET N=%d is not a multiple of %d layers." % (gd_n, LAYERS))

# SHARE-ONLY: the pp32 five-graph delta composition does not apply at n=512.
# Denominator = device time over every profiled table in this run.
DEV = defaultdict(float)
NROWS = defaultdict(int)
for t in tables:
    for sig, n, dev in t:
        cls = 'GATED_DELT' if sig.startswith('GATED_DELTA') else sig.split('(', 1)[0]
        DEV[cls] += dev
        NROWS[cls] += 1

total = sum(DEV.values())
if total <= 0.0:
    sys.exit("FAIL: total device time is 0 -- cannot form shares")

rows = sorted(DEV.items(), key=lambda kv: -kv[1])
with open(CSV, 'w', encoding='utf-8', newline='') as f:
    f.write('class,dev_us,share_pct,rows\n')
    for cls, d in rows:
        f.write('%s,%.1f,%.2f,%d\n' % (cls, d, 100.0 * d / total, NROWS[cls]))

print('log                      : %s' % LOG)
print('method                   : SHARE-ONLY (denominator = all profiled tables in one '
      'pp512 graph set; the pp32 DELTA_COMPS set does not apply at n=512)')
print('tables                   : %d' % len(tables))
print('rows with [dev X / host Y]: %d' % dev_rows)
print('MUL_MAT rows             : %d' % mm_rows)
print('GATED_DELTA_NET N        : %d (layers %d -> N/layers %.1f)'
      % (gd_n, LAYERS, gd_n / LAYERS))
print('total_dev_us             : %.1f' % total)
print()
print('%-12s %13s %9s %8s' % ('class', 'dev_us', 'share_pct', 'rows'))
for cls, d in rows:
    print('%-12s %13.1f %9.2f %8d' % (cls, d, 100.0 * d / total, NROWS[cls]))
print('%-12s %13.1f %9.2f' % ('TOTAL', total, 100.0))
print()
print('csv                      : %s' % CSV)
PY
    local rc=$?
    [ "$rc" -eq 0 ] || { echo "FAIL: parser exited $rc"; return 1; }
    return 0
}

if [ "$do_build" -eq 1 ]; then build_arm || exit 1; fi
if [ "$do_run" -eq 1 ]; then run_arm || exit 1; fi
if [ "$do_parse" -eq 1 ]; then parse_arm || exit 1; fi
exit 0
