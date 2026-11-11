#!/bin/bash
# h174 post-ship census lane -- one profiled 27B pp32 graph -> the h165/h168
# class table, in us/layer, on the shipped GDN composition.
#
# The question: the shipped GDN composition changed pp32 by ~+14.5 % (h171), so
# every share in the h168 table (total 9776.8 us/layer, GDN 3110.8) is stale.
# This lane rebuilds the profiled tree at the shipped tip, runs the SAME pp32
# graph, and parses the `[dev X / host Y]` tables beside the h168 column.
#
# Arms (dev box; pick any combination; no arm = --all):
#   --build   build the profiled tree at <builder>/build_gaudi_prof_h174
#   --run     sync it to the card and run ONE profiled 27B pp32 graph
#   --parse   parse the fetched `[dev X / host Y]` tables into the h165 class CSV
#   --all     --build --run --parse (default)
#
# Options:
#   --host <user@host>   ssh target (default: $GAUDI_HOST or chraac@192.168.1.115)
#   --log <path>         parse this log instead of the newest fetched pp32 log
#   --out <path>         write the CSV here (default run_logs/gaudi/device/)
#
# Conventions this script obeys (each one cost a session):
#  - `--output` is ABSOLUTE: docker_compose_compile.sh mkdir's it before it
#    cd's to docker-gaudi/, so a relative value lands in the wrong tree (h130
#    correction b). run_device.sh resolves --build-dir the same way.
#  - `--cmake-options` REPLACES the compile script's defaults (h130 correction
#    a), so LLAMA_CURL/BUILD_WEBUI are passed back in with the profiler.
#  - the LUT arena (tpc_func_lut*.bin) is runtime data, not a build product
#    (h59): copy it from the shipped build_gaudi/kernels/. A fresh prof tree
#    without it cannot launch.
#  - BOTH claim knobs are mandatory. Without GGML_GAUDI_CLAIM_EXTRA=1 and
#    GGML_GAUDI_CLAIM_DELTA=1 the delta tower runs on the CPU and the log has
#    zero GATED_DELTA_NET rows -- a vacuous table the parser refuses.
#  - GGML_GAUDI_BATCH=0 is the per-op carrier: the perf logger attributes
#    device us to an op from the pass spans inside it, which is only exact with
#    one CS per op. (Batch=0 is a real off switch here: the launcher tests
#    strcmp(v, "0"), not env_on.)
#  - `-r 3` = 1 warmup + 3 measured = 4 pp32 runs = 4 x 48 GATED_DELTA_NET
#    rows (N=192), the h165 unit. Runs are recovered from N, never assumed.
#  - nothing is written to the container's /tmp: run_device.sh tees the run to
#    $RUN_LOG_PATH/gaudi (= /mnt/run_logs/gaudi) and fetches it into
#    run_logs/gaudi/device/. The parser runs on the dev box, so it sees Windows
#    paths through plain relative names (native python does not know /h/...).
#
# Validate without a card:
#   bash docker-gaudi/h168_probe.sh --parse \
#       --log run_logs/gaudi/device/._llama-bench_....log --out /tmp/x.csv
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
PROF="$ROOT/build_gaudi_prof_h174"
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
        -h|--help) sed -n '2,44p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
done
if [ $((do_build + do_run + do_parse)) -eq 0 ]; then
    do_build=1
    do_run=1
    do_parse=1
fi

echo "h174 post-ship census lane: build=$do_build run=$do_run parse=$do_parse"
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

    # h59: the LUT arena is runtime data. A profiled tree built from scratch
    # has none, and the launcher cannot run without it.
    local luts=("$ROOT"/build_gaudi/kernels/tpc_func_lut*.bin)
    if [ ! -e "${luts[0]}" ]; then
        echo "FAIL: no tpc_func_lut*.bin in $ROOT/build_gaudi/kernels"
        echo "      build the shipped tree once (docker_compose_compile.sh) and rerun"
        return 1
    fi
    mkdir -p "$PROF/kernels" || return 1
    cp "${luts[@]}" "$PROF/kernels/" || return 1
    echo "LUT arena: $(printf '%s ' "${luts[@]##*/}")"

    # The binary itself is the gate that the print was compiled in.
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
# run: one profiled 27B pp32 graph (single `--` command; run_device tees it)
# ---------------------------------------------------------------------------
run_arm() {
    echo "=== RUN 27B pp32 (profiled) ==="
    bash "$ROOT/docker-gaudi/run_device.sh" \
        --host "$HOST" \
        --build-dir "$PROF" \
        --env GGML_GAUDI_BATCH=0 \
        --env GGML_GAUDI_PERF_LOGGER=1 \
        --env GGML_GAUDI_CLAIM_EXTRA=1 \
        --env GGML_GAUDI_CLAIM_DELTA=1 \
        -- ./llama-bench -m "$MODEL" -p 32 -n 0 -ngl 99 -nkvo 0 -lm dio -v -r 3 \
        || { echo "FAIL: run_device.sh exited $?"; return 1; }
    echo "logs fetched into $LOGDIR"
}

# ---------------------------------------------------------------------------
# parse: `[dev X / host Y]` tables -> CSV class,dev_us,layer_us,share_pct
#
# The semantic source is tmp_h130/delta_account.py (the h165 census): tables
# are matched by their exact composition, because a delta layer is FIVE split
# graphs (the big tower, the [MUL_MAT(m=48),SCALE(128x16x32)] pair, a lone
# SCALE, [CPY,GET_ROWS,SCALE], and a lone UNARY(10240)); only their union is
# one layer. us/layer = sum / (runs x 48), runs recovered from the
# GATED_DELTA_NET row count. This block mirrors that parser's regex, DELTA_COMPS
# and divisor, then adds the h165 class grouping and the CSV.
# ---------------------------------------------------------------------------
parse_arm() {
    local log="$LOG"
    if [ -z "$log" ]; then
        log=$(ls -1t "$LOGDIR"/._llama-bench_*27B-q4.gguf*-p_32_*.log 2>/dev/null | head -n 1)
    fi
    if [ -z "$log" ] || [ ! -f "$log" ]; then
        echo "FAIL: no profiled 27B pp32 log found under $LOGDIR"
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
        out="$LOGDIR/h174_class_table.${rev}.csv"
    fi

    if ! command -v "$PYTHON" >/dev/null 2>&1; then
        echo "FAIL: '$PYTHON' not found (set PYTHON=...)"
        return 1
    fi

    # Native python on this box does not resolve MSYS /h/... paths; run from
    # the repo root and hand it relative names.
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
LAYERS = 48                 # 27B: 48 delta (linear-attention) layers
TABLES_PER_INST = 5         # split graphs that together make one delta layer

row_re = re.compile(
    r'^(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us'
    r'(?: \((?:[^)]*)\))?(?:\s+\[dev ([\d.]+) / host ([\d.]+)\])?\s*$')

# h165 census (tmp_h130/delta_account.py): one delta layer is these five splits.
DELTA_COMPS = [
    ('ADD(5120x32x1)', 'CPY(786432x1x1)', 'GATED_DELTA_NET(6144x160x1)',
     'GET_ROWS(30720x1x1)', 'GLU(17408x32x1)', 'MUL(128x48x32)', 'MUL(48x32x1)',
     'MUL(5120x32x1)', 'MUL_MAT(m=10240,n=32,k=5120)', 'MUL_MAT(m=17408,n=32,k=5120)',
     'MUL_MAT(m=48,n=32,k=5120)', 'MUL_MAT(m=5120,n=32,k=17408)',
     'MUL_MAT(m=5120,n=32,k=6144)', 'MUL_MAT(m=6144,n=32,k=5120)',
     'RMS_NORM(128x48x32)', 'RMS_NORM(5120x32x1)', 'SCALE(30720x1x1)',
     'UNARY(128x48x32)', 'UNARY(1x48x32)', 'UNARY(48x32x1)'),
    ('ADD(5120x32x1)', 'CPY(786432x1x1)', 'GATED_DELTA_NET(6144x160x1)',
     'GLU(17408x32x1)', 'MUL(128x48x32)', 'MUL(48x32x1)', 'MUL(5120x32x1)',
     'MUL_MAT(m=12288,n=32,k=5120)', 'MUL_MAT(m=17408,n=32,k=5120)',
     'MUL_MAT(m=48,n=32,k=5120)', 'MUL_MAT(m=5120,n=32,k=17408)',
     'MUL_MAT(m=5120,n=32,k=6144)', 'MUL_MAT(m=6144,n=32,k=5120)',
     'RMS_NORM(128x48x32)', 'RMS_NORM(5120x32x1)', 'UNARY(128x48x32)',
     'UNARY(1x48x32)', 'UNARY(48x32x1)'),
    ('MUL_MAT(m=48,n=32,k=5120)', 'SCALE(128x16x32)'),
    ('SCALE(128x16x32)',),
    ('CPY(30720x1x1)', 'GET_ROWS(786432x1x1)', 'SCALE(786432x1x1)'),
    ('UNARY(10240x32x1)',),
]
DELTA_COMPS = {tuple(sorted(c)) for c in DELTA_COMPS}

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
    sys.exit("FAIL: no 'Gaudi Timings:' tables in %s -- GGML_GAUDI_PERF_LOGGER was not on, "
             "or the build has no profiler" % LOG)

dev_rows = sum(1 for t in tables for _s, _n, d in t if d > 0)
gd_n = sum(n for t in tables for s, n, _d in t if s.startswith('GATED_DELTA'))
gd_tables = sum(1 for t in tables if any(s.startswith('GATED_DELTA') for s, _n, _d in t))

if gd_n == 0:
    sys.exit("FAIL: 0 GATED_DELTA_NET rows -- the delta tower ran on the CPU. "
             "GGML_GAUDI_CLAIM_EXTRA=1 and GGML_GAUDI_CLAIM_DELTA=1 are both mandatory.")
if gd_n % LAYERS != 0:
    sys.exit("FAIL: GATED_DELTA_NET N=%d is not a multiple of %d layers -- the h165 unit "
             "(runs x layers) is broken" % (gd_n, LAYERS))
runs = gd_n // LAYERS
if dev_rows == 0:
    sys.exit("FAIL: no '[dev X / host Y]' rows -- the table has no device attribution. "
             "A per-op device number needs GGML_GAUDI_BATCH=0.")
if gd_tables != gd_n:
    print("WARN: %d tables carry GATED_DELTA_NET but N=%d -- more than one delta op per "
          "layer instance; us/layer assumes one." % (gd_tables, gd_n))

delta = [t for t in tables if tuple(sorted(r[0] for r in t)) in DELTA_COMPS]
if len(delta) != TABLES_PER_INST * gd_n:
    print("WARN: selected %d delta-layer tables, expected %d (%d x %d)."
          % (len(delta), TABLES_PER_INST * gd_n, TABLES_PER_INST, gd_n))
    print("      a split/layout change moves a table out of the h165 composition set;")
    print("      compare the per-signature rows against tmp_h130/delta_account.py.")

DEV = defaultdict(float)
for t in delta:
    for sig, _n, dev in t:
        cls = 'GATED_DELT' if sig.startswith('GATED_DELTA') else sig.split('(', 1)[0]
        DEV[cls] += dev

total = sum(DEV.values())
if total <= 0.0:
    sys.exit("FAIL: delta-layer device time is 0 -- cannot form us/layer")

n_inst = gd_n

# h168 comparator (us/layer, rev 78cf59e44), for an immediate drift read-out.
H168 = {
    'MUL_MAT': 5541.1, 'GATED_DELT': 3110.8, 'CPY': 399.5, 'UNARY': 166.2,
    'SCALE': 132.7, 'MUL': 118.3, 'GLU': 112.3, 'RMS_NORM': 93.2,
    'GET_ROWS': 51.4, 'ADD': 51.3,
}
H168_TOTAL = 9776.8

rows = sorted(DEV.items(), key=lambda kv: -kv[1])
with open(CSV, 'w', encoding='utf-8', newline='') as f:
    f.write('class,dev_us,layer_us,share_pct\n')
    for cls, d in rows:
        f.write('%s,%.1f,%.1f,%.2f\n' % (cls, d, d / n_inst, 100.0 * d / total))

print('log                      : %s' % LOG)
print('tables                   : %d (GATED_DELTA_NET: %d tables, N=%d)'
      % (len(tables), gd_tables, gd_n))
print('rows with [dev X / host Y]: %d' % dev_rows)
print('layers                   : %d; runs = N/layers = %d' % (LAYERS, runs))
print('delta-layer tables       : %d (%d per layer instance)'
      % (len(delta), TABLES_PER_INST))
print('total_us_per_layer       : %.1f' % (total / n_inst))
print('gated_delt_n             : %d' % gd_n)
print()
print('%-10s %13s %13s %9s %10s' % ('class', 'dev_us', 'layer_us', 'share_pct', 'vs_h168%'))
for cls, d in rows:
    lu = d / n_inst
    ref = H168.get(cls)
    drift = '%+9.2f' % (100.0 * (lu / ref - 1.0)) if ref else '        -'
    print('%-10s %13.1f %13.1f %9.2f %10s' % (cls, d, lu, 100.0 * d / total, drift))
print('%-10s %13.1f %13.1f %9.2f %10s'
      % ('TOTAL', total, total / n_inst, 100.0,
         '%+9.2f' % (100.0 * (total / n_inst / H168_TOTAL - 1.0))))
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
