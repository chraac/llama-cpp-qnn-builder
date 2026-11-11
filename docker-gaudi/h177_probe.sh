#!/bin/bash
# h177 -- the op-coverage survey: does any 27B op still run on the CPU?
#
# The question: a class table only prices what the card executed. This lane
# dumps the shipped default 27B pp32 graph and classifies every CPU-assigned
# node. Pre-registered (h177 plan):
#   prediction  the graph is fully claimed except logits/output-boundary nodes
#               -> zero genuine fallbacks, coverage lane closes.
#   falsifier   a CPU-assigned node that is (a) not a boundary/aux node and
#               (b) above 0.5 % of the graph's node-time proxy is a new rank-1
#               coverage item; name it, its shape, and the route to claim it.
# The dump is evidence only if it is the SHIPPED default graph: -nkvo 0, no
# GGML_GAUDI_GDN_KERNEL, both claim knobs on, and [GAUDI] nodes present.
#
# Arms: --run (one 27B pp32 load, GGML_SCHED_DEBUG=2 inline) / --parse / --all
# Options: --host <h> --build-dir <tree> --log <dump> --out <txt>
#
# Traps:
#  - GGML_SCHED_DEBUG is upstream, not a GGML_GAUDI_* knob, so it is NOT in the
#    compose allowlist. An --env would be dropped (h169); set it INLINE.
#  - a dump without [GAUDI] nodes is a CPU run -- fail it, do not classify it.
#  - the h21 dump (run_logs/gaudi/device/sched_27b_on.txt) is not evidence for
#    the current graph; it only proves the parser.
#  - a node count is not a time share. If a fallback is found, say
#    "node-count proxy" and name the class it maps to.
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$_script_dir/.." && pwd)"
TREE="${TREE:-$ROOT/build_gaudi_final}"
LOGDIR="$ROOT/run_logs/gaudi/device"
HOST="${GAUDI_HOST:-chraac@192.168.1.115}"
MODEL="models/Qwen3.8-27B-q4.gguf"
PYTHON="${PYTHON:-python}"

do_run=0
do_parse=0
LOG=''
OUT=''

while [ $# -gt 0 ]; do
    case "$1" in
        --run)   do_run=1; shift ;;
        --parse) do_parse=1; shift ;;
        --all)   do_run=1; do_parse=1; shift ;;
        --host)  HOST="$2"; shift 2 ;;
        --build-dir) TREE="$2"; shift 2 ;;
        --log)   LOG="$2"; shift 2 ;;
        --out)   OUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
done
if [ $((do_run + do_parse)) -eq 0 ]; then
    do_run=1
    do_parse=1
fi

echo "h177 coverage survey: run=$do_run parse=$do_parse"
echo "  tree : $TREE"
echo "  host : $HOST"
echo "  logs : $LOGDIR"

run_arm() {
    echo "=== RUN 27B pp32 scheduler dump (shipped default) ==="
    if [ ! -f "$TREE/build_rev.txt" ]; then
        echo "FAIL: $TREE/build_rev.txt missing -- not a completed build tree"
        return 1
    fi
    echo "build_rev: $(cat "$TREE/build_rev.txt")"
    bash "$ROOT/docker-gaudi/run_device.sh" \
        --host "$HOST" \
        --build-dir "$TREE" \
        -- env GGML_SCHED_DEBUG=2 GGML_GAUDI_CLAIM_EXTRA=1 GGML_GAUDI_CLAIM_DELTA=1 \
           ./llama-bench -m "$MODEL" -p 32 -n 0 -ngl 99 -nkvo 0 -lm dio -r 1 -v \
        || { echo "FAIL: run_device.sh exited $?"; return 1; }
    echo "logs fetched into $LOGDIR"
}

parse_arm() {
    local log="$LOG"
    if [ -z "$log" ]; then
        log=$(ls -1t "$LOGDIR"/*27B-q4.gguf*-p_32_*.log 2>/dev/null | head -n 1)
    fi
    if [ -z "$log" ] || [ ! -f "$log" ]; then
        echo "FAIL: no pp32 dump found under $LOGDIR (pass --log PATH)"
        return 1
    fi
    local out="$OUT"
    if [ -z "$out" ]; then
        local b rev
        b="$(basename "$log")"; b="${b%.log}"; rev="${b##*.}"
        [ -z "$rev" ] && rev=unknown
        out="$LOGDIR/h177_cpu_nodes.${rev}.txt"
    fi

    echo "=== sched_splits summary ==="
    "$PYTHON" -I "$ROOT/docker-gaudi/tools/sched_splits.py" "$log" --ops --makers \
        || { echo "FAIL: sched_splits.py could not parse the dump"; return 1; }

    cd "$ROOT" || return 1
    local log_arg="$log" out_arg="$out"
    case "$log_arg" in
        "$ROOT"/*) log_arg="${log_arg#"$ROOT"/}" ;;
        *) command -v cygpath >/dev/null 2>&1 && log_arg="$(cygpath -w "$log_arg")" ;;
    esac
    case "$out_arg" in
        "$ROOT"/*) out_arg="${out_arg#"$ROOT"/}" ;;
        *) command -v cygpath >/dev/null 2>&1 && out_arg="$(cygpath -w "$out_arg")" ;;
    esac

    "$PYTHON" -I - "$log_arg" "$out_arg" <<'PY'
import re, sys, collections
LOG, OUT = sys.argv[1], sys.argv[2]
# node # 12 (   MUL_MAT):      result_output ( 970K) [  CPU   ] use=...
node_re = re.compile(r'node #\s*(\d+) \(\s*(\w+)\):\s*(\S+) \(\s*([0-9.]+[KM]?)\) \[\s*(\w+)\s*\]')
split_re = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs')
rows = []
with open(LOG, encoding='utf-8', errors='replace') as f:
    for line in f:
        m = node_re.search(line)
        if m:
            rows.append(m.groups())
backend = collections.Counter(r[4] for r in rows)
ops = collections.Counter(r[1] for r in rows if r[4] == 'CPU')
if not rows:
    sys.exit("FAIL: no 'node #' records -- was the run started with -v?")
if backend.get('GAUDI', 0) == 0:
    sys.exit("FAIL: 0 GAUDI-assigned nodes -- this is a CPU run (claim knobs missing).")
if backend.get('CPU', 0) == 0:
    print("NOTE: 0 CPU-assigned nodes -- the graph is fully claimed.")
with open(OUT, 'w', encoding='utf-8', newline='') as f:
    f.write('node_id\top\ttensor\tsize\tbackend\n')
    for r in rows:
        f.write('\t'.join(r) + '\n')
print()
print('nodes by backend        : ' + ', '.join('%s %d' % kv for kv in backend.most_common()))
print('CPU-assigned op counts  : ' + ', '.join('%s %d' % kv for kv in ops.most_common()))
print('CPU node records        : %s' % OUT)
PY
    local rc=$?
    [ "$rc" -eq 0 ] || { echo "FAIL: parser exited $rc"; return 1; }
    return 0
}

if [ "$do_run" -eq 1 ]; then run_arm || exit 1; fi
if [ "$do_parse" -eq 1 ]; then parse_arm || exit 1; fi
exit 0
