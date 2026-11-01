#!/usr/bin/env python3
"""split_census.py — attribute a ggml-backend graph's splits to the ops that cause them.

Why: on the Gaudi backend every backend split is exactly one `graph_compute`
(= one pass = one device-side barrier), and the 27B Q4_0 pays **426 of them per
decode token** (h29). To optimize them you need to know which op ends each run.
The scheduler already answers that: with `GGML_SCHED_DEBUG=2` it prints, per
node, its op, name, size and assigned backend. The `-lv 5` is not optional —
`common_log` only forwards `GGML_LOG_LEVEL_DEBUG` when the verbosity threshold
is >= `LOG_DEFAULT_DEBUG` (5).

    GGML_SCHED_DEBUG=2 ./llama-cli -m <model> -ngl 99 [flags] \
        -p 1 -n 2 --temp 0 -lv 5 -c 128  > run.log 2>&1
    tools/split_census.py run.log [--graph steady]

Reports, for the steady-state graph (the most common node count, which is the
per-token decode graph): nodes per backend, ops per backend, and — the point —
the **split makers**: the first CPU-assigned op after every device run, i.e.
the op that the scheduler put on the CPU and therefore the one that ends the
device run. An op that is claimed by the backend but still shows up there is a
coverage gap (shape/type), not a policy choice.

Node rows look like (one per node, sources appended without a newline):

    node #  0 (  GET_ROWS):                 embd (   8K) [  CPU         ] use=2,c=1: ...

so the parser anchors on "node #", takes the op in the first parens, the backend
in the first bracket after the node's own size.
"""
import argparse
import collections
import re
import sys

NODE = re.compile(
    r"node\s*#\s*(\d+)\s*\(\s*([A-Za-z_0-9]+)\)\s*:\s*(.*?)\s*\(\s*[^)]*\)\s*\[\s*([A-Za-z0-9_]+)\s*\]",
    re.S,
)


def parse(path):
    text = open(path, errors="ignore").read()
    nodes = [(int(m.group(1)), m.group(2), m.group(4).strip()) for m in NODE.finditer(text)]
    graphs, cur = [], []
    for n in nodes:
        if cur and n[0] <= cur[-1][0]:  # the index restarts per graph dump
            graphs.append(cur)
            cur = []
        cur.append(n)
    if cur:
        graphs.append(cur)
    return graphs


def runs_of(graph):
    runs = []
    for _, op, backend in graph:
        if runs and runs[-1][0] == backend:
            runs[-1][1].append(op)
        else:
            runs.append([backend, [op]])
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--graph", default="steady", help="'steady' (most common size) or an index")
    args = ap.parse_args()

    graphs = parse(args.log)
    if not graphs:
        sys.exit("no node rows found — is GGML_SCHED_DEBUG=2 and -lv 5 both set?")
    sizes = collections.Counter(len(g) for g in graphs)
    if args.graph == "steady":
        n = sizes.most_common(1)[0][0]
        graph = next(g for g in graphs if len(g) == n)
        which = f"steady ({n} nodes)"
    else:
        graph = graphs[int(args.graph)]
        which = f"graph #{args.graph} ({len(graph)} nodes)"

    devices = collections.Counter(b for _, _, b in graph)
    print(f"{args.log}: {len(graphs)} graph dump(s), sizes {dict(sizes.most_common(6))}")
    print(f"--- {which}")
    print(f"nodes by backend: {dict(devices.most_common())}")

    runs = runs_of(graph)
    dev_runs = sum(1 for r in runs if r[0] not in ("CPU",))
    print(f"runs: {len(runs)} total, {dev_runs} device runs (= backend splits)")
    print(f"nodes per run: {dict(collections.Counter(len(r[1]) for r in runs).most_common(8))}")

    for backend in sorted(devices, key=lambda b: -devices[b]):
        ops = collections.Counter(op for _, op, b in graph if b == backend)
        print(f"  [{backend}] {devices[backend]}: {dict(ops.most_common())}")

    # A run's first op is what that backend starts on. A non-CPU run that starts
    # right after a CPU run is therefore "the op that re-enters the device", and
    # a CPU run that starts right after a device run is "the op that ends it" —
    # the split maker.
    enters_cpu = collections.Counter()
    enters_dev = collections.Counter()
    for i, (backend, ops) in enumerate(runs):
        if i == 0:
            continue
        if backend == "CPU":
            enters_cpu[ops[0]] += 1
        else:
            enters_dev[ops[0]] += 1
    print(f"split makers (first CPU op after a device run): {dict(enters_cpu.most_common(16))}")
    print(f"first DEVICE op after a CPU run:                {dict(enters_dev.most_common(16))}")


if __name__ == "__main__":
    main()
