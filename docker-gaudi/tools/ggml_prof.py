#!/usr/bin/env python3
"""Summarise a Gaudi backend execution profile (GGML_GAUDI_PROFILE=<csv>).

Rows are `kind,name,t0_us,dur_us,a,b,c` (see ggml/src/ggml-gaudi/gaudi-prof.h):

  graph  one GAUDI graph_compute (a scheduler split that ran on the device)
         a = ops launched
  op     one ggml op dispatched to the backend; dur = host enqueue/build time
  pass   one batched pass (or one per-op CS): dur = device time
         a = ops, b = chunks, c = staged bytes
  stage  the staging DMA that feeds a pass/launch; a = bytes
  copy   host<->device copy; a = bytes, b = 0 h2d / 1 d2h, c = 1 if bounced
  api    one libhl-thunk call; a/b/c are the call's own arguments

The point of the report is the split the backend cannot see:
`graph` spans are device-side work, `pass` spans are device BUSY time (submit
-> the CS wait that retires them), and everything between two graph spans is
host-side llama.cpp (scheduler, CPU-side ops, copies between splits, sampler).

Since S20 a graph_compute may return with its last pass still in flight, so a
`pass` span can START inside one graph span and END in the gap after it (or
before the next one). Passes are therefore attributed to graphs by span
overlap, and the whole-execution split reports how much of the "gaps" is
device execution each graph did not contain. To read a profile with no
deferral at all, take it with GGML_GAUDI_CROSS_GRAPH=0.

Usage:  ggml_prof.py <profile.csv> [--top N] [--last-graphs N]

`--last-graphs N` restricts the report to the last N graph_compute calls (the
steady-state decode/prefill phase) instead of the whole process, which
otherwise includes the model load (weight uploads, repacks) in every table.
"""

import sys
import collections

KINDS = ("graph", "op", "pass", "stage", "copy", "api")


def load(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        header = f.readline().strip()
        if not header.startswith("kind,name,"):
            raise SystemExit(f"{path}: not a gaudi profile (first line: {header[:60]!r})")
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) != 7:
                continue
            kind, name, t0, dur, a, b, c = parts
            try:
                rows.append((kind, name, float(t0), float(dur),
                             int(float(a)), int(float(b)), int(float(c))))
            except ValueError:
                continue
    return rows


def union_len(intervals):
    """Total time covered by a set of (t0, t1) spans, merged."""
    if not intervals:
        return 0.0
    iv = sorted(intervals)
    total = 0.0
    cur0, cur1 = iv[0]
    for a, b in iv[1:]:
        if a > cur1:
            total += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    return total + (cur1 - cur0)


def pct(part, whole):
    return 100.0 * part / whole if whole > 0 else 0.0


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = sys.argv[1]
    top = 12
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])

    rows = load(path)
    if not rows:
        raise SystemExit("empty profile")

    if "--last-graphs" in sys.argv:
        n = int(sys.argv[sys.argv.index("--last-graphs") + 1])
        graphs = [r for r in rows if r[0] == "graph"]
        if len(graphs) > n:
            rows = [r for r in rows if r[2] >= graphs[-n][2]]

    t_start = min(r[2] for r in rows)
    t_end = max(r[2] + r[3] for r in rows)
    # the execution window is anchored to the graph spans: a teardown row
    # (hlthunk_close is ~180 ms) would otherwise dominate the tail
    if graph_spans_pre := [(r[2], r[2] + r[3]) for r in rows if r[0] == "graph"]:
        t_start = min(a for a, _ in graph_spans_pre)
        t_end = max(b for _, b in graph_spans_pre)
    window = t_end - t_start

    # rows outside the window (load, teardown, post-graph copies) are dropped
    rows = [r for r in rows if t_start <= r[2] <= t_end]

    by_kind = collections.defaultdict(lambda: [0.0, 0])
    for kind, _name, _t0, dur, _a, _b, _c in rows:
        by_kind[kind][0] += dur
        by_kind[kind][1] += 1

    graph_spans = [(r[2], r[2] + r[3]) for r in rows if r[0] == "graph"]
    graph_union = union_len(graph_spans)
    graph_sum = sum(b - a for a, b in graph_spans)

    print(f"profile      {path}")
    print(f"window       {window / 1e6:9.3f} s   ({len(rows)} events, "
          f"{len(graph_spans)} graph_compute call(s), first graph start -> last graph end)")
    print()
    print("time by kind (summed spans; graph/pass/stage nest, so they overlap)")
    print(f"  {'kind':6} {'total s':>10} {'events':>8} {'% window':>9}")
    for kind in KINDS:
        tot, n = by_kind.get(kind, (0.0, 0))
        if n == 0:
            continue
        print(f"  {kind:6} {tot / 1e6:10.3f} {n:8d} {pct(tot, window):9.1f}")
    print()

    # the split that matters: device-side graphs vs everything else. A `pass`
    # span can outlive its graph (S20's deferred wait), so the gap is only
    # host time for the part no pass covers.
    outside = window - graph_union
    pass_spans = [(r[2], r[2] + r[3]) for r in rows if r[0] == "pass"]
    pass_union = union_len(pass_spans)
    pass_outside = union_len(graph_spans + pass_spans) - graph_union
    print("whole-execution split")
    print(f"  inside GAUDI graph_compute   {graph_union / 1e6:8.3f} s  {pct(graph_union, window):5.1f} %")
    print(f"  host-side llama.cpp + gaps   {outside / 1e6:8.3f} s  {pct(outside, window):5.1f} %")
    if pass_outside > 0:
        print(f"    of which device execution outside a graph span {pass_outside / 1e6:.3f} s "
              f"({pct(pass_outside, outside):.1f} % of the bucket, S20 deferred wait)")
        print(f"    -> host-only gaps          {(outside - pass_outside) / 1e6:8.3f} s  "
              f"{pct(outside - pass_outside, window):5.1f} %")
    if pass_spans:
        print(f"  device busy (pass spans)     {pass_union / 1e6:8.3f} s  {pct(pass_union, window):5.1f} %")
    if graph_sum > 0 and graph_union > 0:
        print(f"  (graph spans overlap {100.0 * (graph_sum - graph_union) / graph_sum:4.1f} % -- "
              f"nested graph_compute calls)")
    print()

    graphs = [r for r in rows if r[0] == "graph"]
    if graphs:
        print("graph_compute calls (one llama.cpp graph each; a decode token is one)")
        print(f"  {'#':>3} {'start s':>9} {'dur us':>10} {'ops':>5} {'passes':>7} "
              f"{'dev us':>10} {'dev %':>6} {'gap us':>8}")
        prev_end = None
        for i, g in enumerate(graphs):
            g0, g1 = g[2], g[2] + g[3]
            kids = [r for r in rows if g0 <= r[2] <= g1]
            n_ops = sum(1 for r in kids if r[0] == "op")
            # overlap, not containment: a deferred pass starts inside its graph
            # and retires in the gap after it, and attributing it by start time
            # alone would charge the previous graph's device time to the host
            ps = [r for r in rows if r[0] == "pass" and r[2] < g1 and r[2] + r[3] > g0]
            dev = union_len([(r[2], r[2] + r[3]) for r in ps])
            gap = (g0 - prev_end) if prev_end is not None else 0.0
            print(f"  {i:3d} {(g0 - t_start) / 1e6:9.3f} {g[3]:10.1f} {n_ops:5d} {len(ps):7d} "
                  f"{dev:10.1f} {pct(dev, g[3]):6.1f} {gap:8.1f}")
            prev_end = g1
        print()

    passes = [r for r in rows if r[0] == "pass"]
    if passes:
        dev = sum(r[3] for r in passes)
        durs = sorted(r[3] for r in passes)
        p50 = durs[len(durs) // 2]
        p95 = durs[int(len(durs) * 0.95)]
        chunks = sum(r[5] for r in passes)
        staged = sum(r[6] for r in passes)
        print("passes (device work)")
        print(f"  count {len(passes)}   busy {dev / 1e6:.3f} s   "
              f"mean {dev / len(passes):8.1f} us   p50 {p50:8.1f}   p95 {p95:8.1f}   max {durs[-1]:9.1f}")
        print(f"  chunks {chunks}   staged {staged / 1e6:.2f} MB   "
              f"busy share of window {pct(dev, window):5.1f} %")
        if graph_union > 0:
            print(f"  device busy inside its own graphs: {pct(dev, graph_union):5.1f} %  "
                  f"(the rest is stage/build/submit/wait inside graph_compute)")
        print()

    stages = [r for r in rows if r[0] == "stage"]
    if stages:
        st = sum(r[3] for r in stages)
        sb = sum(r[4] for r in stages)
        print("staging DMA")
        print(f"  {len(stages)} uploads   {st / 1e6:.3f} s   {sb / 1e6:.2f} MB   "
              f"{(sb / 1e6) / (st / 1e6) if st else 0:.2f} MB/s")
        print()

    copies = [r for r in rows if r[0] == "copy"]
    if copies:
        h2d = [r for r in copies if r[5] == 0]
        d2h = [r for r in copies if r[5] == 1]
        print("host<->device copies")
        for tag, sub in (("h2d", h2d), ("d2h", d2h)):
            if not sub:
                continue
            tot = sum(r[3] for r in sub)
            byt = sum(r[4] for r in sub)
            print(f"  {tag}: {len(sub):6d} calls  {tot / 1e6:8.3f} s  {byt / 1e6:8.2f} MB  "
                  f"({byt / 1e6 / (tot / 1e6) if tot else 0:.1f} MB/s)")
        print()

    ops = collections.defaultdict(lambda: [0.0, 0])
    for kind, name, _t0, dur, _a, _b, _c in rows:
        if kind != "op":
            continue
        ops[name][0] += dur
        ops[name][1] += 1
    if ops:
        total = sum(v[0] for v in ops.values())
        print(f"backend ops by host enqueue time (total {total / 1e6:.3f} s)")
        print(f"  {'op':34} {'n':>7} {'total ms':>10} {'mean us':>9} {'% op':>6}")
        for name, (tot, n) in sorted(ops.items(), key=lambda kv: -kv[1][0])[:top]:
            print(f"  {name:34} {n:7d} {tot / 1e3:10.1f} {tot / n:9.1f} {pct(tot, total):6.1f}")
        print()

    apis = collections.defaultdict(lambda: [0.0, 0])
    for kind, name, _t0, dur, _a, _b, _c in rows:
        if kind != "api":
            continue
        apis[name][0] += dur
        apis[name][1] += 1
    if apis:
        total = sum(v[0] for v in apis.values())
        print(f"libhl-thunk calls (total {total / 1e6:.3f} s)")
        print(f"  {'call':38} {'n':>8} {'total ms':>10} {'mean us':>9}")
        for name, (tot, n) in sorted(apis.items(), key=lambda kv: -kv[1][0])[:top]:
            print(f"  {name:38} {n:8d} {tot / 1e3:10.1f} {tot / n:9.1f}")
        print()


if __name__ == "__main__":
    main()
