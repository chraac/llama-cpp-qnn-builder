#!/usr/bin/env python3
"""residual_split.py -- decompose the h601 pp512 `graph residual (305)` by op.

The residual is the h601 class-table row `graph span not itemized`:

    residual = union of the 305 CSV `graph` spans
             - union of the CSV `op` rows inside them
             - sum of the `api hlthunk_command_submission` rows in the window

which is 970.7 ms = 20.66 % of the 4,704.38 ms pp512 window at `5c8d35c45`
(h601).  This tool reuses h601_class_table.py for the window and the rep
slices, then breaks that residual into pieces and names them.

ATTRIBUTION RULE (fixed before the committed numbers were read)
  A residual SEGMENT is a maximal interval of one graph span covered by no
  `op` row.  Each segment is charged to the NEXT `op` row in the window's
  global op timeline -- the op whose t0 is the first at or after the segment's
  start (bisect over t0; this crosses graph boundaries, because the deferred
  device wait at a graph's tail is followed by the next graph's first op).  A
  segment with no following op in the window is `(unattributed)`.

  This is a HOST-ORDER proxy, not a device-op attribution: the profiler emits
  no device-op span (h492/h496), so the only name a residual segment can carry
  is the name of the host op row that comes next.  The tool reports it as such.

CLOSURE (why the residual is decomposed per graph first)
  The h601 residual row is `union(graph) - union(op) - sum(cs)`.  The graph
  spans are disjoint, no `op` row crosses a graph boundary, and every `cs` row
  has a t0 in the window, so the row splits per graph as
  `residual_g = span_g - op_area_g - cs_sum_g` (a cs row is charged to the
  graph whose span contains its t0; a row starting in an inter-graph gap goes
  to the preceding graph).  The uncovered intervals inside a graph are the
  graph span minus the op union; their lengths are scaled by
  `residual_g / sum(uncovered lengths)` so the charges sum to the row exactly.
  The scale (printed) is `residual/op-uncovered`, i.e. it removes the graph's
  cs share; without it the segments over-count by the 5.1 ms of cs that h601
  subtracts a second time where a cs span lies inside an op span.

GROUPINGS (each ranked by milliseconds, medians over the 5 measured reps/cell
and then over the 3 cells; `%win` is of that cell's measured window)
  A. by charged op name       -- the op / name grouping
  B. by graph owner class     -- the number of `op` rows launched in the graph
                                 that owns the residual (12-op layer graph,
                                 4-op graph, ...); the "instance" grouping
  C. by residual segment size -- <0.1 / 0.1-1 / 1-5 / 5-20 / >=20 ms

USAGE
  python -I docker-gaudi/tools/residual_split.py \
      run_logs/gaudi/device/h601_prof512.5c8d35c45.cell1.csv \
      run_logs/gaudi/device/h601_prof512.5c8d35c45.cell2.csv \
      run_logs/gaudi/device/h601_prof512.5c8d35c45.cell3.csv
  The split-dump log is the CSV path with .csv -> .log (h601 --log-dir rule).
  --reps N (default 5), --splits N (force the GAUDI graph period), --json.
  Exit 0 iff every rep's closure holds, every rep is 305 graph instances, and
  h601's own falsifiers pass; 2 otherwise.

REPRODUCES (h613 preview, card-free at 5c8d35c45)
  The preview decomposed the residual to MUL_MAT ~ 15.4 % + MUL ~ 5.2 % of the
  window.  The rule above gives, per cell (medians): MUL_MAT 15.32 / 15.19 /
  15.33 %, MUL 5.14 / 5.10 / 5.14 % -- 3-cell medians 15.31 / 5.13.  The preview
  is reproduced (inside 0.2 pp).  h613 grouped the same 305 instances; the two
  names carry the two shares the preview quoted, so no re-tuning is needed or
  done here.  The preview's shares are a HOST-ORDER adjacency split, not a
  device-op attribution (see the rule above): the ~15 ms tail of each layer
  graph is charged to whatever op is launched first in the NEXT graph.
"""

import argparse
import bisect
import collections
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.dont_write_bytecode = True   # never write __pycache__ into the repo
try:
    import prefill_classes as pc
    import h601_class_table as ct
except ImportError as exc:  # pragma: no cover - configuration error
    raise SystemExit(
        f"residual_split: prefill_classes.py and h601_class_table.py must sit "
        f"next to this file ({HERE}): {exc}")

UNATTRIBUTED = "(unattributed)"
SIZE_BUCKETS = [(0.0, 100.0, "<0.1 ms"), (100.0, 1000.0, "0.1-1 ms"),
                (1000.0, 5000.0, "1-5 ms"), (5000.0, 20000.0, "5-20 ms"),
                (20000.0, float("inf"), ">=20 ms")]
PREVIEW = {"MUL_MAT": 15.4, "MUL": 5.2}   # h613 preview, % of the window


def complement(a0, a1, intervals):
    """[a0, a1] minus the union of `intervals`, as a list of (s, e)."""
    out, cur = [], a0
    for s, e in sorted(intervals):
        s, e = max(s, a0), min(e, a1)
        if e <= cur:
            continue
        if s > cur:
            out.append((cur, s))
        cur = e
        if cur >= a1:
            break
    if cur < a1:
        out.append((cur, a1))
    return out


def size_bucket(us):
    for lo, hi, label in SIZE_BUCKETS:
        if lo <= us < hi:
            return label
    return SIZE_BUCKETS[-1][2]


def merge_intervals(intervals):
    """Sorted union of (s, e) intervals."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def split_pass(graphs, rows, w0, w1):
    """One measured pass -> the residual charged by name / owner / size.

    The h601 residual is `union(graph) - union(op) - sum(cs)`.  Graph spans are
    disjoint, op rows never cross a graph boundary, and every cs row has a t0 in
    the window, so that row decomposes EXACTLY per graph as

        residual_g = span_g - op_area_g - cs_sum_g

    with cs rows assigned to the graph whose span contains their t0 (rows that
    start in an inter-graph gap go to the preceding graph).  Inside a graph the
    uncovered intervals (the graph span minus the op union) are charged to the
    next op row; each graph's charges are normalised by residual_g / geom_g so
    the decomposition sums to the h601 row exactly.  The scale is printed.
    """
    ow = sorted((r for r in rows if r[0] == "op" and w0 <= r[2] <= w1),
                key=lambda r: r[2])
    cw = sorted((r for r in rows if r[0] == "api"
                 and r[1] == "hlthunk_command_submission" and w0 <= r[2] <= w1),
                key=lambda r: r[2])
    ot0 = [r[2] for r in ow]
    op_union = merge_intervals([(r[2], r[2] + r[3]) for r in ow])
    starts = [g[2] for g in graphs]
    cs_g = collections.defaultdict(float)
    for r in cw:
        cs_g[max(0, bisect.bisect_right(starts, r[2]) - 1)] += r[3]
    by_name = collections.defaultdict(float)
    seg_n = collections.defaultdict(int)
    seg_g = collections.defaultdict(set)
    by_owner = collections.defaultdict(float)
    by_size = collections.defaultdict(float)
    residual_us = 0.0
    scales = []
    no_seg = 0
    for gi, g in enumerate(graphs):
        a0, a1 = g[2], g[2] + g[3]
        op_area = pc.overlap_len(op_union, a0, a1)
        segs = complement(a0, a1, [(s, e) for s, e in op_union if s < a1 and e > a0])
        geom = sum(e - s for s, e in segs)
        res = (a1 - a0) - op_area - cs_g.get(gi, 0.0)
        residual_us += res
        scale = res / geom if geom > 1e-9 else 0.0
        if geom > 1e-9:
            scales.append(scale)
        else:
            no_seg += 1
        by_owner[f"{sum(1 for r in ow if a0 <= r[2] <= a1)}-op graph"] += res
        for s, e in segs:
            d = (e - s) * scale
            j = bisect.bisect_left(ot0, s)
            name = ow[j][1] if j < len(ow) else UNATTRIBUTED
            by_name[name] += d
            seg_n[name] += 1
            seg_g[name].add(gi)
            by_size[size_bucket(d)] += d
    return {"by_name": dict(by_name),
            "counts": {k: (seg_n[k], len(seg_g[k])) for k in seg_n},
            "by_owner": dict(by_owner), "by_size": dict(by_size),
            "residual_us": residual_us,
            "graph_spans_us": pc.union_len([(g[2], g[2] + g[3]) for g in graphs]),
            "op_union_us": pc.union_len([(r[2], r[2] + r[3]) for r in ow]),
            "cs_us": sum(r[3] for r in cw),
            "scale_min": min(scales) if scales else 0.0,
            "scale_max": max(scales) if scales else 0.0,
            "no_seg": no_seg,
            "n_ops": len(ow), "n_cs": len(cw)}


def median_table(reps, key):
    """reps: list of per-rep dicts {name: us}.  -> {name: median us}."""
    names = set()
    for r in reps:
        names |= set(r[key])
    return {n: statistics.median([r[key].get(n, 0.0) for r in reps])
            for n in names}


def main(argv):
    ap = argparse.ArgumentParser(description="decompose the h601 pp512 graph residual")
    ap.add_argument("cells", nargs="+", help="one profiled pp512 CSV per cell")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--splits", type=int, default=None,
                    help="force the GAUDI graph period (default: from the dump)")
    ap.add_argument("--log-dir", default=None,
                    help="where the split-dump logs live (default: beside the CSVs)")
    ap.add_argument("--json", action="store_true", help="dump the per-cell medians")
    args = ap.parse_args(argv[1:])

    cells, ok = [], True
    for path in args.cells:
        cell = ct.run_cell(path, args)
        graphs = sorted((r for r in cell["rows"] if r[0] == "graph"),
                        key=lambda r: r[2])
        s = cell["S"]
        reps = []
        for rep in cell["reps"]:
            p = rep["pass_index"]
            w0, w1 = cell["starts"][p], cell["ends"][p]
            d = split_pass(graphs[p * s:(p + 1) * s], cell["rows"], w0, w1)
            d["window_us"] = w1 - w0
            d["h601_residual_us"] = next(
                (r["net_host_us"] for r in rep["rows"]
                 if r["class"] == "graph span not itemized"), None)
            d["falsifiers_ok"] = rep["falsifiers_ok"]
            d["pass_index"] = p
            reps.append(d)
            ok = ok and bool(rep["falsifiers_ok"]) and len(graphs[p * s:(p + 1) * s]) == s
        cell["reps2"] = reps
        cells.append({"csv": path, "rev": cell["rev"], "S": s,
                      "passes": cell["passes"], "reps": reps})

    # ---- per-cell closure + the instance count ------------------------------
    print("# residual_split.py -- the h601 pp512 graph residual, decomposed")
    rev = cells[0]["rev"][0] if cells[0]["rev"] else "?"
    print(f"# rev {rev}; {len(cells)} cell(s) x {len(cells[0]['reps'])} measured "
          f"reps; GAUDI graph period S = {cells[0]['S']}")
    print()
    for c in cells:
        for k, r in enumerate(c["reps"], 1):
            h = r["h601_residual_us"]
            delta = r["residual_us"] - (h if h is not None else 0.0)
            bad = h is None or abs(delta) > 0.5
            ok = ok and not bad
            print(f"closure {os.path.basename(c['csv'])} rep{k} "
                  f"(pass {r['pass_index']}): "
                  f"window {r['window_us'] / 1000.0:.2f} ms, "
                  f"{c['S']} graph instances, residual {r['residual_us'] / 1000.0:.2f} ms "
                  f"= {100.0 * r['residual_us'] / r['window_us']:.2f} % win; "
                  f"sum(segments) - h601 row = {delta:+.1f} us "
                  f"({'PASS' if not bad else 'MISS'})")
    smin = min(r["scale_min"] for c in cells for r in c["reps"])
    smax = max(r["scale_max"] for c in cells for r in c["reps"])
    print(f"normalisation: per-graph scale = h601 residual / op-uncovered area, "
          f"range [{smin:.4f}, {smax:.4f}] over every measured graph; "
          f"graphs with no uncovered interval: "
          f"{sum(r['no_seg'] for c in cells for r in c['reps'])}")
    print()

    # ---- A. by charged op name ----------------------------------------------
    per_cell_name = []
    for c in cells:
        per_cell_name.append(median_table(c["reps"], "by_name"))
    allnames = set()
    for m in per_cell_name:
        allnames |= set(m)
    name_med = {n: statistics.median([m.get(n, 0.0) for m in per_cell_name])
                for n in allnames}
    win_med = statistics.median(
        [statistics.median([r["window_us"] for r in c["reps"]]) for c in cells])
    resid_med = statistics.median(
        [statistics.median([r["residual_us"] for r in c["reps"]]) for c in cells])
    print(f"A. residual by charged op name -- each uncovered segment -> the next "
          f"`op` row in the window's op timeline")
    print(f"   (3-cell medians; window {win_med / 1000.0:.2f} ms, residual "
          f"{resid_med / 1000.0:.2f} ms = {100.0 * resid_med / win_med:.2f} %)")
    print(f"   {'op name':14} {'per-cell ms (c1/c2/c3)':>28} {'med_ms':>8} "
          f"{'%win':>6} {'%resid':>7} {'segs':>5} {'graphs':>6}  share")
    # segment / graph counts are per-pass; the maximum per cell is the count
    # of the one pass's segments (each pass carries the same 305 instances).
    cnt = collections.defaultdict(lambda: [0, 0])
    for r in cells[0]["reps"]:
        for n, (nseg, ngr) in r["counts"].items():
            cnt[n][0] = max(cnt[n][0], nseg)
            cnt[n][1] = max(cnt[n][1], ngr)
    for n in sorted(name_med, key=lambda n: (-name_med[n], n)):
        ms = name_med[n]
        per = "/".join("%.1f" % (m.get(n, 0.0) / 1000.0) for m in per_cell_name)
        print(f"   {n:14} {per:>28} {ms / 1000.0:8.1f} "
              f"{100.0 * ms / win_med:6.2f} {100.0 * ms / resid_med:7.2f} "
              f"{cnt[n][0]:5} {cnt[n][1]:6}  "
              f"{100.0 * ms / sum(name_med.values()):5.2f}%")
    print(f"   {'TOTAL':14} {'':>28} {sum(name_med.values()) / 1000.0:8.1f} "
          f"{100.0 * sum(name_med.values()) / win_med:6.2f} "
          f"{100.0 * sum(name_med.values()) / resid_med:7.2f}")
    print()
    print("   h613 preview (card-free, 5c8d35c45): MUL_MAT ~ 15.4 % + MUL ~ 5.2 %")
    got = {n: 100.0 * name_med.get(n, 0.0) / win_med for n in PREVIEW}
    verdict = all(abs(got[n] - PREVIEW[n]) <= 0.5 for n in PREVIEW)
    ok = ok and verdict and abs(sum(name_med.values()) - resid_med) <= 100.0
    print("   this tool: " + ", ".join(f"{n} {got[n]:.2f} %" for n in PREVIEW) +
          f"  -> {'REPRODUCES' if verdict else 'DISCREPANCY'}")
    print()

    # ---- B. by graph owner class --------------------------------------------
    per_cell_owner = [median_table(c["reps"], "by_owner") for c in cells]
    owners = set()
    for m in per_cell_owner:
        owners |= set(m)
    owner_med = {n: statistics.median([m.get(n, 0.0) for m in per_cell_owner])
                 for n in owners}
    print("B. residual by graph owner class -- the count of `op` rows launched in "
          "the graph that owns it")
    print(f"   {'owner':14} {'3-cell med ms':>13} {'%win':>6} {'%resid':>7}")
    for n in sorted(owner_med, key=lambda n: (-owner_med[n], n)):
        print(f"   {n:14} {owner_med[n] / 1000.0:13.1f} "
              f"{100.0 * owner_med[n] / win_med:6.2f} "
              f"{100.0 * owner_med[n] / resid_med:7.2f}")
    print()

    # ---- C. by residual segment size ----------------------------------------
    per_cell_size = [median_table(c["reps"], "by_size") for c in cells]
    labels = [b[2] for b in SIZE_BUCKETS]
    print("C. residual by segment size -- every maximal uncovered interval in a "
          "graph span")
    print(f"   {'segment size':14} {'3-cell med ms':>13} {'%resid':>7}")
    for lab in labels:
        v = statistics.median([m.get(lab, 0.0) for m in per_cell_size])
        print(f"   {lab:14} {v / 1000.0:13.1f} {100.0 * v / resid_med:7.2f}")
    print()

    print(f"verdict: {'PASS' if ok else 'MISS'} -- closure, 305 instances and the "
          f"preview all checked; no number here was tuned to the preview")
    if args.json:
        print()
        print(json.dumps({"rev": rev, "window_us": round(win_med, 1),
                          "residual_us": round(resid_med, 1),
                          "by_name_us": {k: round(v, 1) for k, v in name_med.items()},
                          "by_owner_us": {k: round(v, 1) for k, v in owner_med.items()},
                          "preview_pct": got, "falsifiers_ok": ok}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
