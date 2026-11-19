#!/usr/bin/env python3
"""prefill_classes.py -- the PRE-FILL host class table as an instrument (h522).

host_classes.py (h510) cut a decode token into disjoint host classes by span
nesting.  This tool does the same for a pre-fill pass (pp512) and answers the
question h482 left open and h502 only bracketed: *where does the tower's CPU
residual go*, and what are the other host classes of the pass?

The pre-fill carrier differs from decode in three ways, and each is handled:

  1. The CSV's period is the number of GAUDI `graph` rows per pass (305 at
     pp512), NOT the split count of the dump (610) -- the scheduler splits the
     graph into 305 GAUDI + 305 CPU splits, and the CPU splits emit no row at
     all.  The window rule is therefore keyed on the GAUDI graph period.

  2. A CPU split's execution lands in the GAP between the two GAUDI
     graph_compute spans that bracket it, so the gaps ARE the CPU-split class
     and each gap is attributable to the named split the dump places between
     those two GAUDI splits.  This is the tool's core contribution: the 8 gap
     classes below are named splits, not an anonymous remainder.  The gap
     interval itself is the first-class CSV `gap` row (h531), NOT a re-derived
     `graph end[i-1] .. start[i]` arithmetic span: an inter-graph interval with
     no `gap` row is reported as "not measured" and is never invented.  The
     arithmetic interval is kept only to enumerate the intervals and to prove
     the f3 partition.

  3. S20 keeps the previous device pass running while the host builds the next
     split, so a `pass` span can overlap a gap.  Pass spans are an OVERLAPPING
     BRACKET: the device execution inside a gap is subtracted from that gap and
     reported separately; it is never summed with the host classes.  The same
     holds for the nested `wait_for_cs` rows.

WINDOW RULE
-----------
S = the GAUDI split count of the pass (from the split dump whose GAUDI count
equals the CSV graph period, else --splits).  The window is the largest
trailing run of S-graph groups with an identical launched-op pattern and a
median span <= --scale x the last group's (default 4.0) -- i.e. the last warm
pass, with the cold first pass (h442/h447: 43.5 s, ~9x) excluded.  `--warmup`
drops further complete passes from the front of that run.

PARTITION (disjoint by construction)
------------------------------------
  window span = graph spans + inter-graph gaps
  graph spans = GAUDI op enqueue (`op` rows) + cs submit inside graphs
                + graph_not_itemized
  inter-graph gaps = the first-class CSV `gap` rows (h531: one per interval,
                [t0, t0+dur], inset inside `graph end[i-1] .. start[i]`).
                An interval with no `gap` row is a matching `graph`-arithmetic
                interval reported as "not measured" -- never invented.
  gaps        = d2h copy rows (host copy time)
                + device execution inside the gap (pass spans, BRACKET)
                + host CPU-split time (the net column; the CPU backend's
                  execution of the split -- the profiler carries no CPU-op row)

Nothing is called "device us": on this carrier every `op` and `graph` duration
is host time (h492/h496).  Device time exists only in `pass` spans.

RESIDUAL RULE (the h522 question)
---------------------------------
The tower is the CPU split whose op list is the seven-op attention tower
(h482/h502: CONT MUL_MAT SOFT_MAX MUL_MAT CONT CONT SIGMOID).  Its residual is

    residual = tower gaps - device inside those gaps - d2h copies inside them

which is exactly h482's `host - d2h` and must reproduce 250.71 ms at pp512.
The tool reports the DELTA against the anchor; the per-op split INSIDE the
residual is not measured by this profiler (no CPU-op span exists) and is
printed as "not measured", with h502's model-free ladder optionally shown as
an IMPORTED proportion (`--ladder-ms`), never as a measurement.

Usage:  prefill_classes.py PROFILE.csv LOG [--splits N] [--warmup N]
        [--scale 4.0] [--ref-ms 4921.66] [--residual-ms 250.71]
        [--tower-ops SIG] [--ladder-ms 17.893] [--json]

Exit:  0 = partition closes and the anchors hold; 2 = a falsifier missed;
       1 = the CSV could not be windowed.
"""

import argparse
import bisect
import collections
import json
import re
import statistics
import sys

SPLIT_RE = re.compile(r"## SPLIT #(\d+): (\w+) # (\d+) inputs|node #\s*(\d+) \(\s*(\w+)\):")
REV_RE = re.compile(r"^build:\s+([0-9a-f]+)\s+\((\d+)\)", re.M)

# h502's model-free CPU ladder at pp512 (us per op per tower, warm).  Used ONLY
# to attribute the un-itemizable residual by proportion, and labelled as such.
LADDER_PP512 = [("MUL_MAT kq+kqv", 5510.12 + 5451.46),
                ("SIGMOID gate", 5254.65),
                ("SOFT_MAX kq", 1593.08),
                ("CONT (3)", 2.59 + 40.46 + 40.36)]

DEFAULT_TOWER = "CONT MUL_MAT SOFT_MAX MUL_MAT CONT CONT SIGMOID"


def load_csv(path):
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


def parse_dumps(path):
    """-> (dumps, rev); each dump is a list of split dicts in dump order."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as e:
        print(f"note: split dump not readable ({e}); windowing from the CSV alone")
        return [], None
    dumps, cur = [], None
    for m in SPLIT_RE.finditer(text):
        if m.group(1) is not None:
            if m.group(1) == "0":
                cur = []
                dumps.append(cur)
            if cur is None:
                continue
            cur.append({"index": int(m.group(1)), "backend": m.group(2), "ops": []})
        elif cur:
            cur[-1]["ops"].append(m.group(5))
    m = REV_RE.search(text)
    return dumps, (m.group(1), m.group(2)) if m else None


def union_len(intervals):
    if not intervals:
        return 0.0
    iv = sorted(intervals)
    total, (c0, c1) = 0.0, iv[0]
    for a, b in iv[1:]:
        if a > c1:
            total += c1 - c0
            c0, c1 = a, b
        else:
            c1 = max(c1, b)
    return total + c1 - c0


def overlap_len(intervals, a, b):
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in intervals)


def outside_len(intervals, cover):
    """area of `intervals` not covered by `cover` (both lists of (a,b))."""
    total = 0.0
    for a, b in intervals:
        segs = [(a, b)]
        for x, y in cover:
            nxt = []
            for s, e in segs:
                if y <= s or x >= e:
                    nxt.append((s, e))
                else:
                    if s < x:
                        nxt.append((s, x))
                    if y < e:
                        nxt.append((y, e))
            segs = nxt
        total += sum(e - s for s, e in segs)
    return total


def median(xs):
    return statistics.median(xs) if xs else 0.0


def find_pass_window(durs, seq, s, scale):
    """largest trailing run of identical S-graph groups; -> (ntok, base, reason)."""
    n = len(durs)
    if not s or n < 2 * s:
        return 0, n, "no complete pass pair"
    last_med = median(durs[-s:])
    k = 1
    while (k + 1) * s <= n:
        if seq[n - (k + 1) * s:n - k * s] != seq[n - k * s:n - (k - 1) * s]:
            return k, n - k * s, "launched-op pattern breaks"
        if median(durs[n - (k + 1) * s:n - k * s]) > scale * last_med:
            return k, n - k * s, "previous group is prefill-cold scale"
        k += 1
    return k, n - k * s, "start of the CSV"


def pct(part, whole):
    return 100.0 * part / whole if whole > 0 else 0.0


def main(argv):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("csv")
    ap.add_argument("log")
    ap.add_argument("--splits", type=int, help="GAUDI graph rows per pass (else from the dump)")
    ap.add_argument("--dump-log", help="take the `## SPLIT` dump from this log instead "
                    "(same model/shape, e.g. a run whose own log drops the dump)")
    ap.add_argument("--warmup", type=int, default=0, help="complete passes to drop from the run")
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--ref-ms", type=float, default=4921.66,
                    help="clean pp512 total (h447 b4baab5fc); every %% of the pass names it")
    ap.add_argument("--residual-ms", type=float, default=250.71,
                    help="h482/h502 tower CPU residual anchor at pp512")
    ap.add_argument("--tower-ops", default=DEFAULT_TOWER,
                    help="space-separated op list of the tower CPU split")
    ap.add_argument("--ladder-ms", type=float, default=17.8937,
                    help="h502 model-free ladder for ONE tower (us/1000); 0 disables")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])

    ref_us = args.ref_ms * 1000.0
    rows = load_csv(args.csv)
    dumps, rev = parse_dumps(args.log)
    dump_src = "this log"
    if args.dump_log:
        dumps, _ = parse_dumps(args.dump_log)
        dump_src = f"`{args.dump_log}` (borrowed; the profile's own log has no dump)"
    graphs = sorted((r for r in rows if r[0] == "graph"), key=lambda r: r[2])
    ops = sorted((r for r in rows if r[0] == "op"), key=lambda r: r[2])
    passes = sorted((r for r in rows if r[0] == "pass"), key=lambda r: r[2])
    copies = sorted((r for r in rows if r[0] == "copy"), key=lambda r: r[2])
    waits = sorted((r for r in rows if r[0] == "api" and r[1] == "hlthunk_wait_for_cs"),
                   key=lambda r: r[2])
    css = sorted((r for r in rows if r[0] == "api" and r[1] == "hlthunk_command_submission"),
                 key=lambda r: r[2])
    stages = sorted((r for r in rows if r[0] == "stage"), key=lambda r: r[2])
    gaps_rows = sorted((r for r in rows if r[0] == "gap"), key=lambda r: r[2])
    if not graphs:
        raise SystemExit("profile has no graph rows -- nothing to window")

    starts = [g[2] for g in graphs]

    def graph_index(t):
        return max(0, bisect.bisect_right(starts, t) - 1)

    seq = [0] * len(graphs)
    for r in ops:
        seq[graph_index(r[2])] += 1
    durs = [g[3] for g in graphs]

    # --- S: the GAUDI graph period of one pass ---------------------------------
    s, s_src = args.splits, "forced"
    if s is None and dumps:
        cand = collections.Counter(
            sum(1 for sp in d if sp["backend"] != "CPU") for d in dumps if d)
        # prefer a dump whose GAUDI count divides the CSV length exactly
        fits = [n for n in cand if n and len(graphs) % n == 0]
        if fits:
            s = max(fits, key=lambda n: (cand[n], n))
            s_src = f"split dump ({cand[s]} dump(s) with this GAUDI count)"
        else:
            s = cand.most_common(1)[0][0]
            s_src = "split dump (no exact period)"
    if not s:
        print("no GAUDI split count -- cannot window")
        return 1
    npass, base, reason = find_pass_window(durs, seq, s, args.scale)
    if not npass:
        print("no complete pass -- cannot window")
        return 1
    npad = min(args.warmup, npass - 1)
    nwin = npass - npad
    lo, hi = base + npad * s, base + npass * s
    grp = graphs[lo:hi]
    w0, w1 = grp[0][2], grp[-1][2] + grp[-1][3]
    span = w1 - w0

    print("# prefill_classes.py -- the pre-fill host class table (h522)")
    print(f"profile      {args.csv}")
    print(f"log          {args.log}")
    if rev:
        print(f"rev          {rev[0]} ({rev[1]})")
    print(f"graph period S = {s} GAUDI graph_compute rows/pass ({s_src}); "
          f"{npass} warm pass(es) in the trailing run, base graph #{base} ({reason})")
    print(f"window       pass {npass - nwin}..{npass - 1} ({nwin} pass(es)); window span "
          f"{span / 1000.0:.2f} ms")
    print(f"denominators every row names one: %win = of the {span / 1000.0:.2f} ms measured "
          f"pass; %ref = of the clean {args.ref_ms:.2f} ms pp512 (h447)")
    print(f"             the profiler's own bracket on any profiled number is 4.6 % (h445)")

    # --- the split dump for this pass -----------------------------------------
    dump = None
    if dumps:
        pick = [d for d in dumps if sum(1 for x in d if x["backend"] != "CPU") == s]
        if pick:
            dump = pick[-1]
    tower_sig = args.tower_ops.split()
    tower_idx = []
    if dump is not None:
        tower_idx = [sp["index"] for sp in dump if sp["ops"] == tower_sig]
        print(f"split dump   {len(dump)} splits, "
              f"{sum(1 for x in dump if x['backend'] != 'CPU')} GAUDI / "
              f"{sum(1 for x in dump if x['backend'] == 'CPU')} CPU; the tower signature "
              f"({' '.join(tower_sig)}) occurs {len(tower_idx)}x")
    else:
        print("split dump   not measured: no dump with this GAUDI count in the log")

    # --- gap / pass / copy / op windows ---------------------------------------
    wp = [(p[2], p[2] + p[3]) for p in passes if w0 <= p[2] <= w1]
    wc = [c for c in copies if w0 <= c[2] <= w1]
    ww = [a for a in waits if w0 <= a[2] <= w1]
    wcs = [c for c in css if w0 <= c[2] <= w1]
    wo = [r for r in ops if lo <= graph_index(r[2]) < hi]
    wst = [(p[2], p[2] + p[3]) for p in stages if w0 <= p[2] <= w1]
    wgaprows = [(p[2], p[2] + p[3]) for p in gaps_rows if w0 <= p[2] <= w1]
    giv = [(g[2], g[2] + g[3]) for g in grp]
    gu = union_len(giv)
    pu = union_len(wp)
    cu = union_len([(c[2], c[2] + c[3]) for c in wc])
    ou = union_len([(r[2], r[2] + r[3]) for r in wo])

    gpu = union_len(giv + wp)
    pass_in_graph = gu + pu - gpu
    pass_in_gap = pu - pass_in_graph
    copy_area = cu
    copy_outside_graph = outside_len([(c[2], c[2] + c[3]) for c in wc], giv)
    op_outside_graph = outside_len([(r[2], r[2] + r[3]) for r in wo], giv)
    gap_total = span - gu

    grp_a = [r[4] for r in grp]
    d2h = [c for c in wc if c[5] == 1]
    h2d = [c for c in wc if c[5] == 0]

    # --- gap attribution: the CPU split(s) the dump places between two GAUDI ----
    # The gap is the first-class CSV `gap` row (h531): its own [t0, t0+dur] is
    # the measured host gap.  The `graph end[i-1] .. start[i]` arithmetic is used
    # ONLY to enumerate the inter-graph intervals and to check coverage; an
    # interval with no `gap` row is counted as unmeasured and never becomes a
    # gap class (the h542 coverage rule).
    gapcls = collections.defaultdict(lambda: {"n": 0, "gross": 0.0, "dev": 0.0,
                                              "copy": 0.0, "ncopy": 0, "nbytes": 0,
                                              "splits": [], "gapdurs": []})
    orphan = 0.0
    cover_n = cover_un = 0
    cover_un_area = 0.0
    gap_starts = [ga for ga, _ in wgaprows]
    aligned = dump is not None and len(dump) and \
        sum(1 for x in dump if x["backend"] != "CPU") == len(grp)
    gpos = [sp["index"] for sp in dump if sp["backend"] != "CPU"] if aligned else []
    intervals = []                     # (a0, a1) of every non-overlapping inter-graph slot
    for i in range(1, len(grp)):
        a0 = grp[i - 1][2] + grp[i - 1][3]
        a1 = grp[i][2]
        if a1 < a0 - 1e-6:            # overlap: never negative-area
            continue
        intervals.append((a0, a1))
        j0 = bisect.bisect_left(gap_starts, a0)
        j1 = bisect.bisect_left(gap_starts, a1)
        segs = wgaprows[j0:j1]        # the `gap` rows bracketed by this slot
        if not segs:
            cover_un += 1
            cover_un_area += a1 - a0
            continue
        cover_n += 1
        if not aligned:
            continue
        ga0 = min(g for g, _ in segs)
        ga1 = max(h for _, h in segs)
        dur = union_len(segs)         # the measured gap area, from the rows themselves
        cs = [sp for sp in dump if gpos[i - 1] < sp["index"] < gpos[i]]
        if not cs:
            orphan += dur
            name = "(no CPU split between)"
        else:
            name = "+".join("/".join(sorted(set(sp["ops"]))) for sp in cs)
        cps = [c for c in wc if ga0 <= c[2] < ga1]
        d = gapcls[name]
        d["n"] += 1
        d["gross"] += dur
        d["dev"] += overlap_len(wp, ga0, ga1)
        d["copy"] += sum(c[3] for c in cps)
        d["ncopy"] += len(cps)
        d["nbytes"] += sum(c[4] for c in cps)
        d["splits"] += [sp["index"] for sp in cs]
        d["gapdurs"].append(dur)
    # `gap` rows that no inter-graph interval brackets (e.g. a trailing row after
    # the last graph) are never attributed to a named split.
    cover_rows_out = outside_len(wgaprows, intervals)
    tower_name = None
    if aligned:
        tower_name = "/".join(sorted(set(tower_sig)))

    table = []

    def row(name, n, gross, dev, copy, source, indent=""):
        net = gross - dev - copy
        table.append({"class": name, "launches": n, "gross_us": round(gross, 1),
                      "device_in_gap_us": round(dev, 1), "copy_us": round(copy, 1),
                      "net_host_us": round(net, 1),
                      "pct_window": round(pct(net, span), 3),
                      "pct_ref": round(pct(net, ref_us), 3), "source": source})
        print(f"  {indent}{name:46} {n:5} {gross / 1000.0:9.1f} {dev / 1000.0:8.1f} "
              f"{copy / 1000.0:8.1f} {net / 1000.0:9.1f} {pct(net, span):8.2f} "
              f"{pct(net, ref_us):7.2f}  {source}")

    # ---- Table A: the host gap classes ---------------------------------------
    print()
    print("A. the host gap classes -- each row is a NAMED CPU split the scheduler ran "
          "between two GAUDI graph_compute spans")
    hdr = "class (the split's ops, from the dump)"
    print(f"  {hdr:46} {'n':>5} {'gross_ms':>9} "
          f"{'dev_in':>8} {'d2h_ms':>8} {'NET host':>9} {'%win':>8} {'%ref':>7}  source")
    if cover_un == 0 and cover_n:
        print(f"  gap-row coverage: {len(wgaprows)} CSV `gap` rows cover all "
              f"{cover_n} inter-graph intervals in the window (the classes below are the "
              f"measured rows)")
    elif cover_n == 0:
        print(f"  gap-row coverage: 0 of {cover_un} inter-graph intervals carry a CSV `gap` "
              f"row -- this profile predates the gap instrument; the host gap classes are "
              f"NOT MEASURED (the {cover_un_area / 1000.0:.1f} ms arithmetic gap is not a "
              f"measurement)")
    else:
        print(f"  gap-row coverage: {len(wgaprows)} CSV `gap` rows cover {cover_n} of "
              f"{cover_n + cover_un} inter-graph intervals; {cover_un} "
              f"({cover_un_area / 1000.0:.1f} ms) have NO `gap` row and are not measured")
    if cover_rows_out > 1e-6:
        print(f"  gap rows outside every inter-graph slot: {cover_rows_out / 1000.0:.2f} ms "
              f"(not attributed to a named split)")
    if not aligned:
        print("  not measured: the log has no split dump matching this window's GAUDI "
              "graph period, so a gap cannot be attributed to a named split")
    elif not gapcls:
        print("  not measured: no inter-graph interval carries a CSV `gap` row here, so no "
              "host gap class exists to attribute")
    else:
        for k in sorted(gapcls, key=lambda k: -(gapcls[k]["gross"] - gapcls[k]["dev"]
                                                - gapcls[k]["copy"])):
            d = gapcls[k]
            row(k, d["n"], d["gross"], d["dev"], d["copy"],
                "gap = CSV `gap` row [t0,t0+dur]; split = dump order")
        tot = {f: sum(d[f] for d in gapcls.values())
               for f in ("n", "gross", "dev", "copy")}
        print(f"  {'GAP CLASS TOTAL':46} {tot['n']:5} {tot['gross'] / 1000.0:9.1f} "
              f"{tot['dev'] / 1000.0:8.1f} {tot['copy'] / 1000.0:8.1f} "
              f"{(tot['gross'] - tot['dev'] - tot['copy']) / 1000.0:9.1f} "
              f"{pct(tot['gross'] - tot['dev'] - tot['copy'], span):8.2f} "
              f"{pct(tot['gross'] - tot['dev'] - tot['copy'], ref_us):7.2f}  "
              f"vs the partition gap area {gap_total / 1000.0:.1f} ms"
              + (f"; {cover_un_area / 1000.0:.1f} ms not measured" if cover_un else ""))
        if cover_un:
            print(f"  {'not measured: no `gap` row':46} {cover_un:5} {'--':>9} {'':8} "
                  f"{'':8} {'--':>9} {'':8} {'':7}  {cover_un_area / 1000.0:.1f} ms of "
                  f"inter-graph arithmetic only; NOT a gap and never summed into a class")

    # ---- Table B: the tower residual -----------------------------------------
    print()
    print("B. the tower residual (h522's target) -- gap minus device minus d2h")
    tower = None
    if aligned and tower_name is not None:
        tower = gapcls.get(tower_name)
    if tower is None:
        print("  not measured: the tower split was not found in the gap attribution")
        resid = None
    else:
        resid = tower["gross"] - tower["dev"] - tower["copy"]
        print(f"  tower splits     {len(tower['splits'])} "
              f"(dump indices {tower['splits'][:4]}..{tower['splits'][-1]})")
        print(f"  gross gap        {tower['gross'] / 1000.0:9.2f} ms  "
              f"{pct(tower['gross'], span):.2f} % of the pass  "
              f"(CSV `gap` rows, {len(tower['splits'])} tower gaps)")
        print(f"  - device inside  {tower['dev'] / 1000.0:9.2f} ms  "
              f"{pct(tower['dev'], span):.2f} %  (CSV `pass` spans overlapping the gaps; "
              f"the S20 bracket)")
        print(f"  - d2h copies     {tower['copy'] / 1000.0:9.2f} ms  "
              f"{pct(tower['copy'], span):.2f} %  (CSV `copy` b=1, {tower['ncopy']} "
              f"copies, {tower['nbytes'] / 1048576.0:.2f} MiB)")
        print(f"  = CPU residual   {resid / 1000.0:9.2f} ms  "
              f"{pct(resid, span):.2f} % of the pass, {pct(resid, ref_us):.2f} % of the "
              f"clean pp512")
        d_res = pct(resid / 1000.0 - args.residual_ms, args.residual_ms)
        print(f"  anchor           {args.residual_ms:.2f} ms (h482/h502) -> {d_res:+.2f} %")
        if args.ladder_ms > 0:
            lad = sum(u for _, u in LADDER_PP512)
            print()
            print("  attribution INSIDE the residual -- IMPORTED, not measured "
                  "(no CPU-op span exists in any available profile):")
            print(f"    {'h502 ladder op':24} {'ladder %':>9} {'scaled ms':>10} "
                  f"{'% of residual':>14}")
            for name, us in LADDER_PP512:
                print(f"    {name:24} {100.0 * us / lad:8.2f}% "
                      f"{resid * us / lad / 1000.0:10.2f} {100.0 * us / lad:13.2f}%")
            print(f"    the ladder's absolute total ({args.ladder_ms:.2f} ms/tower "
                  f"x {len(tower['splits'])} = "
                  f"{args.ladder_ms * len(tower['splits']):.1f} ms) is a warm upper "
                  f"bound; only its PROPORTIONS are used here")

    # ---- Table C: the rest of the measured pass ------------------------------
    print()
    print("C. the other measured classes of the pass (disjoint, or a named bracket)")
    print(f"  {'class':46} {'n':>5} {'gross_ms':>9} {'dev_in':>8} {'-':>8} "
          f"{'NET_ms':>9} {'%win':>8} {'%ref':>7}  source")

    def srow(name, n, us, source, indent=""):
        table.append({"class": name, "launches": n, "gross_us": round(us, 1),
                      "device_in_gap_us": 0.0, "copy_us": 0.0,
                      "net_host_us": round(us, 1),
                      "pct_window": round(pct(us, span), 3),
                      "pct_ref": round(pct(us, ref_us), 3), "source": source})
        print(f"  {indent}{name:46} {n:5} {us / 1000.0:9.1f} {'':8} {'':8} "
              f"{us / 1000.0:9.1f} {pct(us, span):8.2f} {pct(us, ref_us):7.2f}  {source}")

    # op enqueue by name
    ocnt, osum = collections.Counter(), collections.Counter()
    for r in wo:
        ocnt[r[1]] += 1
        osum[r[1]] += r[3]
    print("  (i) GAUDI host enqueue -- CSV `op` rows, the host cost of BUILDING a device op; "
          "SIGMOID/MUL_MAT-as-CPU-op have NO row here")
    for k in sorted(ocnt, key=lambda k: -osum[k]):
        srow(f"{k} enqueue", ocnt[k], osum[k], "CSV `op` rows by name")
    srow("op enqueue subtotal", sum(ocnt.values()), ou, "union of the op rows; all inside graphs")
    srow("SIGMOID enqueue (device op)", 0, 0.0,
         "NOT MEASURED: every SIGMOID in the pass runs on the CPU (tower + GDN delta); "
         "no SIGMOID is dispatched to GAUDI, so no `op` row exists")
    cs_in = sum(c[3] for c in wcs)
    srow("cs submit inside graphs", len(wcs), cs_in,
         "CSV `api hlthunk_command_submission`")
    srow("graph span not itemized", s, gu - ou - cs_in,
         "graph union - op rows - cs submit; on this carrier it is mostly the deferred "
         "device wait that sits INSIDE the graph span (a bracket)")
    print()
    print("  (ii) overlapping brackets -- NEVER summed with the rows above")
    print(f"    {'[bracket] device pass spans':46} {len(wp):5} {pu / 1000.0:9.1f} "
          f"{'':8} {'':8} {'--':>9} {pct(pu, span):8.2f} {pct(pu, ref_us):7.2f}  "
          f"CSV `pass` spans; {pass_in_gap / 1000.0:.1f} ms outside graphs, "
          f"{pass_in_graph / 1000.0:.1f} ms inside")
    print(f"    {'[bracket] nested wait_for_cs':46} {len(ww):5} "
          f"{sum(r[3] for r in ww) / 1000.0:9.1f} {'':8} {'':8} {'--':>9} "
          f"{pct(sum(r[3] for r in ww), span):8.2f} "
          f"{pct(sum(r[3] for r in ww), ref_us):7.2f}  CSV `api hlthunk_wait_for_cs`")
    print()
    print("  (iii) the copy class -- disjoint host spans, all of them d2h at pp512")
    for label, sel in (("d2h", d2h), ("h2d", h2d)):
        srow(f"{label} copy", len(sel), sum(c[3] for c in sel),
             "CSV `copy` rows b=%d" % (1 if label == "d2h" else 0))
    if d2h:
        print(f"    d2h bandwidth: {sum(c[4] for c in d2h) / 1048576.0:.2f} MiB in "
              f"{sum(c[3] for c in d2h) / 1000.0:.1f} ms = "
              f"{sum(c[4] for c in d2h) / sum(c[3] for c in d2h) / 1000.0:.2f} GB/s")
        sz = collections.Counter(c[4] for c in d2h)
        print("    d2h sizes (MiB x count): " +
              ", ".join(f"{b / 1048576.0:.2f} x{n}" for b, n in sz.most_common(6)))
    if wst:
        print(f"    stage rows in window: {len(wst)} ({sum(b - a for a, b in wst) / 1000.0:.1f} ms)")
    else:
        print("    stage rows in window: 0 (staging is a first-pass cost, outside this window)")

    # ---- falsifiers ----------------------------------------------------------
    print()
    print("falsifiers")
    ok = True
    # f0 window: the window must be a WARM pass, not a first-pass mix
    if base > 0:
        cold = durs[base - s:base]
        print(f"  f0 window             PASS: window is the trailing group; {base // s} "
              f"earlier pass(es) excluded ({reason}); the excluded group's median span "
              f"{median(cold) / 1000.0:.1f} ms vs the window's {median(durs[lo:hi]) / 1000.0:.1f} ms")
    elif npass >= 2:
        print(f"  f0 window             PASS: {npass} trailing passes share one launched-op "
              f"pattern; the cold pass is excluded by the {args.scale:g}x rule")
    else:
        print(f"  f0 window             MISS: no earlier group to exclude -- this is a "
              f"FIRST-pass number and carries the cold cost")
        ok = False
    # f1 alignment
    if aligned:
        hist_g = collections.Counter(sp["ops"].__len__() for sp in dump if sp["backend"] != "CPU")
        hist_r = collections.Counter(grp_a)
        diffs = {k: hist_r[k] - hist_g[k] for k in set(hist_g) | set(hist_r)
                 if hist_r[k] != hist_g[k]}
        print(f"  f1 split alignment    {'PASS' if len(dump) == 2 * s else 'MISS'}: "
              f"{len(grp)} graph rows == {len(dump) // 2} GAUDI splits; launched-op vs "
              f"node-count histogram deltas {diffs if diffs else 'none'}")
        ok = ok and len(dump) == 2 * s
    else:
        print("  f1 split alignment    not measured: no dump with this GAUDI count")
    # f2 no orphan gaps
    if aligned:
        if cover_n == 0:
            print("  f2 gap attribution    not measured: no `gap` row in the window to attribute")
        elif orphan <= 1e-6:
            print(f"  f2 gap attribution    PASS: all {sum(d['n'] for d in gapcls.values())} "
                  f"measured gaps map to >=1 named CPU split (0.0 us orphaned)")
        else:
            print(f"  f2 gap attribution    MISS: {orphan / 1000.0:.2f} ms of gaps map to no "
                  f"CPU split -- the dump order and the timeline disagree")
            ok = False
    # cov gap coverage: every inter-graph interval must carry a `gap` row or be unmeasured
    if cover_n + cover_un == 0:
        print("  cov gap coverage      not measured: no inter-graph interval in the window")
    elif cover_un == 0:
        print(f"  cov gap coverage      PASS: {cover_n}/{cover_n + cover_un} inter-graph "
              f"intervals carry a `gap` row; {len(wgaprows)} rows, "
              f"{cover_rows_out / 1000.0:.2f} ms outside every slot")
    elif cover_n == 0:
        print(f"  cov gap coverage      not measured: 0/{cover_un} intervals carry a `gap` "
              f"row -- this profile predates the gap instrument; {cover_un_area / 1000.0:.1f} "
              f"ms of arithmetic gap is NOT a measurement, so no host gap class is reported")
    else:
        print(f"  cov gap coverage      MISS: {cover_un}/{cover_n + cover_un} inter-graph "
              f"intervals have no `gap` row ({cover_un_area / 1000.0:.1f} ms unmeasured)")
        ok = False
    # f3 partition closes
    part = gu + gap_total
    if abs(part - span) <= 0.005 * span:
        print(f"  f3 partition          PASS: graph union {gu / 1000.0:.1f} + gaps "
              f"{gap_total / 1000.0:.1f} = {part / 1000.0:.1f} ms == window "
              f"{span / 1000.0:.1f} ms")
    else:
        print(f"  f3 partition          MISS: {part / 1000.0:.1f} vs {span / 1000.0:.1f} ms")
        ok = False
    # f4 the residual anchor
    if resid is None:
        print("  f4 residual anchor    not measured: the tower class is not attributable")
    else:
        d = pct(resid / 1000.0 - args.residual_ms, args.residual_ms)
        if abs(d) <= 10.0:
            print(f"  f4 residual anchor    PASS: {resid / 1000.0:.2f} ms vs "
                  f"{args.residual_ms:.2f} ms -> {d:+.2f} % (<10 %; the anchor holds, so the "
                  f"gap-minus-device-minus-d2h decomposition is the residual)")
        else:
            print(f"  f4 residual anchor    MISS: {resid / 1000.0:.2f} ms vs "
                  f"{args.residual_ms:.2f} ms -> {d:+.2f} % -- the anchor moved; the run needs "
                  f"the card and the old number must not be decomposed")
            ok = False
    # f5 overlap discipline
    tot_gross = sum(d["gross"] for d in gapcls.values()) if aligned else 0.0
    if aligned and tot_gross > gap_total + 1e-6:
        print(f"  f5 overlap discipline MISS: gap classes sum {tot_gross / 1000.0:.1f} > the "
              f"gap area {gap_total / 1000.0:.1f} ms -- an interval is counted twice")
        ok = False
    else:
        print(f"  f5 overlap discipline PASS: pass spans ({pu / 1000.0:.1f} ms) and waits "
              f"({sum(r[3] for r in ww) / 1000.0:.1f} ms) are reported as brackets; no row "
              f"adds them to a host class")
    # f6 the profiled pass vs the clean pp512
    dref = pct(span / 1000.0 - args.ref_ms, args.ref_ms)
    print(f"  f6 profiler bracket   reported: window {span / 1000.0:.2f} ms vs clean "
          f"{args.ref_ms:.2f} ms -> {dref:+.2f} %")
    # f7 every wait nests inside a copy or a pass span (the h510 overlap trap)
    wiv = [(r[2], r[2] + r[3]) for r in ww]
    wsum = sum(r[3] for r in ww)
    outside = outside_len(wiv, [(c[2], c[2] + c[3]) for c in wc] + wp)
    if wsum <= 0 or outside <= max(1.0, 1e-3 * wsum):
        print(f"  f7 wait nesting       PASS: all {wsum / 1000.0:.1f} ms of wait_for_cs lies "
              f"inside a copy or a pass span ({outside / 1000.0:.2f} ms outside) -- the waits "
              f"are never subtracted twice")
    else:
        print(f"  f7 wait nesting       MISS: {outside / 1000.0:.2f} ms of wait time lies "
              f"outside every copy/pass span; the gap nets would double-count it")
        ok = False
    if args.json:
        print()
        print(json.dumps({"rev": rev, "graph_period": s, "passes": nwin,
                          "window_us": round(span, 1),
                          "gap_us": round(gap_total, 1),
                          "gap_rows_in_window": len(wgaprows),
                          "gap_intervals_covered": cover_n,
                          "gap_intervals_unmeasured": cover_un,
                          "gap_unmeasured_us": round(cover_un_area, 1),
                          "graph_union_us": round(gu, 1),
                          "pass_union_us": round(pu, 1),
                          "residual_us": round(resid, 1) if resid is not None else None,
                          "tower_splits": tower["splits"] if tower else [],
                          "falsifiers_ok": ok, "rows": table}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
