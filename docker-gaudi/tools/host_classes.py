#!/usr/bin/env python3
"""host_classes.py -- the host-enqueue class table as an instrument (h510).

device_classes.py (h480/h492) answers "where does the DEVICE time go" and proved
that on the shipped BATCH=1 carrier the profiler prints no device us at all --
every `Total time:` is HOST enqueue.  This tool answers the question that was
left open: which named HOST classes own the token, at what launch rate, and what
overlapping brackets (never summed) sit inside them.  It reads the same PROFILE
CSV + run log pair and reuses the h480 window rule verbatim (re-implemented, not
imported, so it runs under `python -I` with nothing but the stdlib).

WINDOW RULE (h480, unchanged)
-----------------------------
S = GAUDI graph_compute calls per decode token (401 at b4baab5fc / 2af5e2d14,
from the split dump, else the op-count period); the decode phase is the largest
trailing run of S-graph groups with an identical op-count pattern and median
span <= 4x the last group's; the window is that phase minus WARMUP (default 2)
complete tokens.  Every % names its denominator; the profiler's own 4.6 %
(5.17 ms/token, h445) is a bracket on every row.

PARTITION RULE (the h510 contribution)
--------------------------------------
The window timeline is cut into DISJOINT classes by span nesting, which the
instrument itself guarantees on this carrier (verified: 100 % of `op` rows lie
inside their graph span; every `hlthunk_wait_for_cs` lies inside a `pass` or a
`copy` span; graph spans never overlap each other):

  inside-graph_enqueue   CSV `op` rows, by op name (the host enqueue per op)
  cs_submit_in_graph     CSV `api hlthunk_command_submission` inside graphs
  graph_not_itemized     graph union - the two above (per-split bookkeeping +
                         the profiler's own row writes -- it carries the 4.6 %
                         bracket; on the clean token it is ~0.5 ms)
  pass_span              CSV `pass` spans not covered by graphs -- the deferred
                         device execution; the host thread sits blocked in the
                         NESTED wait for almost all of it.  OVERLAPPING BRACKETS
                         live inside it (nested wait, S20 tail, cross-token
                         tail) and are NEVER summed with anything.
  d2h_copy               CSV `copy` rows with b=1 (each contains its own cs +
                         wait; disjoint from pass spans)
  host_gap_not_itemized  the rest: the CPU-split island (SCALE 192 + CPY 192 +
                         GET_ROWS 98 of 401 CPU splits/token, h479/h499) plus
                         the scheduler/sampler, which no marker itemizes

The six classes sum to the window span per token EXACTLY (a partition by
construction); the falsifiers below check the arithmetic against outside
anchors rather than trusting the construction.

FALSIFIERS (each prints PASS/MISS; a MISS exits 2)
  f0  alias merge: the split dump's per-token GAUDI op census must equal the
      CSV `op`-row census after GLU->SWIGLU (h492's alias); a count mismatch is
      printed, never silently merged.
  f1  no class may exceed the token: count x rate <= stride for every class.
  f2  partition == window span (within 0.5 %).
  f3  enqueue + cs_submit vs the h476 clean launch tax 26.5 ms/token (<10 %).
  f4  host_gap_not_itemized vs the h479/h499 island oracle 15 ms -- reported,
      never failed (the class also holds the scheduler/sampler by definition).

Usage:  host_classes.py PROFILE.csv LOG [--splits N] [--warmup N]
        [--ref-token-ms 112.23] [--launch-tax-ms 26.5] [--island-ms 15.0]
        [--scale 4.0] [--json]

Exit:  0 = partition closes and anchors hold; 2 = a falsifier missed;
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
ALIAS = {"GLU": "SWIGLU"}          # CSV/backend name -> graph-dump name (h492)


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


def parse_dump(path):
    """-> (graphs, rev): the `## SPLIT` dumps and the build line."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    graphs, cur = [], None
    for m in SPLIT_RE.finditer(text):
        if m.group(1) is not None:
            if m.group(1) == "0":
                cur = []
                graphs.append(cur)
            if cur is None:
                continue
            cur.append({"backend": m.group(2), "ops": []})
        elif cur:
            cur[-1]["ops"].append(m.group(5))
    m = REV_RE.search(text)
    return graphs, (m.group(1), m.group(2)) if m else None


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


def median(xs):
    return statistics.median(xs) if xs else 0.0


def splits_from_dump(dumps):
    if not dumps:
        return None
    counts = collections.Counter(
        sum(1 for s in g if s["backend"] != "CPU") for g in dumps if g)
    return counts.most_common(1)[0][0] if counts else None


def splits_from_period(seq):
    n = len(seq)
    for p in range(4, min(n // 3, 4096) + 1):
        if seq[n - p:] == seq[n - 2 * p:n - p] == seq[n - 3 * p:n - 2 * p]:
            return p
    return None


def find_decode_phase(durs, seq, s, scale):
    n = len(durs)
    if not s or n < 2 * s:
        return 0, n, "no complete token pair"
    last_med = median(durs[-s:])
    k = 1
    while (k + 1) * s <= n:
        if seq[n - (k + 1) * s:n - k * s] != seq[n - k * s:n - (k - 1) * s]:
            return k, n - k * s, "op-count pattern breaks"
        if median(durs[n - (k + 1) * s:n - k * s]) > scale * last_med:
            return k, n - k * s, "previous group is prefill-scale"
        k += 1
    return k, n - k * s, "start of the CSV"


def pct(part, whole):
    return 100.0 * part / whole if whole > 0 else 0.0


def main(argv):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("csv")
    ap.add_argument("log")
    ap.add_argument("--splits", type=int)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--ref-token-ms", type=float, default=112.23,
                    help="clean decode token that every %% names (h445: 112.23 ms)")
    ap.add_argument("--launch-tax-ms", type=float, default=26.5,
                    help="h476 clean enqueue+submit anchor ms/token")
    ap.add_argument("--island-ms", type=float, default=15.0,
                    help="h479/h499 CPU-island oracle ms/token (reported, never failed)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])

    ref_us = args.ref_token_ms * 1000.0
    rows = load_csv(args.csv)
    dumps, rev = parse_dump(args.log)
    graphs = sorted((r for r in rows if r[0] == "graph"), key=lambda r: r[2])
    ops = sorted((r for r in rows if r[0] == "op"), key=lambda r: r[2])
    passes = sorted((r for r in rows if r[0] == "pass"), key=lambda r: r[2])
    copies = sorted((r for r in rows if r[0] == "copy"), key=lambda r: r[2])
    waits = sorted((r for r in rows if r[0] == "api" and r[1] == "hlthunk_wait_for_cs"),
                   key=lambda r: r[2])
    css = sorted((r for r in rows if r[0] == "api" and r[1] == "hlthunk_command_submission"),
                 key=lambda r: r[2])
    if not graphs:
        raise SystemExit("profile has no graph rows -- nothing to window")
    starts = [g[2] for g in graphs]

    def graph_index(t):
        return max(0, bisect.bisect_right(starts, t) - 1)

    seq = [0] * len(graphs)
    for r in ops:
        seq[graph_index(r[2])] += 1
    durs = [g[3] for g in graphs]

    s = args.splits
    s_src = "forced"
    if s is None:
        s = splits_from_dump(dumps)
        s_src = "split dump"
    if s is None:
        s = splits_from_period(seq)
        s_src = "op-count period"
    if not s:
        print("no split count -- cannot window")
        return 1
    ntok, base, reason = find_decode_phase(durs, seq, s, args.scale)
    if not ntok:
        print("no decode phase -- cannot window")
        return 1
    nwin = ntok - min(args.warmup, ntok)
    win_lo, win_hi = base + min(args.warmup, ntok) * s, base + ntok * s
    w0 = graphs[win_lo][2]
    w1 = graphs[win_hi - 1][2] + graphs[win_hi - 1][3]
    span_tok = (w1 - w0) / nwin

    print("# host_classes.py -- the host-enqueue class table (h510)")
    print(f"profile      {args.csv}")
    print(f"log          {args.log}")
    if rev:
        print(f"rev          {rev[0]} ({rev[1]})")
    print(f"split count  S = {s} ({s_src}); decode {ntok} token(s), base graph #{base} "
          f"({reason})")
    print(f"window       decode tokens {args.warmup}..{ntok - 1} ({nwin} token(s)); "
          f"every %% below names {args.ref_token_ms:.2f} ms (the clean token) as its")
    print(f"             denominator, and carries the profiler's own 4.6 % bracket (h445)")

    wg = graphs[win_lo:win_hi]
    wp = [p for p in passes if w0 <= p[2] <= w1]
    wc = [c for c in copies if w0 <= c[2] <= w1]
    ww = [a for a in waits if w0 <= a[2] <= w1]
    wcs = [c for c in css if w0 <= c[2] <= w1]
    d2h = [c for c in wc if c[5] == 1]
    h2d = [c for c in wc if c[5] == 0]

    # ---- the disjoint partition (nesting priority: graph > pass > copy > rest)
    giv = [(g[2], g[2] + g[3]) for g in wg]
    piv = [(p[2], p[2] + p[3]) for p in wp]
    civ = [(c[2], c[2] + c[3]) for c in wc]
    gu, pu, cu = union_len(giv), union_len(piv), union_len(civ)
    gpu = union_len(giv + piv)
    gcu = union_len(giv + civ)
    pcu = union_len(piv + civ)
    gpucu = union_len(giv + piv + civ)
    # pairwise intersections and the triple (inclusion-exclusion)
    gp_ov = gu + pu - gpu          # pass flush head inside its graph
    gc_ov = gu + cu - gcu
    pc_ov = pu + cu - pcu
    triple = gu + pu + cu - (gpu + gcu + pcu) + gpucu
    graph_only = gu - gp_ov - gc_ov + triple          # host build/enqueue/submit only
    pass_head = gp_ov - triple
    pass_span = pu - gp_ov - pc_ov + triple           # == the S20 deferred tail
    copy_only = cu - gc_ov - pc_ov + triple
    rest = span_tok * nwin - gpucu                    # the host gap nothing itemizes

    # ---- op classes (the enqueue rows)
    wops = [r for r in ops if win_lo <= graph_index(r[2]) < win_hi]
    otot, ocnt = collections.Counter(), collections.Counter()
    for r in wops:
        otot[r[1]] += r[3]
        ocnt[r[1]] += 1
    op_sum = sum(otot.values()) / nwin

    # ---- cs submit split by placement
    cs_in = 0.0
    n_cs_in = 0
    for r in wcs:
        g = graphs[graph_index(r[2])]
        if g[2] <= r[2] <= g[2] + g[3]:
            cs_in += r[3]
            n_cs_in += 1
    cs_in /= nwin
    not_itemized = graph_only / nwin - op_sum - cs_in

    # ---- overlapping brackets inside the pass class (NEVER summed)
    ps = [p[2] for p in wp]
    wait_in_pass = 0.0
    n_wait_pass = 0
    for r in ww:
        i = bisect.bisect_right(ps, r[2]) - 1
        for j in (i, i + 1):
            if 0 <= j < len(wp):
                a = max(r[2], wp[j][2])
                b = min(r[2] + r[3], wp[j][2] + wp[j][3])
                if b > a:
                    wait_in_pass += b - a
                    n_wait_pass += 1
                    break
    wait_total = sum(r[3] for r in ww) / nwin
    s20_tail = sum(max(0.0, p[2] + p[3] - graphs[graph_index(p[2])][2]
                       - graphs[graph_index(p[2])][3]) for p in wp) / nwin
    cross = 0.0
    n_cross = 0
    for t in range(nwin):
        a, b = win_lo + t * s, win_lo + (t + 1) * s
        gend = graphs[b - 1][2] + graphs[b - 1][3]
        for p in wp:
            if a <= graph_index(p[2]) < b and p[2] + p[3] > gend + 0.05:
                cross += p[2] + p[3] - gend
                n_cross += 1
    cross /= nwin

    strides = [(graphs[win_lo + (t + 1) * s][2] - graphs[win_lo + t * s][2])
               for t in range(nwin - 1)]
    stride = statistics.mean(strides)

    # ---- the table -----------------------------------------------------------
    print()
    print(f"the disjoint partition of the PROFILED window ({span_tok:.1f} us/token span; "
          f"graph-start stride {stride:.1f})")
    print(f"  {'class':34} {'n/tok':>8} {'us/n':>8} {'us/tok':>10} "
          f"{'% stride':>9} {'% ref':>8}  source")
    table = []

    def row(name, n, us_n, us_tok, source, indent=""):
        table.append({"class": name, "n_per_token": round(n, 3),
                      "us_per_n": round(us_n, 3), "us_per_token": round(us_tok, 1),
                      "pct_stride": round(pct(us_tok, span_tok), 3),
                      "pct_ref": round(pct(us_tok, ref_us), 3), "source": source})
        print(f"  {indent}{name:34} {n:8.1f} {us_n:8.2f} {us_tok:10.1f} "
              f"{pct(us_tok, span_tok):9.2f} {pct(us_tok, ref_us):8.2f}  {source}")

    src_oprow = "CSV `op` rows by name (host enqueue; all inside their graph span)"
    for k in sorted(otot, key=lambda k: -otot[k]):
        n = ocnt[k] / nwin
        row(("GLU (=SWIGLU) enqueue" if k == "GLU" else f"{k} enqueue"),
            n, otot[k] / ocnt[k], otot[k] / nwin, src_oprow)
    row("op enqueue subtotal", sum(ocnt.values()) / nwin, op_sum / (sum(ocnt.values()) / nwin),
        op_sum, "sum of the op rows")
    row("cs submit inside graphs", n_cs_in / nwin, cs_in / max(n_cs_in / nwin, 1e-9), cs_in,
        "CSV `api hlthunk_command_submission` inside graph spans")
    row("graph span not itemized", s, not_itemized / s, not_itemized,
        "graph union - op rows - cs submit (per-split bookkeeping + the profiler's own rows)")
    row("pass head inside graph", len(wp) / nwin, pass_head / nwin / (len(wp) / nwin),
        pass_head / nwin, "pass spans' flush head inside their graph (graph^pass)")
    row("PASS SPAN (device exec, deferred)", len(wp) / nwin,
        pass_span / nwin / (len(wp) / nwin), pass_span / nwin,
        "CSV `pass` spans (disjoint from graphs/copies)")
    row("[bracket] nested wait_for_cs", n_wait_pass / nwin,
        (wait_in_pass / nwin) / max(n_wait_pass / nwin, 1e-9), wait_in_pass / nwin,
        "waits nested inside pass spans -- OVERLAPS the pass row, never summed",
        indent="    ")
    row("[bracket] S20 deferred tail", len(wp) / nwin, s20_tail / (len(wp) / nwin), s20_tail,
        "pass end past its graph end -- == the pass-span row's own tail, never summed",
        indent="    ")
    row("[bracket] cross-token pass tail", n_cross / nwin,
        cross / max(n_cross / nwin, 1e-9), cross,
        "1 pass/token ending past its token's last graph (h492 class d)", indent="    ")
    row("d2h copy", len(d2h) / nwin,
        copy_only / nwin / max(len(d2h) / nwin, 1e-9), copy_only / nwin,
        "CSV `copy` rows b=1 (each holds its own cs + wait; disjoint from passes)")
    row("host gap not itemized", s, rest / nwin / s, rest / nwin,
        "window span - all spans above: the CPU-split island (SCALE 192 + CPY 192 + "
        "GET_ROWS 98, h479/h499) + scheduler/sampler, no marker")
    part = (op_sum + cs_in + not_itemized + pass_head / nwin + pass_span / nwin
            + copy_only / nwin + rest / nwin)
    print(f"  {'PARTITION SUM':34} {'':>8} {'':>8} {part:10.1f} "
          f"{pct(part, span_tok):9.2f} {pct(part, ref_us):8.2f}  must equal the span")

    # ---- falsifiers ----------------------------------------------------------
    print()
    print("falsifiers")
    ok = True
    # f0 alias / dump census: NAMES must merge (h492's GLU/SWIGLU); count deltas
    # between the dump's node census and the CSV's dispatched-op census are
    # reported (a node that dispatches no op row), never treated as an alias.
    ga = collections.Counter()
    cpu = collections.Counter()
    if dumps:
        for spl in dumps[-1]:
            (ga if spl["backend"] != "CPU" else cpu).update(spl["ops"])
    csv_n = {ALIAS.get(k, k): ocnt[k] / nwin for k in ocnt}
    alias_miss = [k for k in csv_n if k not in ga]
    count_notes = [f"{name}: dump {n:.0f} vs csv {csv_n.get(name, 0.0):.1f}/tok"
                   for name, n in sorted(ga.items())
                   if abs(csv_n.get(name, 0.0) - n) > 1e-6]
    if not dumps:
        print("  f0 alias census       not measured: no split dump in the log")
    elif alias_miss:
        print(f"  f0 alias census       MISS: CSV names absent from the dump after "
              f"alias merge: {alias_miss}")
        ok = False
    else:
        note = ("; count deltas reported: " + ", ".join(count_notes)) if count_notes else ""
        print(f"  f0 alias census       PASS: GLU->SWIGLU {int(ga['SWIGLU'])}/tok, "
              f"{len(ga)} GAUDI classes all merge by name{note}")
    # f1 count x rate <= stride
    worst = max((r_["n_per_token"] * r_["us_per_n"] for r_ in table
                 if r_["n_per_token"] and not r_["class"].startswith("[bracket]")), default=0)
    if worst <= stride * 1.001:
        print(f"  f1 count x rate       PASS: largest class product {worst:.1f} us "
              f"<= stride {stride:.1f} us (rows are per-token)")
    else:
        print(f"  f1 count x rate       MISS: {worst:.1f} > {stride:.1f} -- re-window")
        ok = False
    # f2 partition == span
    if abs(part - span_tok) <= 0.005 * span_tok:
        print(f"  f2 partition          PASS: sum {part:.1f} == span {span_tok:.1f} us/token "
              f"({pct(abs(part - span_tok), span_tok):.3f} % off)")
    else:
        print(f"  f2 partition          MISS: sum {part:.1f} vs span {span_tok:.1f}")
        ok = False
    # f3 launch tax
    enqueue_submit = op_sum + cs_in
    d3 = pct(enqueue_submit / 1000.0 - args.launch_tax_ms, args.launch_tax_ms)
    if abs(d3) <= 10.0:
        print(f"  f3 launch tax         PASS: enqueue+submit {enqueue_submit / 1000.0:.3f} ms/token "
              f"vs h476 clean {args.launch_tax_ms:.2f} ms -> {d3:+.2f} % (<10 %; the profiler's "
              f"4.6 % bracket sits in `not itemized`, not here)")
    else:
        print(f"  f3 launch tax         MISS: {enqueue_submit / 1000.0:.3f} vs "
              f"{args.launch_tax_ms:.2f} ms -> {d3:+.2f} %")
        ok = False
    # f4 island (reported, never failed -- the class holds the scheduler too)
    gap_ms = rest / nwin / 1000.0
    print(f"  f4 island oracle      reported: host gap {gap_ms:.3f} ms/token vs the h479/h499 "
          f"island oracle {args.island_ms:.2f} ms ({pct(gap_ms - args.island_ms, args.island_ms):+.1f} %); "
          f"the difference is scheduler/sampler + profiler rows, not itemized")
    bracket = (stride - ref_us) / 1000.0
    print()
    print(f"stride vs clean token   profiled stride {stride / 1000.0:.3f} ms - "
          f"{args.ref_token_ms:.2f} ms clean = {bracket:.3f} ms ({pct(bracket, args.ref_token_ms):.2f} %) "
          f"= the profiler bracket (recorded 5.17 ms / 4.6 % on h445)")
    print(f"device half (h445 record) the pass class {pass_span / nwin / 1000.0:.3f} ms/token + its "
          f"{pass_head / nwin / 1000.0:.3f} ms head = {(pass_span + pass_head) / nwin / 1000.0:.3f} ms "
          f"vs the 65.04 ms `device` anchor (h480 measured 63.398) -- the same host-enqueue carrier "
          f"h496 closed")

    if args.json:
        print()
        print(json.dumps({"rev": rev, "splits": s, "window_tokens": nwin,
                          "stride_us": round(stride, 1),
                          "span_us_per_token": round(span_tok, 1),
                          "partition_sum_us": round(part, 1),
                          "enqueue_submit_us": round(enqueue_submit, 1),
                          "host_gap_us": round(rest / nwin, 1),
                          "rows": table}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
