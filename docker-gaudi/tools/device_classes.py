#!/usr/bin/env python3
"""device_classes.py -- the device-time class table as an instrument (h480).

Reads one backend PROFILE CSV (GGML_GAUDI_PROFILE=<csv>) plus its run log and
prints a per-op device table for a STATED decode window, then checks the two
recorded anchors (h445's 65.04 ms/token device, h446's 14.307 ms/token
MUL_MAT).  It composes the parsing rules of ggml_prof.py (CSV kinds) and
sched_splits.py (`## SPLIT` dumps); it does not import them, so it runs under
`python -I` with nothing but the stdlib.

WINDOW RULE (stated, reproducible, derived from the log's own token cadence)
---------------------------------------------------------------------------
1. A decode token is S consecutive `graph` rows, where S is the number of
   GAUDI graph_compute calls in one decoded llama.cpp graph: 401 at
   b4baab5fc / 2af5e2d14 (the split dump's last graph is 802 splits = 401
   GAUDI + 401 CPU).  S comes from the split dump when the log has one; else
   it is detected as the repeating period of the per-graph op-row counts
   (the model graph is replayed identically every token).
2. The decode phase is the largest trailing run of S-graph groups whose
   op-count pattern equals the next group's (a replay) AND whose median graph
   span is <= SCALE x (default 4) the last group's median.  Everything before
   it is the prefill phase and is excluded.
3. The measurement window is the decode phase minus the first WARMUP complete
   tokens (default 2): token 0 is the warmup (first token after prefill) and
   token 1 is the first measured token; both are excluded.  Every prefill
   pass, every pass whose start falls before the window, and any partial
   trailing group are excluded too.

EXCLUDED SET (printed by the tool, never silently dropped)
  * the whole prefill phase (all its graph rows / passes / device us),
  * decode token 0 (warmup) and token 1 (first measured token),
  * any incomplete trailing token group (there is none when the run ends on a
    token boundary; the tool says so when there is).

ANCHORS (falsifiers)
  anchor 1: device ms/token   = mean over window tokens of the `pass` span sum
            recorded target 65.04 ms  (h445, b4baab5fc)
  anchor 2: MUL_MAT op-span ms/token, from the `Gaudi Timings:` blocks
            recorded target 14.307 ms (h446, 2af5e2d14)
  Either missing by > 5 % exits 2.  `--window whole` and `--window
  last-graphs` plant the two known wrong windows so the check can be seen to
  fail (and the tool restores nothing on its own: the wrong window is a flag).

ATTRIBUTION RULE
  A `pass` span is the only device measurement in the CSV.  A `Gaudi Timings:`
  block is one graph_compute; its op lines are the per-op op-span times (the
  perf logger's device column is exact only on the per-op carrier, BATCH=0,
  and falls back to host on the batch carrier).  The tool joins block i to
  graph i by (graph index, order), attributes the block's op lines by name,
  and reports the part of the device token no op span covers as
  "not attributed" -- it is NEVER distributed across ops.  Without timing
  blocks (h445's log has none) only single-op splits are exact; the rest is
  "not attributed".

Usage:
  device_classes.py PROFILE.csv LOG [options]

Options:
  --splits N          force S (GAUDI graph_compute per decode token)
  --warmup N          leading decode tokens excluded (default 2)
  --scale F           decode/prefill median-span ratio (default 4.0)
  --window MODE       tokens (default) | whole | last-graphs
  --last-graphs N     with --window last-graphs (default 31)
  --prompt-tokens N   for a prefill-only CSV (else read from a `ppN` test row)
  --anchor-device F   anchor 1 target ms/token (default 65.04)
  --anchor-mulmat F   anchor 2 target ms/token (default 14.307)
  --anchor-prefill F  prefill anchor ms/token (default 6.27)
  --json              also print the table as JSON

Exit: 0 = all measurable anchors within 5 %, 2 = an anchor missed,
      1 = the input could not be windowed (no decode phase / no token cadence).
"""

import argparse
import bisect
import collections
import json
import re
import statistics
import sys

PROFILE_KINDS = ("graph", "op", "pass", "stage", "copy", "api")

TIMING_OP_RE = re.compile(r"^([A-Z_0-9]+(?:\([^)]*\))?): (\d+) x ([\d.]+) us = ([\d.]+) us")
TIMING_TOTAL_RE = re.compile(
    r"^Total time: ([\d.]+) us\. \(device ([\d.]+), host ([\d.]+)\)")
SPLIT_RE = re.compile(r"## SPLIT #(\d+): (\w+) # (\d+) inputs|node #\s*(\d+) \(\s*(\w+)\):")
REV_RE = re.compile(r"^build:\s+([0-9a-f]+)\s+\((\d+)\)", re.M)
EVAL_RE = re.compile(r"llama_perf_context_print:\s+eval time =.*?/\s*(\d+) runs")
MODEL_RE = re.compile(r"^\|\s*(qwen\S*\s+\S+\s+\S+|llama\S*\s+\S+\s+\S+)\s+\|", re.M)
TEST_RE = re.compile(r"\|\s*(pp\d+|tg\d+)\s*\|")


def load_csv(path):
    """-> rows [(kind, name, t0_us, dur_us, a, b, c)] from a PROFILE CSV."""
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


def parse_log(path):
    """-> dict with blocks, dumps, rev, eval_runs, model, tests, timing summary."""
    out = {"blocks": [], "dumps": [], "rev": None, "eval_runs": None,
           "model": None, "tests": [], "summary": []}
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    for line in text.splitlines():
        s = line.strip()
        if s == "Gaudi Timings:":
            cur = []
            out["blocks"].append(cur)
            continue
        if cur is not None:
            m = TIMING_OP_RE.match(s)
            if m:
                cur.append({"sig": m.group(1), "n": int(m.group(2)),
                            "us": float(m.group(3)), "total": float(m.group(4))})
                continue
            m = TIMING_TOTAL_RE.match(s)
            if m:
                # total_us, device_us, host_us close the block
                cur = None
                continue
        if s.startswith("[gaudi-timing]"):
            out["summary"].append(s)
    # split dumps (same token grammar as sched_splits.py; prefixed logs parse too)
    graphs = []
    cur_graph = None
    for m in SPLIT_RE.finditer(text):
        if m.group(1) is not None:
            if m.group(1) == "0":
                cur_graph = []
                graphs.append(cur_graph)
            if cur_graph is None:
                continue
            cur_graph.append({"backend": m.group(2), "ops": []})
        elif cur_graph:
            cur_graph[-1]["ops"].append(m.group(5))
    out["dumps"] = graphs
    m = REV_RE.search(text)
    if m:
        out["rev"] = (m.group(1), m.group(2))
    m = EVAL_RE.search(text)
    if m:
        out["eval_runs"] = int(m.group(1))
    m = MODEL_RE.search(text)
    if m:
        out["model"] = m.group(1).strip()
    for m in TEST_RE.finditer(text):
        if m.group(1) not in out["tests"]:
            out["tests"].append(m.group(1))
    return out


def family(sig):
    """`MUL_MAT(m=...,n=...,k=...)` -> `MUL_MAT`."""
    return sig.split("(")[0]


def median(xs):
    return statistics.median(xs) if xs else 0.0


def graph_index(starts, t):
    return max(0, bisect.bisect_right(starts, t) - 1)


def splits_from_dump(dumps):
    """S = GAUDI graph_compute count of one decoded graph (most common dump)."""
    if not dumps:
        return None
    counts = collections.Counter(
        sum(1 for s in g if s["backend"] != "CPU") for g in dumps if g)
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def splits_from_period(seq):
    """Smallest p such that the last three p-length op-count periods are equal."""
    n = len(seq)
    for p in range(4, min(n // 3, 4096) + 1):
        if seq[n - p:] == seq[n - 2 * p:n - p] == seq[n - 3 * p:n - 2 * p]:
            return p
    return None


def find_decode_phase(durs, seq, s, scale):
    """Walk back whole token groups; -> (ntok, base_graph_index, why_stopped)."""
    n = len(durs)
    if not s or n < 2 * s:
        return 0, n, "no complete token pair"
    last_med = median(durs[-s:])
    k = 1
    while (k + 1) * s <= n:
        prev = seq[n - (k + 1) * s:n - k * s]
        cur = seq[n - k * s:n - (k - 1) * s]
        if prev != cur:
            return k, n - k * s, "op-count pattern breaks"
        med = median(durs[n - (k + 1) * s:n - k * s])
        if med > scale * last_med:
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
    ap.add_argument("--window", choices=("tokens", "whole", "last-graphs"), default="tokens")
    ap.add_argument("--last-graphs", type=int, default=31)
    ap.add_argument("--prompt-tokens", type=int)
    ap.add_argument("--anchor-device", type=float, default=65.04)
    ap.add_argument("--anchor-mulmat", type=float, default=14.307)
    ap.add_argument("--anchor-prefill", type=float, default=6.27)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])

    rows = load_csv(args.csv)
    log = parse_log(args.log)
    if not rows:
        raise SystemExit("empty profile")

    graphs = sorted((r for r in rows if r[0] == "graph"), key=lambda r: r[2])
    passes = sorted((r for r in rows if r[0] == "pass"), key=lambda r: r[2])
    ops = sorted((r for r in rows if r[0] == "op"), key=lambda r: r[2])
    if not graphs:
        raise SystemExit("profile has no graph rows -- nothing to window")

    starts = [g[2] for g in graphs]

    # per-graph op-row counts (the model graph's node list, replayed per token)
    seq = [0] * len(graphs)
    for r in ops:
        seq[graph_index(starts, r[2])] += 1
    durs = [g[3] for g in graphs]

    # ---- S and the decode phase -------------------------------------------------
    s = args.splits
    s_src = "forced"
    if s is None:
        s = splits_from_dump(log["dumps"])
        s_src = "split dump"
    if s is None:
        s = splits_from_period(seq)
        s_src = "op-count period"
    ntok, base, reason = find_decode_phase(durs, seq, s, args.scale) if s else (0, len(graphs), "no split count")

    prefill_graphs = graphs[:base]
    prefill_passes = [p for p in passes if graph_index(starts, p[2]) < base]
    prefill_us = sum(p[3] for p in prefill_passes)
    tail = (len(graphs) - base) % s if s else 0

    print("# device_classes.py -- per-op device time for one PROFILE CSV (h480)")
    print(f"profile      {args.csv}")
    print(f"log          {args.log}")
    if log["rev"]:
        print(f"rev          {log['rev'][0]} ({log['rev'][1]})")
    print(f"model        {log['model'] or 'not measured'}"
          + (f"   tests: {', '.join(log['tests'])}" if log["tests"] else ""))
    print(f"split count  S = {s if s else 'not measured'} "
          f"graph_compute per decode token ({s_src})")
    if log["eval_runs"] is not None:
        print(f"log tokens   llama_perf eval line reports {log['eval_runs']} run(s); "
              f"CSV gives {ntok} complete decode token(s)")
    print(f"decode       {ntok} complete token(s); base = graph #{base} "
          f"(decode-phase walk stopped: {reason}); incomplete tail {tail} graph(s)")
    if not ntok:
        # ---- prefill-only CSV: the last contiguous pass burst -------------------
        segs = []
        cur = [passes[0]] if passes else []
        for a, b in zip(passes, passes[1:]):
            if b[2] - (a[2] + a[3]) > 100000:
                segs.append(cur)
                cur = []
            cur.append(b)
        if cur:
            segs.append(cur)
        prompt = args.prompt_tokens
        if prompt is None:
            for t in log["tests"]:
                m = re.match(r"pp(\d+)$", t)
                if m:
                    prompt = int(m.group(1))
        if not segs or not prompt:
            print("window       not measured: no decode phase and no prompt length")
            return 1
        last = segs[-1]
        dev = sum(p[3] for p in last)
        measured = dev / prompt / 1000.0
        print(f"window       prefill-only CSV: last contiguous pass burst "
              f"({len(last)} passes, {dev / 1e6:.3f} s) / {prompt} prompt tokens; "
              f"excluded: every earlier burst")
        print(f"device token {measured:.3f} ms/token (prefill)")
        delta = pct(measured - args.anchor_prefill, args.anchor_prefill)
        ok = abs(delta) <= 5.0
        print(f"anchor 3     {args.anchor_prefill:.3f} ms/token prefill -> "
              f"{delta:+.2f} % {'PASS' if ok else 'MISS'} (<5 %)")
        return 0 if ok else 2

    warm = min(args.warmup, ntok)
    win_lo = base + warm * s
    win_hi = base + ntok * s
    nwin = ntok - warm
    excluded_warm = [p for p in passes if win_lo > graph_index(starts, p[2]) >= base]

    print(f"window       decode tokens {warm}..{ntok - 1} ({nwin} token(s))"
          + ("  [--window whole: THE TRAP, no token boundary]" if args.window == "whole" else "")
          + (f"  [--window last-graphs {args.last_graphs}: 31 SPLITS not tokens]"
             if args.window == "last-graphs" else ""))
    print(f"excluded     prefill: {len(prefill_graphs)} graph rows, {len(prefill_passes)} passes, "
          f"{(prefill_us / 1000.0):.3f} ms")
    print(f"             warmup token 0 + first token 1: {len(excluded_warm)} passes, "
          f"{sum(p[3] for p in excluded_warm) / 1000.0:.3f} ms")
    if tail:
        print(f"             incomplete trailing group: {tail} graph(s)")
    print(f"             the profiler itself costs ~4.6 % (5.17 ms/token); every row carries that bracket")

    # ---- device token (anchor 1) ------------------------------------------------
    bucket = collections.defaultdict(float)
    for p in passes:
        gi = graph_index(starts, p[2])
        if gi < win_lo or gi >= win_hi:
            continue
        bucket[(gi - base) // s] += p[3]
    sums = [bucket.get(t, 0.0) for t in range(warm, ntok)]

    if args.window == "whole":
        # the historical trap: sum every pass in the CSV and call it per token
        measured = sum(p[3] for p in passes) / nwin / 1000.0
        note = f"whole-CSV pass sum {sum(p[3] for p in passes) / 1e6:.3f} s / {nwin} tokens"
    elif args.window == "last-graphs":
        lo = max(0, len(graphs) - args.last_graphs)
        us = sum(p[3] for p in passes if graph_index(starts, p[2]) >= lo)
        measured = us / nwin / 1000.0
        note = (f"last {args.last_graphs} graph rows ({args.last_graphs} SPLITS, "
                f"{us / 1e6:.3f} s) / {nwin} tokens")
    else:
        measured = statistics.mean(sums) / 1000.0
        note = (f"mean of {nwin} token buckets (sd {statistics.stdev(sums) / 1000.0:.3f}, "
                f"se {statistics.stdev(sums) / len(sums) ** 0.5 / 1000.0:.3f})")
    dev_tok_us = measured * 1000.0
    print()
    print(f"device token {measured:.3f} ms/token   [{note}]")
    d1 = pct(measured - args.anchor_device, args.anchor_device)
    ok1 = abs(d1) <= 5.0
    print(f"anchor 1     {args.anchor_device:.3f} ms/token device -> {d1:+.2f} % "
          f"{'PASS' if ok1 else 'MISS'} (<5 %)")

    # ---- per-op table -----------------------------------------------------------
    blocks = log["blocks"]
    joined_mulmat = None
    rows_out = []
    if blocks:
        nb = min(len(blocks), len(graphs))
        unjoined_us = sum(b["total"] for blk in blocks[nb:] for b in blk) if len(blocks) > nb else 0.0
        tot = collections.defaultdict(float)
        launches = collections.Counter()
        mulmat_tok = 0.0
        for i in range(win_lo, win_hi):
            if i >= len(blocks):
                break
            for line in blocks[i]:
                f = family(line["sig"])
                tot[f] += line["total"]
                launches[f] += line["n"]
                if f == "MUL_MAT":
                    mulmat_tok += line["total"]
        op_span_tok = sum(tot.values()) / nwin
        joined_us = sum(tot.values())
        print()
        print(f"per-op table (op-span us; window = {nwin} tokens; "
              f"{len(tot)} class(es)"
              + ("; the planted --window applies to anchor 1 only"
                 if args.window != "tokens" else "") + ")")
        print(f"  {'name':12} {'launches/tok':>12} {'us/launch':>10} {'us/tok':>10} "
              f"{'% device':>9}  placement")
        for f in sorted(tot, key=lambda k: -tot[k]):
            n = launches[f] / nwin
            print(f"  {f:12} {n:12.1f} {tot[f] / launches[f]:10.1f} "
                  f"{tot[f] / nwin:10.1f} {pct(tot[f] / nwin, dev_tok_us):9.1f}  GAUDI")
            rows_out.append({"name": f, "launches_per_token": round(n, 3),
                             "us_per_launch": round(tot[f] / launches[f], 3),
                             "us_per_token": round(tot[f] / nwin, 3),
                             "pct_device": round(pct(tot[f] / nwin, dev_tok_us), 3),
                             "placement": "GAUDI"})
        resid = dev_tok_us - op_span_tok
        print(f"  {'not attributed':12} {'':>12} {'':>10} {resid:10.1f} "
              f"{pct(resid, dev_tok_us):9.1f}  device time no op span covers")
        rows_out.append({"name": "not attributed", "us_per_token": round(resid, 3),
                         "pct_device": round(pct(resid, dev_tok_us), 3),
                         "placement": "GAUDI"})
        print(f"  join: {nb}/{len(graphs)} graph rows have a timing block "
              f"({pct(joined_us, joined_us + unjoined_us):.1f} % of block us joined); "
              f"unjoined {unjoined_us / 1000.0:.3f} ms -- reported, never distributed")
        print(f"  note: op spans explain {pct(op_span_tok, dev_tok_us):.1f} % of the device token; "
              f"the perf logger's device column is exact only on BATCH=0 (per-op carrier)")
        joined_mulmat = mulmat_tok / nwin  # us/token
        d2 = pct(joined_mulmat / 1000.0 - args.anchor_mulmat, args.anchor_mulmat)
        ok2 = abs(d2) <= 5.0
        print(f"anchor 2     MUL_MAT {args.anchor_mulmat:.3f} ms/token -> "
              f"{joined_mulmat / 1000.0:.3f} ms/token, {d2:+.2f} % "
              f"{'PASS' if ok2 else 'MISS'} (<5 %)")
    else:
        # no timing blocks: exact device only where a split carries one op
        gops = collections.defaultdict(list)
        for r in ops:
            gops[graph_index(starts, r[2])].append(r[1])
        pdev = collections.defaultdict(float)
        for p in passes:
            pdev[graph_index(starts, p[2])] += p[3]
        dev = collections.defaultdict(float)
        launches = collections.Counter()
        exact = amb = 0.0
        amb_splits = 0
        for i in range(win_lo, win_hi):
            names = gops.get(i, [])
            d = pdev.get(i, 0.0)
            if len(names) == 1:
                dev[names[0]] += d
                launches[names[0]] += 1
                exact += d
            else:
                amb += d
                amb_splits += 1
        total_dev = exact + amb
        print()
        print(f"per-op table (exact single-op splits only; window = {nwin} tokens)")
        print("  note: this log has no `Gaudi Timings:` blocks, so a multi-op split's")
        print("  device time cannot be attributed by name; it stays `not attributed`.")
        print(f"  {'name':12} {'launches/tok':>12} {'us/launch':>10} {'us/tok':>10} "
              f"{'% device':>9}  placement")
        for f in sorted(dev, key=lambda k: -dev[k]):
            n = launches[f] / nwin
            print(f"  {f:12} {n:12.1f} {dev[f] / launches[f]:10.1f} "
                  f"{dev[f] / nwin:10.1f} {pct(dev[f], total_dev):9.1f}  GAUDI")
            rows_out.append({"name": f, "launches_per_token": round(n, 3),
                             "us_per_launch": round(dev[f] / launches[f], 3),
                             "us_per_token": round(dev[f] / nwin, 3),
                             "pct_device": round(pct(dev[f], total_dev), 3),
                             "placement": "GAUDI"})
        print(f"  {'not attributed':12} {'':>12} {'':>10} {amb / nwin:10.1f} "
              f"{pct(amb, total_dev):9.1f}  {amb_splits} multi-op split(s)")
        rows_out.append({"name": "not attributed", "us_per_token": round(amb / nwin, 3),
                         "pct_device": round(pct(amb, total_dev), 3),
                         "placement": "GAUDI"})
        print(f"  anchor 2     MUL_MAT {args.anchor_mulmat:.3f} ms/token -> "
              f"not measured (no Gaudi Timings blocks in {args.log})")

    # ---- placement (GAUDI vs CPU split) from the split dump ---------------------
    if log["dumps"]:
        g = log["dumps"][-1]
        n_g = sum(1 for x in g if x["backend"] != "CPU")
        n_c = sum(1 for x in g if x["backend"] == "CPU")
        cpu_ops = collections.Counter(op for x in g if x["backend"] == "CPU" for op in x["ops"])
        print()
        print(f"placement    last split dump: {n_g} GAUDI + {n_c} CPU splits per token")
        print(f"             CPU-split ops/token (device 0 by placement): "
              + ", ".join(f"{k} {v}" for k, v in cpu_ops.most_common(10)))
        gaudi_names = set(op for x in g if x["backend"] != "CPU" for op in x["ops"])
        block_names = set(family(l["sig"]) for blk in blocks for l in blk)
        aliases = sorted(n for n in block_names if n not in gaudi_names)
        if aliases:
            print(f"             alias: timing blocks name {aliases}; the dump's node name differs "
                  f"(same per-token count)")

    if args.json:
        print()
        print(json.dumps({"rev": log["rev"], "splits": s, "base_graph": base,
                          "decode_tokens": ntok, "window_tokens": nwin,
                          "device_ms_per_token": round(measured, 4),
                          "anchor1_delta_pct": round(d1, 3),
                          "anchor2_measured_ms": (None if joined_mulmat is None
                                                  else round(joined_mulmat / 1000.0, 4)),
                          "rows": rows_out}, indent=2))
    return 0 if ok1 and (not blocks or ok2) else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
