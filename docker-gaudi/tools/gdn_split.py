#!/usr/bin/env python3
"""gdn_split.py -- the internal composition of the pre-fill `CPY/GATED_DELT/SIGMOID`
CPU split (h526).

prefill_classes.py (h522) aggregates the pre-fill host gap classes: each gap
between two GAUDI `graph_compute` spans is attributed to the CPU split(s) the
GGML_SCHED_DEBUG dump places between those two GAUDI split indices.  One class,
`CPY/GATED_DELT/SIGMOID`, owns 530.8 ms net = 10.76 % of the pp512 window.

This tool does not re-derive that aggregate.  It opens the same window and the
same alignment and answers the finer question: WHAT is inside the class --

  * the exact op sequence (order preserved, not a sorted set) of every instance;
  * whether the class is one repeated split shape or a mixture;
  * the per-instance net host time (gap gross - device-in-gap - d2h copy),
    reported as a min / median / max ladder over the whole class.

It also prints every DISTINCT CPU-split signature (ordered ops) that the dump
places anywhere in the pass, so a "mixture" claim is falsifiable.

It reuses the window rule of prefill_classes.py and reproduces its class total
as a self-check (the `check` line); if the two disagree the run exits 2.

Usage: gdn_split.py PROFILE.csv LOG [--dump-log D] [--splits N] [--warmup N]
       [--scale 4.0] [--target GATED_DELT] [--json]

Exit: 0 = reproduced and composed; 2 = self-check failed; 1 = not windowable.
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


def load_csv(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        header = f.readline().strip()
        if not header.startswith("kind,name,"):
            raise SystemExit(f"{path}: not a gaudi profile")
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
    """-> (dumps, rev); each split keeps ops in DUMP ORDER (not sorted)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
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


def union_len(iv):
    if not iv:
        return 0.0
    iv = sorted(iv)
    tot, (c0, c1) = 0.0, iv[0]
    for a, b in iv[1:]:
        if a > c1:
            tot += c1 - c0
            c0, c1 = a, b
        else:
            c1 = max(c1, b)
    return tot + c1 - c0


def overlap_len(iv, a, b):
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in iv)


def median(xs):
    return statistics.median(xs) if xs else 0.0


def find_pass_window(durs, seq, s, scale):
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
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("log")
    ap.add_argument("--dump-log")
    ap.add_argument("--splits", type=int)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--target", default="GATED_DELT",
                    help="report the class whose splits contain this op")
    ap.add_argument("--expect-ms", type=float, default=530.8)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])

    rows = load_csv(args.csv)
    dumps, rev = parse_dumps(args.log)
    if args.dump_log:
        dumps, _ = parse_dumps(args.dump_log)

    graphs = sorted((r for r in rows if r[0] == "graph"), key=lambda r: r[2])
    ops = sorted((r for r in rows if r[0] == "op"), key=lambda r: r[2])
    passes = sorted((r for r in rows if r[0] == "pass"), key=lambda r: r[2])
    copies = sorted((r for r in rows if r[0] == "copy"), key=lambda r: r[2])
    starts = [g[2] for g in graphs]

    def gi(t):
        return max(0, bisect.bisect_right(starts, t) - 1)

    seq = [0] * len(graphs)
    for r in ops:
        seq[gi(r[2])] += 1
    durs = [g[3] for g in graphs]

    s = args.splits
    if s is None and dumps:
        cand = collections.Counter(
            sum(1 for sp in d if sp["backend"] != "CPU") for d in dumps if d)
        fits = [n for n in cand if n and len(graphs) % n == 0]
        s = max(fits, key=lambda n: (cand[n], n)) if fits else cand.most_common(1)[0][0]
    if not s:
        print("no GAUDI split count")
        return 1
    npass, base, reason = find_pass_window(durs, seq, s, args.scale)
    if not npass:
        print("no complete pass")
        return 1
    npad = min(args.warmup, npass - 1)
    nwin = npass - npad
    lo, hi = base + npad * s, base + npass * s
    grp = graphs[lo:hi]
    w0, w1 = grp[0][2], grp[-1][2] + grp[-1][3]
    span = w1 - w0

    dump = None
    if dumps:
        pick = [d for d in dumps if sum(1 for x in d if x["backend"] != "CPU") == s]
        if pick:
            dump = pick[-1]
    aligned = dump is not None and \
        sum(1 for x in dump if x["backend"] != "CPU") == len(grp)

    wp = [(p[2], p[2] + p[3]) for p in passes if w0 <= p[2] <= w1]
    wc = [c for c in copies if w0 <= c[2] <= w1]

    print("# gdn_split.py -- inside the pre-fill GDN delta CPU split (h526)")
    print(f"profile      {args.csv}")
    print(f"log          {args.log}" + (f" (dump borrowed from {args.dump_log})"
                                       if args.dump_log else ""))
    if rev:
        print(f"rev          {rev[0]} ({rev[1]})")
    print(f"window       S = {s} GAUDI graph rows/pass; pass {npass - nwin}..{npass - 1} "
          f"({nwin} pass(es)), span {span / 1000.0:.2f} ms; {reason}")
    if not aligned:
        print("align        MISS: no dump with this GAUDI count")
        return 1

    gpos = [sp["index"] for sp in dump if sp["backend"] != "CPU"]

    # ---- every gap, attributed to its ordered CPU-split signature(s) ---------
    # gap i-1 -> i, CPU splits with gpos[i-1] < index < gpos[i]
    inst = []            # (signature, ordered_ops_list, gross, dev, copy, nbytes, idxs)
    sigcounter = collections.Counter()
    for i in range(1, len(grp)):
        a0 = grp[i - 1][2] + grp[i - 1][3]
        a1 = grp[i][2]
        if a1 < a0 - 1e-6:
            continue
        dur = a1 - a0
        cs = [sp for sp in dump if gpos[i - 1] < sp["index"] < gpos[i]]
        # signature = the concatenation of each split's ORDERED ops
        sig = "+".join("/".join(sp["ops"]) for sp in cs) if cs else "(none)"
        sigcounter[sig] += 1
        cps = [c for c in wc if a0 <= c[2] < a1]
        inst.append({
            "sig": sig,
            "idxs": [sp["index"] for sp in cs],
            "gross": dur,
            "dev": overlap_len(wp, a0, a1),
            "copy": sum(c[3] for c in cps),
            "nbytes": sum(c[4] for c in cps),
        })

    # ---- distinct ordered signatures across the whole pass -------------------
    print()
    print("1. every distinct ORDERED CPU-split signature in the pass "
          "(op order preserved, unlike the h522 class name)")
    named = collections.Counter()
    for d in [dict(sig=k) for k in sigcounter]:
        pass
    for sig, n in sorted(sigcounter.items(), key=lambda kv: -kv[1]):
        named[sig] = n
    for sig, n in named.items():
        print(f"   n={n:3}  {sig}")

    # ---- the target class ----------------------------------------------------
    tgt = [x for x in inst if args.target in x["sig"]]
    nets = [x["gross"] - x["dev"] - x["copy"] for x in tgt]
    gross = sum(x["gross"] for x in tgt)
    dev = sum(x["dev"] for x in tgt)
    copy = sum(x["copy"] for x in tgt)
    net = gross - dev - copy
    print()
    print(f"2. the {args.target} class -- {len(tgt)} instances, "
          f"net host = gross - device - d2h")
    print(f"   gross {gross / 1000.0:9.2f} ms   device {dev / 1000.0:8.2f} ms   "
          f"d2h {copy / 1000.0:7.2f} ms   NET {net / 1000.0:9.2f} ms   "
          f"{pct(net, span):6.2f} % of window")
    if nets:
        order = sorted(nets)
        print(f"   per-instance net us  min {min(nets):8.1f}   p25 {order[len(order)//4]:8.1f}   "
              f"median {median(nets):8.1f}   p75 {order[(3*len(order))//4]:8.1f}   "
              f"max {max(nets):8.1f}")
        print(f"   stdev {statistics.pstdev(nets):8.1f} us   "
              f"max/min {max(nets) / min(nets) if min(nets) > 0 else float('inf'):.2f}x")
        print("   ladder (per split instance, us), first 8 / last 8 of the pass:")
        print("     " + "  ".join(f"{v:.0f}" for v in nets[:8]) + "  ...  " +
              "  ".join(f"{v:.0f}" for v in nets[-8:]))
    print(f"   self-check   class net {net / 1000.0:.1f} ms vs h522 header "
          f"{args.expect_ms:.1f} ms")
    ok = abs(net / 1000.0 - args.expect_ms) <= 1.0

    # ---- shape / mixture -----------------------------------------------------
    shapes = collections.Counter(x["sig"] for x in tgt)
    print()
    print("3. shape census of the target class")
    for sig, n in shapes.most_common():
        sn = sum(x["gross"] - x["dev"] - x["copy"] for x in tgt if x["sig"] == sig)
        print(f"   {n:3} x  {sig}   net {sn / 1000.0:8.2f} ms "
              f"({pct(sn, net):5.1f} % of the class)")
    print(f"   => {'ONE repeated shape' if len(shapes) == 1 else str(len(shapes)) + ' shapes (MIXTURE)'}")

    # ---- per-op attribution note --------------------------------------------
    print()
    print("4. the split's ops and their shapes (sizes from the dump's node lines)")
    seen = set()
    for d in dumps:
        for sp in d:
            if args.target in sp["ops"]:
                seen.add(tuple(sp["ops"]))
    for opset in seen:
        print(f"   split ops (ordered): {' -> '.join(opset)}")
    print("   per-OP time inside a split: NOT MEASURED -- the profiler carries no "
          "CPU-op span; only the per-SPLIT net above exists")

    if args.json:
        print()
        print(json.dumps({
            "rev": rev, "window_us": round(span, 1),
            "class_instances": len(tgt),
            "class_net_us": round(net, 1),
            "per_instance_net_us": [round(v, 1) for v in nets],
            "distinct_ordered_signatures": dict(sigcounter),
            "target_shapes": {k: v for k, v in shapes.items()},
            "self_check_ok": ok,
        }, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
