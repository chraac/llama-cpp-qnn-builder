#!/usr/bin/env python3
"""d2h_owners.py -- who owns the PRE-FILL d2h copies (h535).

prefill_classes.py (h522) brackets the d2h copies as a class but does not name
the op that demanded each one.  At pp512 (`2d88d855c`) that class is 240 copies,
2,344.97 MiB, 497.6 ms of HOST copy time = 10.00 % of the 4,975.50 ms window.
This tool attributes every one of those copies to a named owner.

METHOD (the h477 join, adapted to pre-fill)
-------------------------------------------
A d2h copy is the host materialising a DEVICE tensor that a CPU split is about
to read.  In pre-fill a CPU split executes inside the inter-graph gap, and the
CSV `gap` row for that interval is its measured span.  So:

  owner  = the CPU split whose gap contains the copy (the demand);
  tensor = the copy's byte size, matched against that split's declared
           cross-backend inputs in the split dump (`## SPLIT #n: CPU ... inputs:
           [name ( 20M)]`).

The window's S-GAUDI split dump names the inputs exactly; the copy size equals
the declared input size, so the join is by bytes, not by a guessed op name (the
h493 rule: a shared op NAME is not a population).  Copies that fall in no gap,
or whose size matches no declared input, are COUNTED as unattributed -- never
guessed.

WINDOW RULE
-----------
Identical to prefill_classes.py (copied here so `python -I` needs no import):
S = the GAUDI graph period, and the window is the largest trailing run of
S-graph groups with one launched-op pattern and a warm median span.

Units: every number is HOST time.  The 497.6 ms is host copy time, never device.

Usage:  d2h_owners.py PROFILE.csv LOG [--splits N] [--warmup N] [--scale 4.0]
Exit:   0 = every copy attributed and every size family named; 2 = a gate missed.

`--warmup N` drops N complete passes from the front of the trailing warm run
(the same semantics as prefill_classes.py).  The default 0 keeps the original
2-pass window; `--warmup 1` is the ONE-PASS basis whose split alignment holds
(305 graph rows == 305 GAUDI splits), so a post-ship CSV can be joined.
"""

import argparse
import bisect
import collections
import re
import statistics
import sys

SPLIT_RE = re.compile(r"## SPLIT #(\d+): (\w+) # (\d+) inputs(?:: (\[.*\]))?\s*$"
                      r"|node #\s*(\d+) \(\s*(\w+)\):", re.M)
INP_RE = re.compile(r"\[\s*(.*?)\s*\(\s*(\d+)([KMG]?)\)\s*\]")
REV_RE = re.compile(r"^build:\s+([0-9a-f]+)\s+\((\d+)\)", re.M)
UNIT = {"": 1, "K": 1024, "M": 1024 * 1024, "G": 1024 ** 3}

# Semantic name for the tensor each size family turns out to be (read off the
# split dump; used only for the printed label, never for the join).
TENSOR_NOTE = {
    "qkv_mixed_transposed": "GDN fused QKV projection (blk.*.attn_qkv) output",
    "z": "GDN attention-gate projection (blk.*.attn_gate) output",
    "Qcur_full": "full-attn fused Q+gate projection (blk.*.attn_q) output",
    "Qcur_reshaped": "full-attn fused Q+gate projection (reshape of Qcur_full)",
    "Kcur_normed": "full-attn K after RMS-norm (blk.*.attn_k_norm)",
    "Qcur_normed": "full-attn Q after RMS-norm (never copied: host-visible)",
    "beta": "GDN decay / beta",
    "gate": "GDN write gate",
    "node": "GDN dt pre-softplus (alpha + bias)",
    "alpha": "GDN dt pre-softplus (alpha + bias)",
}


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
    """-> (dumps, rev); a dump is a list of splits {index, backend, ops, inputs}.
    inputs is a list of (name, floor_bytes) from the split's `inputs: [...]`."""
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError as e:
        print(f"note: split dump not readable ({e})")
        return [], None
    dumps, cur = [], None
    for m in SPLIT_RE.finditer(text):
        if m.group(1) is not None:
            if m.group(1) == "0":
                cur = []
                dumps.append(cur)
            if cur is None:
                continue
            inp = []
            if m.group(4):
                for im in INP_RE.finditer(m.group(4)):
                    unit = UNIT[im.group(3)]
                    inp.append((im.group(1), int(im.group(2)) * unit, unit))
            cur.append({"index": int(m.group(1)), "backend": m.group(2),
                        "ops": [], "inputs": inp})
        elif cur:
            cur[-1]["ops"].append(m.group(6))
    m = REV_RE.search(text)
    return dumps, (m.group(1), m.group(2)) if m else None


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


def family(raw):
    """Collapse a dump input label to its tensor family:
    'z-0 (reshaped)'->'z', 'Qcur_full-3 (view)'->'Qcur_full', 'node_41'->'node'."""
    n = re.sub(r"\s*\(.*$", "", raw).strip().split("]")[0].strip()
    if n.startswith("node_"):
        return "node"
    m = re.match(r"^(.*?)-\d+$", n)
    return m.group(1) if m else n


def match_input(names, nbytes):
    """declared inputs whose printed floor size [b, b+unit) contains nbytes."""
    return [name for name, b, unit in names if b <= nbytes < b + unit]


def main(argv):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("csv")
    ap.add_argument("log")
    ap.add_argument("--splits", type=int, help="GAUDI graph rows per pass (else from the dump)")
    ap.add_argument("--warmup", type=int, default=0,
                    help="complete passes to drop from the front of the trailing run")
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])

    rows = load_csv(args.csv)
    dumps, rev = parse_dumps(args.log)
    graphs = sorted((r for r in rows if r[0] == "graph"), key=lambda r: r[2])
    ops = sorted((r for r in rows if r[0] == "op"), key=lambda r: r[2])
    copies = sorted((r for r in rows if r[0] == "copy"), key=lambda r: r[2])
    gaps_rows = sorted((r for r in rows if r[0] == "gap"), key=lambda r: r[2])
    if not graphs:
        raise SystemExit("profile has no graph rows")

    starts = [g[2] for g in graphs]

    def graph_index(t):
        return max(0, bisect.bisect_right(starts, t) - 1)

    seq = [0] * len(graphs)
    for r in ops:
        seq[graph_index(r[2])] += 1
    durs = [g[3] for g in graphs]

    s, s_src = args.splits, "forced"
    if s is None and dumps:
        cand = collections.Counter(
            sum(1 for sp in d if sp["backend"] != "CPU") for d in dumps if d)
        fits = [n for n in cand if n and len(graphs) % n == 0]
        if fits:
            s = max(fits, key=lambda n: (cand[n], n))
            s_src = f"split dump ({cand[s]} dump(s) with this GAUDI count)"
        else:
            s = cand.most_common(1)[0][0]
            s_src = "split dump (no exact period)"
    if not s:
        raise SystemExit("no GAUDI split count -- cannot window")
    npass, base, reason = find_pass_window(durs, seq, s, args.scale)
    if not npass:
        raise SystemExit("no complete pass -- cannot window")
    npad = min(args.warmup, npass - 1)
    nwin = npass - npad
    lo, hi = base + npad * s, base + npass * s
    grp = graphs[lo:hi]
    w0, w1 = grp[0][2], grp[-1][2] + grp[-1][3]
    span = w1 - w0

    dump = None
    pick = [d for d in dumps if sum(1 for x in d if x["backend"] != "CPU") == s]
    if pick:
        dump = pick[-1]
    aligned = dump is not None and len(dump) == 2 * s and \
        sum(1 for x in dump if x["backend"] != "CPU") == len(grp)
    gpos = [sp["index"] for sp in dump if sp["backend"] != "CPU"] if aligned else []

    wc = [c for c in copies if w0 <= c[2] <= w1]
    d2h = [c for c in wc if c[5] == 1]
    wg = [g for g in gaps_rows if w0 <= g[2] <= w1]
    gapstarts = [g[2] for g in wg]

    print("# d2h_owners.py -- who owns the pre-fill d2h copies (h535)")
    print(f"profile      {args.csv}")
    if rev:
        print(f"rev          {rev[0]} ({rev[1]})")
    print(f"window       {nwin} warm pass(es) from graph #{lo} ({reason}); span "
          f"{span / 1000.0:.2f} ms; S = {s} GAUDI graphs ({s_src})")
    print(f"d2h class    {len(d2h)} copies, {sum(c[4] for c in d2h) / 2 ** 20:.2f} MiB, "
          f"{sum(c[3] for c in d2h) / 1000.0:.2f} ms HOST copy time "
          f"({pct(sum(c[3] for c in d2h), span):.2f} % of the window)")
    print(f"split dump   {'last with ' + str(s) + ' GAUDI splits' if dump else 'MISSING'}; "
          f"{'aligned' if aligned else 'NOT aligned'} to the window graphs")

    # ---- the join -------------------------------------------------------------
    own = collections.defaultdict(lambda: {"n": 0, "us": 0.0, "bytes": 0,
                                           "sizes": collections.Counter(),
                                           "inputs": collections.Counter()})
    fam = collections.defaultdict(lambda: {"n": 0, "bytes": 0, "us": 0.0,
                                           "owners": collections.Counter(),
                                           "names": collections.Counter()})
    attributed = 0
    noinput = 0          # copy in a gap but no declared input matches its size
    nogap = 0            # copy outside every gap row's hull
    otherdir = sum(1 for c in wc if c[5] != 1)

    # Assign every copy to the inter-graph gap whose `gap` row contains it.
    assignment = {}
    for i in range(1, len(grp)):
        a0 = grp[i - 1][2] + grp[i - 1][3]
        a1 = grp[i][2]
        if a1 < a0 - 1e-6:
            continue
        j0 = bisect.bisect_left(gapstarts, a0)
        j1 = bisect.bisect_left(gapstarts, a1)
        segs = wg[j0:j1]
        if not segs:
            continue
        ga0 = min(g[2] for g in segs)
        ga1 = max(g[2] + g[3] for g in segs)
        for c in d2h:
            if ga0 <= c[2] < ga1:
                assignment[id(c)] = i

    for c in d2h:
        if id(c) not in assignment:
            nogap += 1
            continue
        i = assignment[id(c)]
        cs = [sp for sp in dump if gpos[i - 1] < sp["index"] < gpos[i]] if aligned else []
        key = "+".join("/".join(sorted(set(sp["ops"]))) for sp in cs) \
            if cs else "(no CPU split between)"
        d = own[key]
        d["n"] += 1
        d["us"] += c[3]
        d["bytes"] += c[4]
        d["sizes"][c[4]] += 1
        names = [nm for sp in cs for nm in sp["inputs"]]
        m = match_input(names, c[4])
        f = fam[c[4]]
        f["n"] += 1
        f["bytes"] += c[4]
        f["us"] += c[3]
        f["owners"][key] += 1
        if m:
            attributed += 1
            for bname in {family(nm) for nm in m}:
                d["inputs"][bname] += 1
                f["names"][bname] += 1
        else:
            noinput += 1

    total_us = sum(c[3] for c in d2h)
    total_bytes = sum(c[4] for c in d2h)

    print()
    print("A. owners of the d2h class -- the CPU split whose gap the copy lies in, "
          "and the tensor it fetches")
    print(f"  {'owner (CPU split ops, from the dump)':48} {'n':>4} {'MiB':>9} {'ms':>8} "
          f"{'%497.6':>7}  how attributed")
    for k in sorted(own, key=lambda k: -own[k]["us"]):
        d = own[k]
        tens = "|".join(sorted(d["inputs"])) or "?"
        print(f"  {k:48} {d['n']:4} {d['bytes'] / 2 ** 20:9.2f} {d['us'] / 1000.0:8.2f} "
              f"{pct(d['us'], total_us):7.2f}  copy in this split's gap; size == declared "
              f"input {tens}-{{L}}")
    print(f"  {'TOTAL':48} {sum(d['n'] for d in own.values()):4} "
          f"{total_bytes / 2 ** 20:9.2f} {total_us / 1000.0:8.2f} {pct(total_us, total_us):7.2f}")

    print()
    print("B. the size law -- one named graph tensor per size family")
    print(f"  {'bytes':>10} {'MiB':>7} {'n':>4} {'MiB tot':>8} {'ms':>7}  tensor (split-dump "
          f"name; semantic)")
    for b in sorted(fam, key=lambda b: -fam[b]["bytes"]):
        f = fam[b]
        names = sorted(f["names"]) or ["(no declared input matched)"]
        notes = "; ".join(TENSOR_NOTE.get(n, "") for n in names)
        owners = ", ".join(sorted(f["owners"]))
        print(f"  {b:10} {b / 2 ** 20:7.2f} {f['n']:4} {f['bytes'] / 2 ** 20:8.2f} "
              f"{f['us'] / 1000.0:7.2f}  {'|'.join(n + '-{L}' for n in names)}  "
              f"({notes})  owner: {owners}")

    print()
    print("C. coverage")
    print(f"  copies in window        {len(d2h)}")
    print(f"  attributed to an owner  {sum(d['n'] for d in own.values())}")
    print(f"  no declared-input match {noinput}")
    print(f"  outside every gap row   {nogap}")
    print(f"  wrong direction rows    {otherdir} (b!=1)")
    print(f"  bytes / time            {total_bytes / 2 ** 20:.2f} MiB / "
          f"{total_us / 1000.0:.2f} ms")

    # ---- the lever or the close ----------------------------------------------
    # A copy is removable only if the consuming CPU split could read the tensor
    # without materialising it on the host -- i.e. the consumer moves to the
    # device, or the allocator host-maps it, or the host copy is retained across
    # splits.  All three are backend/framework edits, which the h535 rules
    # DELETE as levers.  What remains is the mandatory bill of the CPU islands.
    print()
    print("D. lever or close")
    print("  every copy is the host materialisation of a DEVICE tensor read by a CPU split.")
    print("  removing one requires the consumer to move to GAUDI, the tensor to be")
    print("  host-mapped, or the host copy to be retained across splits -- each a")
    print("  backend/framework edit, deleted as a saving by the h535 rules.")
    print(f"  => the prefill d2h is the price of the CPU-resident classes: "
          f"{len(d2h)} copies, {total_bytes / 2 ** 20:.2f} MiB, "
          f"{total_us / 1000.0:.2f} ms = {pct(total_us, span):.2f} % of the "
          f"{span / 1000.0:.2f} ms pp512 window.")
    # the one structural fact: the same device buffer is fetched twice per
    # full-attention layer (Q-norm, then the tower's gate half).  State it as
    # evidence of demand, not a lever.
    qc = sorted({n for b, f in fam.items() for n in f["names"]
                 if n in ("Qcur_full", "Qcur_reshaped")})
    qcopies = sum(f["n"] for b, f in fam.items()
                  if any(n in ("Qcur_full", "Qcur_reshaped") for n in f["names"]))
    if qcopies:
        qus = sum(f["us"] for b, f in fam.items()
                  if any(n in ("Qcur_full", "Qcur_reshaped") for n in f["names"]))
        print(f"  evidence: the full-attn fused Q+gate buffer is fetched {qcopies}x "
              f"({qus / 1000.0:.2f} ms) because two separate CPU islands each read it "
              f"(Q RMS-norm, tower gate) and the host does not retain it -- the demand, "
              f"not a lever.")

    ok = (nogap == 0 and noinput == 0 and sum(d["n"] for d in own.values()) == len(d2h)
          and all(f["names"] for f in fam.values()) and aligned)
    print()
    print(f"gate  join+sizes       {'PASS' if ok else 'MISS'}: "
          f"{sum(d['n'] for d in own.values())}/{len(d2h)} copies owned, "
          f"{sum(1 for f in fam.values() if f['names'])}/{len(fam)} size families named, "
          f"{nogap} in no gap, {noinput} unmatched")
    if args.json:
        import json
        print()
        print(json.dumps({"window_us": round(span, 1), "d2h_copies": len(d2h),
                          "d2h_bytes": total_bytes, "d2h_us": round(total_us, 1),
                          "attributed": sum(d["n"] for d in own.values()),
                          "nogap": nogap, "noinput": noinput,
                          "owners": [{"class": k, "n": d["n"],
                                      "bytes": d["bytes"], "us": round(d["us"], 1)}
                                     for k, d in own.items()],
                          "sizes": [{"bytes": b, "n": f["n"], "us": round(f["us"], 1),
                                     "names": sorted(f["names"])}
                                    for b, f in fam.items()],
                          "gate_ok": ok}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
