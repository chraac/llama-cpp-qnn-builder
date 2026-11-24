"""Compare per-token op censuses across GGML_GAUDI_PERF_LOGGER logs.

Usage:
    python -I perf_logger_compare.py --tokens 6 label=<log> [label=<log> ...] [--ops MUL_MAT]

Each log is censused with the same rule as perf_logger_census.py (the last N
complete decode tokens, a token ending at the LM head). One row per op
signature, one column of mean `dev` us per log. `dev` is a host-timed
submit->wait span (device execution + the CS round trip): compare columns, do
not read a column as a pure device time.
"""
import argparse
import collections
import re
import sys

RE_ROW = re.compile(
    r"^([A-Z_0-9]+)\(([^)]*)\): (\d+) x ([\d.]+) us = ([\d.]+) us"
    r"(?: \(([\d.]+) GFLOPS\))?(?: \[dev ([\d.]+) / host ([\d.]+)\])?")
RE_TOTAL = re.compile(r"^Total time: ([\d.]+) us\. \(device ([\d.]+), host ([\d.]+)\)")
BPW = {"248320": 0.82}


def load(log, lm, ntok_want):
    tables, cur = [], None
    for ln in open(log, encoding="utf-8", errors="replace").read().splitlines():
        if ln.startswith("Gaudi Timings:"):
            cur = []
            tables.append(cur)
            continue
        if cur is None:
            continue
        m = RE_TOTAL.match(ln)
        if m:
            cur.append(("__total__", "", 1, float(m.group(2)), float(m.group(3))))
            cur = None
            continue
        m = RE_ROW.match(ln)
        if m:
            dev = float(m.group(7)) if m.group(7) is not None else 0.0
            host = float(m.group(8)) if m.group(8) is not None else 0.0
            cur.append((m.group(1), m.group(2), int(m.group(3)), dev, host))
    closes = [i for i, t in enumerate(tables)
              if any(r[0] == "MUL_MAT" and f"m={lm}," in r[1] for r in t)]
    ntok = min(ntok_want, len(closes) - 1)
    per = collections.defaultdict(lambda: [0, 0.0])
    cls = collections.defaultdict(lambda: [0, 0.0])
    tot = 0.0
    for t in tables[closes[-ntok - 1] + 1:closes[-1] + 1]:
        for (op, sig, n, dev, host) in t:
            if op == "__total__":
                tot += dev
                continue
            e = per[(op, sig)]
            e[0] += n
            e[1] += dev
            c = cls[op]
            c[0] += n
            c[1] += dev
    return ntok, per, cls, tot


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--lm", default="248320")
    ap.add_argument("--ops", default="MUL_MAT,MUL,RMS_NORM,ADD,GLU")
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args(argv[1:])
    logs = []
    for s in a.specs:
        label, path = s.split("=", 1)
        logs.append((label, path, load(path, a.lm, a.tokens)))
    w = 11
    print(f"{'op(signature)':<26}" + "".join(f"{l[:w]:>{w}}" for l, _, _ in logs) + f"{'n/tok':>7}{'MB':>8}")
    want = set(a.ops.split(","))
    keys = set()
    for _, _, (ntok, per, cls, tot) in logs:
        for (op, sig) in per:
            if op in want:
                keys.add((op, sig))
    def order(k):
        op, sig = k
        m = re.search(r"m=(\d+),n=(\d+),k=(\d+)", sig)
        return (op, -(int(m.group(1)) * int(m.group(3))) if m else 0, sig)
    for k in sorted(keys, key=order):
        op, sig = k
        m = re.search(r"m=(\d+),n=(\d+),k=(\d+)", sig)
        mb = int(m.group(1)) * int(m.group(3)) * BPW.get(m.group(1), 0.5) / 1e6 if m else 0.0
        cells = ""
        ntok0 = logs[0][2][0]
        cnt = 0
        for _, _, (ntok, per, cls, tot) in logs:
            e = per.get(k)
            if e and e[0]:
                cells += f"{e[1] / e[0]:>{w}.1f}"
                cnt = e[0] / ntok
            else:
                cells += f"{'-':>{w}}"
        print(f"{(op + '(' + sig + ')') if len(op + sig) < 26 else op[:9] + '..' + sig[-14:]:<26}{cells}{cnt:>7.1f}{mb:>8.2f}")
    print()
    for op in a.ops.split(","):
        cells = ""
        for _, _, (ntok, per, cls, tot) in logs:
            c = cls.get(op)
            cells += f"{(c[1] / ntok / 1e3) if c else 0.0:>{w}.2f}"
        print(f"{(op + ' ms/token'):<26}{cells}")
    cells = "".join(f"{tot / ntok / 1e3:>{w}.2f}" for _, _, (ntok, per, cls, tot) in logs)
    print(f"{'all ops ms/token':<26}{cells}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
