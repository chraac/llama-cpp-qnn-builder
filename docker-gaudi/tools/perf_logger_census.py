"""Per-token op census from a GGML_GAUDI_PERF_LOGGER log (a profiling build).

The perf logger prints one table per graph_compute:

    Gaudi Timings:
    MUL_MAT(m=10240,n=1,k=5120): 1 x 208.0 us = 208.0 us (1008.2 GFLOPS) [dev 208.0 / host 81217.2]
    Total time: 81425.2 us. (device 208.0, host 81217.2)

`dev` is the host-timed span of the pass(es) that ran inside the op -- on the
per-op carrier (GGML_GAUDI_BATCH=0, one CS per op) that is one submit->wait
round trip: device execution PLUS the round trip. It is never a pure device
time; read differences between rows/configurations, not levels.

A decode token ends at the LM head (m=248320 on the 27B); the census covers the
last `--tokens` complete tokens, so the load and the prefill are excluded.

Usage:
    python -I perf_logger_census.py <log> [--tokens 6] [--lm 248320] [--top 40]
"""
import argparse
import collections
import re
import sys

RE_ROW = re.compile(
    r"^([A-Z_0-9]+)\(([^)]*)\): (\d+) x ([\d.]+) us = ([\d.]+) us"
    r"(?: \(([\d.]+) GFLOPS\))?(?: \[dev ([\d.]+) / host ([\d.]+)\])?")
RE_TOTAL = re.compile(r"^Total time: ([\d.]+) us\. \(device ([\d.]+), host ([\d.]+)\)")
RE_MM = re.compile(r"m=(\d+),n=(\d+),k=(\d+)")

# weight bytes per element by (signature hint): Q4_0 unless the row says otherwise
BPW_DEFAULT = 0.5
BPW = {"248320": 0.82}  # the 27B LM head is Q6_K (6.5625 bits)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--lm", default="248320", help="the LM head's m: one per token")
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args(argv[1:])
    raw = open(a.log, encoding="utf-8", errors="replace").read().splitlines()

    tables = []  # list of list of (op, sig, n, dev, host)
    cur = None
    for ln in raw:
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

    # token boundaries: a table that carries the LM head closes a token
    closes = [i for i, t in enumerate(tables)
              if any(r[0] == "MUL_MAT" and f"m={a.lm}," in r[1] for r in t)]
    if len(closes) < 2:
        print("fewer than two tokens found", file=sys.stderr)
        return 2
    ntok = min(a.tokens, len(closes) - 1)
    first, last = closes[-ntok - 1], closes[-1]  # tables (first, last]
    tables_per_tok = (last - first) / ntok

    per = collections.defaultdict(lambda: [0, 0.0, 0.0])  # (op, sig) -> [n, dev, host]
    cls = collections.defaultdict(lambda: [0, 0.0])       # op -> [n, dev]
    tot_dev = tot_host = 0.0
    for t in tables[first + 1:last + 1]:
        for (op, sig, n, dev, host) in t:
            if op == "__total__":
                tot_dev += dev
                tot_host += host
                continue
            e = per[(op, sig)]
            e[0] += n
            e[1] += dev
            e[2] += host
            c = cls[op]
            c[0] += n
            c[1] += dev

    print(f"log {a.log}")
    print(f"tables {len(tables)}  tokens {len(closes)}  censused {ntok}  tables/token {tables_per_tok:.1f}")
    print(f"per token: {sum(v[0] for v in cls.values()) / ntok:.0f} ops, dev-span sum {tot_dev / ntok / 1e3:.2f} ms, "
          f"host sum {tot_host / ntok / 1e3:.2f} ms")
    print("\n== by class (per token) ==")
    print(f"{'op':<12} {'n/tok':>7} {'us/op':>8} {'ms/tok':>8} {'share':>6}")
    for op, (n, d) in sorted(cls.items(), key=lambda kv: -kv[1][1]):
        print(f"{op:<12} {n / ntok:>7.1f} {d / n:>8.1f} {d / ntok / 1e3:>8.3f} {d / tot_dev * 100:>5.1f}%")

    print(f"\n== MUL_MAT signatures (per token, {ntok} tokens) ==")
    print(f"{'signature':<28} {'/tok':>5} {'MB':>7} {'i512':>5} {'i256':>5} {'dev us':>7} {'min..max':>13} {'GB/s':>6} {'ms/tok':>7} {'share':>6}")
    rows = []
    for (op, sig), (n, d, h) in per.items():
        if op != "MUL_MAT":
            continue
        mm = RE_MM.search(sig)
        if not mm:
            continue
        m_, n_, k_ = int(mm.group(1)), int(mm.group(2)), int(mm.group(3))
        mb = m_ * k_ * BPW.get(str(m_), BPW_DEFAULT) / 1e6
        rows.append((d / ntok, sig, n, d, mb, m_, n_, k_))
    rows.sort(reverse=True)
    for (dtok, sig, n, d, mb, m_, n_, k_) in rows[:a.top]:
        gbs = mb * 1e3 / (d / n) if d else 0.0
        print(f"{sig:<28} {n / ntok:>5.1f} {mb:>7.2f} {-(-m_ // 512):>5} {-(-m_ // 256):>5} {d / n:>7.1f} "
              f"{'':>13} {gbs:>6.0f} {dtok / 1e3:>7.3f} {dtok / tot_dev * 100:>5.1f}%")
    mm_dev = sum(r[0] for r in rows)
    mm_mb = sum(r[2] / ntok * r[4] for r in rows)
    print(f"\nMUL_MAT: {mm_dev / ntok / 1e3:.2f} ms/token of dev-span ({mm_dev / tot_dev * 100:.0f} %), "
          f"{mm_mb:.0f} MB of weights/token -> {mm_mb * 1e3 / (mm_dev / ntok):.0f} GB/s on the dev spans")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
