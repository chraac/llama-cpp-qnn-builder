"""Per-token host/device split from GGML_GAUDI_PROFILE csv files (a profiling
build), in the same buckets ggml_prof.py's "whole-execution split" reports, per
token and side by side.

Row kinds (gaudi-prof.h): `graph` = one device graph_compute, `op` = one op
dispatched (host build/enqueue), `pass` = device busy (its span starts at the
launch and ends at the CS wait that retiles it), `copy`.

A decode token is `--graphs` device graphs (401 on the 27B at -nkvo 1). The
window is the last `--tokens` complete tokens. The token partitions exactly:

  build        sum of `op` spans                       host: the launcher's build/enqueue, inside graph_compute
  glue         graph union - build - pass-in-graph    host: the rest of graph_compute (flush, node loop)
  gaps         window - graph union - device-outside  host: between graphs (CPU islands, copies, scheduler)
  device       pass union                             device busy (execution + the wait that retires it)
    in-graph     the part inside a graph span
    outside      the part after graph_compute returned (the deferred wait)

Usage:
    python -I token_profile.py label=<csv> [label=<csv> ...] [--tokens 6] [--graphs 401]
"""
import argparse
import sys


def union_len(spans):
    spans = sorted(spans)
    tot = 0.0
    ce = None
    for s, e in spans:
        if ce is None or s > ce:
            tot += e - s
            ce = e
        elif e > ce:
            tot += e - ce
            ce = e
    return tot


def clip_len(spans, lo, hi):
    return union_len([(max(s, lo), min(e, hi)) for (s, e) in spans if e > lo and s < hi])


def load(path, tokens, ngraphs):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        if not f.readline().startswith("kind,"):
            raise SystemExit(f"{path}: not a gaudi profile csv")
        for ln in f:
            p = ln.strip().split(",")
            if len(p) < 4:
                continue
            try:
                rows.append((p[0], p[1], float(p[2]), float(p[3])))
            except ValueError:
                continue
    graphs = [r for r in rows if r[0] == "graph"]
    if len(graphs) < tokens * ngraphs:
        raise SystemExit(f"{path}: only {len(graphs)} graph rows, need {tokens * ngraphs}")
    first = graphs[-tokens * ngraphs][2]
    gl = graphs[-ngraphs:]
    lo, hi = gl[0][2], gl[-1][2]
    end = max([r[2] + r[3] for r in rows if r[0] == "pass" and lo <= r[2] <= hi] + [hi + gl[-1][3]])
    win = end - first
    g = [(r[2], r[2] + r[3]) for r in graphs if first <= r[2] < end]
    p = [(r[2], r[2] + r[3]) for r in rows if r[0] == "pass" and first <= r[2] < end]
    ops = [r for r in rows if r[0] == "op" and first <= r[2] < end]
    cps = [r for r in rows if r[0] == "copy" and first <= r[2] < end]
    n = tokens
    gu, pu = union_len(g), union_len(p)
    # a pass that straddles the end of its graph span is split at every graph boundary
    pin = 0.0
    bounds = sorted(set([s for s, _ in g] + [e for _, e in g]))
    for i in range(0, len(g)):
        s, e = g[i]
        pin += clip_len(p, s, e)
    build = sum(r[3] for r in ops) / n
    out = {
        "token": win / n / 1e3,
        "build": build / 1e3,
        "glue": (gu / n - build - pin / n) / 1e3,
        "gaps": (win / n - gu / n - (pu - pin) / n) / 1e3,
        "dev": pu / n / 1e3,
        "dev_in": pin / n / 1e3,
        "dev_out": (pu - pin) / n / 1e3,
        "ops": len(ops) / n,
        "copies": len(cps) / n,
        "copy_ms": sum(r[3] for r in cps) / n / 1e3,
    }
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--graphs", type=int, default=401)
    a = ap.parse_args(argv[1:])
    res = []
    for s in a.specs:
        label, path = s.split("=", 1)
        res.append((label, load(path, a.tokens, a.graphs)))
    cw = max(max(len(l) for l, _ in res) + 2, 9)
    cols = "".join(f"{l[:cw]:>{cw}}" for l, _ in res)
    print(f"{'per token (ms)':<28}{cols}")
    rows = [("token", "token"), ("dev", "device busy"), ("dev_in", "  inside graph_compute"),
            ("dev_out", "  after it returned"), ("build", "host build/enqueue"), ("glue", "host in-graph glue"),
            ("gaps", "host gaps (islands...)"), ("copy_ms", "  of which copies")]
    for key, title in rows:
        print(f"{title:<28}" + "".join(f"{r[key]:>{cw}.1f}" for _, r in res))
    host = [r["build"] + r["glue"] + r["gaps"] for _, r in res]
    print(f"{'host total':<28}" + "".join(f"{h:>{cw}.1f}" for h in host))
    print(f"{'host share':<28}" + "".join(f"{h / r['token'] * 100:>{cw}.0f}%" for h, (_, r) in zip(host, res)))
    print(f"{'device share':<28}" + "".join(f"{r['dev'] / r['token'] * 100:>{cw}.0f}%" for _, r in res))
    print(f"{'t/s':<28}" + "".join(f"{1000 / r['token']:>{cw}.2f}" for _, r in res))
    print(f"{'ops/token':<28}" + "".join(f"{r['ops']:>{cw}.0f}" for _, r in res))
    print(f"{'copies/token':<28}" + "".join(f"{r['copies']:>{cw}.0f}" for _, r in res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
