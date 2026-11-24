"""Per-pass composition against wait time, for a 27B decode token.

Inputs (same graph structure, any two runs):
  - a launch trace (GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_OP_TRACE=1, run with -v):
    per device graph, the ops it holds and, per MUL_MAT, its N and whether a
    quantizer was launched;
  - a GGML_GAUDI_PROFILE csv (profiling build): per device graph, the `pass`
    span (submit -> the wait that retires it), in order.

Both are periodic in the token (401 device graphs on the 27B at -nkvo 1), so
the i-th graph of a token in one file is the i-th graph of a token in the
other. The report prints the wait time by composition and a least-squares
fit  wait = floor + sum over classes (count x cost).

Usage:
    python -I pass_composition.py <trace.log> <profile.csv> [--tokens 6] [--top 22]
"""
import argparse
import collections
import re
import sys

RE_NNODES = re.compile(r"graph_compute: (\d+) node\(s\)")
RE_NODE = re.compile(r"graph_compute: node \d+ (\S+) \(([A-Z_0-9]+)\)")
RE_OP = re.compile(r"\[gaudi-op\] MUL_MAT (\S+) dst \S+ va \S+ ne (\d+) (\d+) ")
RE_D6 = re.compile(r"\[gaudi-d6\] q[48] K (\d+) n_tok (\d+) x (\S+) d6 (hit|miss)")
RE_GEMV = re.compile(r"launching gemv \(items (\d+), kernel (\S+)\)")


def gemv_class(name, n, kernel):
    if n == 248320:
        return "GEMV LM head (Q6_K)"
    if n == 17408:
        return "GEMV gate+up pair" if "lanes_gu" in kernel else "GEMV 17408x5120"
    return f"GEMV N={n}"


def parse_trace(path):
    """-> list of tokens; each token a list of graphs; each graph a Counter of features."""
    raw = open(path, encoding="utf-8", errors="replace").read().splitlines()
    graphs, cur = [], None
    pending_mm = None   # (name, N) awaiting its d6 line + kernel
    d6 = None
    for ln in raw:
        m = RE_NNODES.search(ln)
        if m:
            cur = collections.Counter()   # a new device graph starts here
            graphs.append(cur)
            continue
        m = RE_NODE.search(ln)
        if m and cur is not None:
            cur["op " + m.group(2)] += 1
            continue
        m = RE_OP.search(ln)
        if m:
            pending_mm = (m.group(1), int(m.group(2)))
            d6 = None
            continue
        m = RE_D6.search(ln)
        if m and pending_mm:
            d6 = m.group(4)
            continue
        m = RE_GEMV.search(ln)
        if m and pending_mm:
            kern = m.group(2)
            if "blk128shuf" in kern or "gemv_q4_0_zp" in kern or "lanes_gu" in kern or "q6_k" in kern:
                cur[gemv_class(pending_mm[0], pending_mm[1], kern)] += 1
                if d6 == "miss":
                    cur["quantizer"] += 1
                else:
                    cur["(quant cache hit)"] += 1
            pending_mm = None
    # tokens end at the LM head's graph
    ends = [i for i, g in enumerate(graphs) if any(k.startswith("GEMV LM head") for k in g)]
    return graphs, ends


def parse_csv(path, ntok, per):
    graphs, passes = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        if not f.readline().startswith("kind,"):
            raise SystemExit("not a gaudi profile csv")
        for ln in f:
            p = ln.rstrip("\n").split(",")
            if len(p) < 4:
                continue
            try:
                t0, d = float(p[2]), float(p[3])
            except ValueError:
                continue
            if p[0] == "graph":
                graphs.append((t0, d))
            elif p[0] == "pass":
                passes.append((t0, d))
    first = graphs[-ntok * per][0]
    g = [x for x in graphs if x[0] >= first]
    n = len(g) // per
    out = []
    for t in range(n):
        lo = g[t * per][0]
        hi = g[(t + 1) * per][0] if (t + 1) * per < len(g) else float('inf')
        ps = [x for x in passes if lo <= x[0] < hi]
        out.append((g[t * per:(t + 1) * per], ps))
    return out


def lstsq(A, b):
    """Normal equations with Gaussian elimination (no numpy dependency)."""
    k = len(A[0])
    M = [[sum(A[r][i] * A[r][j] for r in range(len(A))) for j in range(k)] + [sum(A[r][i] * b[r] for r in range(len(A)))] for i in range(k)]
    for i in range(k):
        M[i][i] += 1e-6 * len(A) * max(M[i][i], 1.0) / max(M[i][i], 1.0) * 1e-6 * len(A)   # a whisper of ridge
    for c in range(k):
        piv = max(range(c, k), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-9:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(k):
            if r != c:
                f = M[r][c] / M[c][c]
                for j in range(c, k + 1):
                    M[r][j] -= f * M[c][j]
    return [M[i][k] / M[i][i] for i in range(k)]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("csv")
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--per", type=int, default=401)
    ap.add_argument("--top", type=int, default=22)
    a = ap.parse_args(argv[1:])
    graphs, ends = parse_trace(a.trace)
    ntok = min(a.tokens, len(ends) - 1)
    tok = [graphs[ends[-t - 1] + 1:ends[-t] + 1] for t in range(ntok, 0, -1)]   # oldest .. newest
    csvtok = parse_csv(a.csv, ntok, a.per)[-ntok:]
    print(f"trace: {len(graphs)} device graphs, {len(ends)} tokens; csv: {len(csvtok)} tokens of {a.per} graphs")
    print("graphs per token in the trace:", [len(t) for t in tok])
    rows = []   # (counter, pass wait us, #passes in graph)
    for T, (g, ps) in zip(tok, csvtok):
        n = min(len(T), len(g))
        for i in range(n):
            lo, hi = g[i][0], (g[i + 1][0] if i + 1 < len(g) else g[i][0] + g[i][1] + 1e9)
            w = [d for (t0, d) in ps if lo <= t0 < hi]
            rows.append((T[i], sum(w), len(w)))
    tot = sum(r[1] for r in rows) / ntok
    print(f"\nper token: {len(rows) / ntok:.0f} passes, wait (pass spans) {tot:.1f} ms; "
          f"graphs with 0 pass rows: {sum(1 for r in rows if r[2] == 0) / ntok:.0f}, with >1: {sum(1 for r in rows if r[2] > 1) / ntok:.0f}")

    # by MUL_MAT count
    by = collections.defaultdict(lambda: [0, 0.0])
    for c, w, np_ in rows:
        k = sum(v for kk, v in c.items() if kk.startswith("GEMV"))
        by[k][0] += 1
        by[k][1] += w
    print(f"\n{'GEMVs in the pass':<18}{'passes/token':>13}{'wait us/pass':>13}{'ms/token':>10}")
    for k in sorted(by):
        n, s = by[k]
        print(f"{k:<18}{n / ntok:>13.0f}{s / n:>13.1f}{s / ntok / 1e3:>10.2f}")

    # by quantizer count among passes without GEMV-weight streaming
    print(f"\n{'quantizers in the pass':<22}{'passes/token':>13}{'wait us/pass':>13}{'ms/token':>10}")
    byq = collections.defaultdict(lambda: [0, 0.0])
    for c, w, np_ in rows:
        q = c.get("quantizer", 0)
        byq[q][0] += 1
        byq[q][1] += w
    for k in sorted(byq):
        n, s = byq[k]
        print(f"{k:<22}{n / ntok:>13.0f}{s / n:>13.1f}{s / ntok / 1e3:>10.2f}")

    # composition table
    comp = collections.defaultdict(lambda: [0, 0.0])
    for c, w, np_ in rows:
        key = " ".join(f"{k}x{v}" for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
        comp[key][0] += 1
        comp[key][1] += w
    print(f"\n{'top compositions by wait time per token':<96}{'/tok':>5}{'us/pass':>9}{'ms/tok':>8}")
    for key, (n, s) in sorted(comp.items(), key=lambda kv: -kv[1][1])[:a.top]:
        print(f"{key[:94]:<96}{n / ntok:>5.1f}{s / n:>9.1f}{s / ntok / 1e3:>8.2f}")

    # least squares: wait = floor + sum(count x cost)
    # `op MUL_MAT` is a linear combination of the GEMV classes (one entry per MUL_MAT
    # node, two for the fused pair) and `(quant cache hit)` mirrors `quantizer` over the
    # non-pair GEMVs: both would make the system singular, so they are not features.
    keys = sorted(k for k in {k for c, w, np_ in rows for k in c} if k not in ("op MUL_MAT", "(quant cache hit)", "op GLU"))   # GLU is 1:1 with the pair
    A = [[1.0] + [float(c.get(k, 0)) for k in keys] for c, w, np_ in rows]
    b = [w for c, w, np_ in rows]
    x = lstsq(A, b)
    if x:
        print(f"\nleast squares over {len(rows)} passes:  floor {x[0]:.1f} us per pass")
        print(f"{'class':<34}{'us per launch':>14}{'/token':>8}{'ms/token':>10}")
        items = sorted(zip(keys, x[1:]), key=lambda kv: -kv[1] * sum(c.get(kv[0], 0) for c, w, np_ in rows))
        for k, v in items:
            cnt = sum(c.get(k, 0) for c, w, np_ in rows) / ntok
            if v * cnt / ntok > 30 or abs(v) > 3:
                print(f"{k:<34}{v:>14.1f}{cnt:>8.0f}{v * cnt / 1e3:>10.2f}")
        print(f"floor per token: {x[0] * len(rows) / ntok / 1e3:.2f} ms")
    else:
        print("least squares: singular system")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
