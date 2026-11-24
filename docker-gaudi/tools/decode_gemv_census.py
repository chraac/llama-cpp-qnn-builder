"""Decode GEMV census from a ggml-gaudi launch trace (GGML_GAUDI_Q8_TRACE=1
plus GGML_GAUDI_OP_TRACE=1, both raw prints; the model run needs `-v`).

A decode token ends at its LM head, so a token is the span between two LM-head
GEMV dispatches (`launching gemv (items ..., kernel ...)` whose N is `--lm`).
The census covers the LAST `--tokens` complete tokens, which excludes the load
and the prefill.

Per row: kernel x (K, N) x items x n_tok, the launches per token and the weight
bytes per token. `items` is the index space the launcher was given; the number
of TPCs it is split over is the launcher's decode policy (GGML_GAUDI_DECODE_PARTS,
default 12), min(items).

Usage:
    python -I decode_gemv_census.py <trace.log> [--tokens 6] [--lm 248320]
"""
import argparse
import collections
import re
import sys

RE_KN = re.compile(r"trace: K (\d+) N (\d+) N_pad (\d+)")
RE_NT = re.compile(r"\[gaudi-d6\] q[48] K (\d+) n_tok (\d+)")
RE_GEMV = re.compile(r"launching gemv \(items (\d+), kernel ([A-Za-z0-9_]+)\)")
RE_LT = re.compile(r"launch trace: ([A-Za-z0-9_]+) entry")
BPW = {"248320": 0.82}  # the 27B LM head is Q6_K; everything else here is Q4_0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--lm", type=int, default=248320, help="the LM head's N: one per token")
    a = ap.parse_args(argv[1:])
    raw = open(a.log, encoding="utf-8", errors="replace").read().splitlines()

    kn = None
    nt = None
    disp = []  # (line, kernel, K, N, items, n_tok)
    launches = collections.Counter()
    for i, ln in enumerate(raw):
        m = RE_NT.search(ln)
        if m:
            nt = int(m.group(2))
        m = RE_KN.search(ln)
        if m:
            kn = (int(m.group(1)), int(m.group(2)))
            continue
        m = RE_GEMV.search(ln)
        if m:
            k, n = kn if kn else (0, 0)
            disp.append((i, m.group(2), k, n, int(m.group(1)), nt))
            kn = None
            continue
        m = RE_LT.search(ln)
        if m:
            launches[m.group(1)] += 1

    ends = [d for d in disp if d[3] == a.lm]
    print(f"lines {len(raw)}  GEMV dispatches {len(disp)}  tokens (LM heads) {len(ends)}")
    if len(ends) < 2:
        print("fewer than two tokens found", file=sys.stderr)
        return 2
    ntok = min(a.tokens, len(ends) - 1)
    first, last = ends[-ntok - 1][0], ends[-1][0]

    rows = collections.Counter()
    for (i, kern, k, n, items, t) in disp:
        if first < i <= last:
            rows[(kern, k, n, items, t)] += 1
    tot_mb = 0.0
    print(f"censused {ntok} tokens (log lines {first}..{last})")
    print(f"\n{'kernel':<30} {'K':>6} {'N':>6} {'items':>5} {'n_tok':>5} {'/tok':>6} {'MB':>8} {'MB/tok':>8}")
    for (kern, k, n, items, t), c in sorted(rows.items(), key=lambda r: -(r[0][1] * r[0][2] * r[1])):
        short = kern[len("ggml_"):] if kern.startswith("ggml_") else kern
        mb = k * n * BPW.get(str(n), 0.5) / 1e6
        tot_mb += mb * c / ntok
        print(f"{short:<30} {k:>6} {n:>6} {items:>5} {('-' if t is None else t):>5} {c / ntok:>6.1f} {mb:>8.2f} {mb * c / ntok:>8.2f}")
    ngemv = sum(rows.values()) / ntok
    print(f"\nper token: {ngemv:.0f} GEMV launches, {tot_mb:.0f} MB of weights")
    print("\nkernel launches per token (whole trace, all kernels):")
    n_all = len(raw)
    for k, c in launches.most_common(24):
        print(f"  {c:>7} {k}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
