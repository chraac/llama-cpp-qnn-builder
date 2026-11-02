#!/usr/bin/env python3
"""load-to-use distance in a TPC bundle stream.

A slot audit says which slot binds; it does not say whether the loads are far
enough ahead of their consumers to cover the pipe's latency. This measures the
distance (in bundles) between each `ld_tnsr`/`ld_g` that writes a vector
register and the first instruction that reads it.

Usage: load_use.py <file.tpcasm> [...]
"""
import re
import sys
from collections import Counter

LD = re.compile(r"\b(ld_tnsr|ld_g)\b[^;]*?\b(V\d+)\b")
USE = re.compile(r"\bV(\d+)\b")


def bundles(path):
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        if not s or s.startswith(".") or s.endswith(":") or "nop;" not in s and ";" not in s:
            continue
        if re.match(r"^[a-zA-Z0-9_.]+:$", s):
            continue
        out.append(s)
    return out


def analyse(path):
    b = bundles(path)
    # every vector register written by a load -> bundle index
    pending = {}
    dist = []
    for i, line in enumerate(b):
        for m in LD.finditer(line):
            pending[m.group(2)] = i
        for m in USE.finditer(line):
            reg = "V" + m.group(1)
            if reg in pending and pending[reg] != i:
                # first *use* after the load: drop it once consumed
                if not LD.search(line) or reg not in LD.search(line).group(2):
                    dist.append(i - pending.pop(reg))
    c = Counter(dist)
    n = len(dist)
    if not n:
        return path, 0, 0, Counter()
    mean = sum(d * k for d, k in c.items()) / n
    return path, n, mean, c


if __name__ == "__main__":
    for path in sys.argv[1:]:
        p, n, mean, c = analyse(path)
        name = p.rsplit("/", 1)[-1]
        short = sum(v for d, v in c.items() if d <= 2)
        print(f"{name:44} loads={n:3}  mean distance={mean:5.1f} bundles  "
              f"<=2 away: {short}/{n} ({100 * short / max(n,1):.0f} %)")
        print("   histogram:", " ".join(f"{d}:{c[d]}" for d in sorted(c)[:10]))
