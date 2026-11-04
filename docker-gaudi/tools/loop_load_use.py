#!/usr/bin/env python3
"""Cyclic load-to-use distance inside a TPC loop body.

load_use.py scans the whole dump linearly, so a load whose consumer sits in the
*next* iteration (i.e. one carried across the loop's back edge) is never
measured -- and that is exactly the K32/K16 "boundary bubble" K47 is about.
This tool takes the densest innermost loop, treats the body as cyclic, and
reports:

  * within-body load->first-use distances,
  * carried distances (load near the end, first use near the start of the next
    iteration) as  n - i + j,
  * how many loads sit in the last quarter of the body (the boundary region).

Usage: loop_load_use.py <file.tpcasm> [...]
"""
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpcasm_slots import parse, find_loops, innermost  # noqa: E402

LD = re.compile(r"\b(ld_tnsr|ld_gx?\d*|ld_g)\b[^;]*?\bV(\d+)\b")
USE = re.compile(r"\bV(\d+)\b")
MAC = re.compile(r"\bmac\.")


def pick_loop(words):
    best, best_macs = None, -1
    for lo in innermost(find_loops(words)):
        body = words[lo["start"]:lo["end"]]
        n = sum(1 for _, w, _ in body
                if any(s and MAC.search(s) for s in w.slots))
        if n > best_macs:
            best, best_macs = lo, n
    return best


def analyse(path):
    words = parse(path)
    lo = pick_loop(words)
    if lo is None:
        return None
    body = [w for _, w, _ in words[lo["start"]:lo["end"]]]
    n = len(body)
    loads_at = {}      # reg -> [indices]
    uses_at = {}       # reg -> [indices]
    for i, w in enumerate(body):
        line = " ; ".join(w.slots)
        ld_spans = []
        for m in LD.finditer(line):
            loads_at.setdefault(int(m.group(2)), []).append(i)
            ld_spans.append((m.start(), m.end()))
        for m in USE.finditer(line):
            # a load's own destination register is not a use of it
            if any(a <= m.start() < b for a, b in ld_spans):
                continue
            uses_at.setdefault(int(m.group(1)), []).append(i)

    dist, carried = [], []
    for reg, uses in uses_at.items():
        lds = loads_at.get(reg)
        if not lds:
            continue
        for j in uses:
            # A load in the same bundle writes the register for a *later* use
            # (software pipelining); its write-back lands cycles later than the
            # VPU operand read, so the producer is the last load strictly
            # before j, else the previous iteration's last load.
            before = [i for i in lds if i < j]
            if before:
                d = j - before[-1]
                dist.append((d, False))
            else:
                i = lds[-1]            # load happens in the previous iteration
                d = n - i + j
                dist.append((d, True))
                carried.append(d)

    # loads sitting in the last quarter of the body
    edge = [i for lds in loads_at.values() for i in lds if i >= n * 3 // 4]
    return n, dist, carried, edge


if __name__ == "__main__":
    for path in sys.argv[1:]:
        r = analyse(path)
        name = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].replace(".tpcasm", "")
        if r is None:
            print(f"{name:36} no loop")
            continue
        n, dist, carried, edge = r
        if not dist:
            print(f"{name:36} body {n:3} words, no vector loads tracked")
            continue
        ds = [d for d, _ in dist]
        c = Counter(ds)
        short = sum(v for d, v in c.items() if d <= 2)
        print(f"{name:36} body {n:3} words  load-use n={len(ds):3} "
              f"mean {sum(ds)/len(ds):5.1f}  min {min(ds):3}  <=2: {short}/{len(ds)}  "
              f"carried {len(carried)}  in-last-quarter {len(edge)}")
        print("     histogram:", " ".join(f"{d}:{c[d]}" for d in sorted(c)[:12]))
