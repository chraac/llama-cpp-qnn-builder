#!/usr/bin/env python3
"""Diff the CPU split census of two llama.cpp scheduler dumps.

Reuses sched_splits.parse (no fork) and prints, for the CPU splits only:

  * per-signature counts in A and B, and the delta (a split class is the
    ordered op list, e.g. "SCALE+GET_ROWS+CPY");
  * per-op counts and the delta;
  * per-arity counts and the delta (how many host round trips each size).

The point is to attribute a split-count delta to a *named* class instead of a
total: a shared op name is not a population, so the signature (the exact
ordered list) is the unit.

Usage:  split_diff.py <a.log> <b.log> [--graph N] [--graph-b M]

  --graph N    graph index to read from A (default: last)
  --graph-b M  graph index to read from B (default: last)

A is the baseline; delta = B - A. Example (the three -nkvo corners):

  split_diff.py h443_m27_nkvo0_on_S0.2af5e2d14.log \
                h443_m27_nkvo1_on_S.2af5e2d14.log --graph 18 --graph-b 18
"""

import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sched_splits


def pick(path, idx):
    graphs = sched_splits.parse(path)
    if not graphs:
        raise SystemExit(f'{path}: no "## SPLIT" lines')
    g = graphs[idx]
    cpu = [s for s in g if s['backend'] == 'CPU']
    return g, cpu


def census(cpu):
    sig = collections.Counter('+'.join(s['ops']) for s in cpu)
    op = collections.Counter(o for s in cpu for o in s['ops'])
    arity = collections.Counter(len(s['ops']) for s in cpu)
    return sig, op, arity


def diff(counter_a, counter_b, label, fmt=lambda k: str(k)):
    keys = set(counter_a) | set(counter_b)
    rows = [(counter_b.get(k, 0) - counter_a.get(k, 0), k) for k in keys]
    rows.sort(key=lambda r: (-abs(r[0]), str(r[1])))
    print(f'\n  {label} (A, B, delta):')
    for d, k in rows:
        mark = '' if d == 0 else '  <-'
        print(f'    {counter_a.get(k, 0):5d} {counter_b.get(k, 0):5d} '
              f'{d:+5d}  {fmt(k)}{mark}')


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    a_path, b_path = argv[1], argv[2]
    ga = gb = None
    if '--graph' in argv:
        ga = int(argv[argv.index('--graph') + 1])
    if '--graph-b' in argv:
        gb = int(argv[argv.index('--graph-b') + 1])

    ga_graph, ga_cpu = pick(a_path, ga if ga is not None else -1)
    gb_graph, gb_cpu = pick(b_path, gb if gb is not None else -1)

    print(f'A  {a_path}\n   graph: {len(ga_graph)} splits, CPU {len(ga_cpu)}')
    print(f'B  {b_path}\n   graph: {len(gb_graph)} splits, CPU {len(gb_cpu)}')
    print(f'   CPU split delta: {len(gb_cpu) - len(ga_cpu):+d}')

    sa, oa, ta = census(ga_cpu)
    sb, ob, tb = census(gb_cpu)
    diff(sa, sb, 'CPU split signatures (ordered op list)')
    diff(oa, ob, 'CPU ops')
    diff(ta, tb, 'CPU split sizes (n ops -> count)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
