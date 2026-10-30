#!/usr/bin/env python3
"""Summarise a llama.cpp scheduler split dump (GGML_SCHED_DEBUG=2 + -v).

The dump is printed by ggml_backend_sched_split_graph once per graph and looks
like:

  ## SPLIT #3: GAUDI # 0 inputs
  node # 15 (   MUL_MAT): node_15 (40K) [GAUDI] use=1,c=1: blk.0... [GAUDI] ...

so every node carries the backend it was assigned to, and every split is one
`graph_compute` call in the profile. Pair this with the profile CSV (see
ggml_prof.py) to price a split: the gap between two `graph` spans is exactly
the CPU split that sits between them.

Usage:  sched_splits.py <dump.log> [--graph N] [--ops]

  --graph N   analyse the Nth graph dump (default: the last one, i.e. the
              steady-state decode graph when the run used -n 1)
  --ops       also print each CPU split's op list in order
"""

import sys
import re
import collections

SPLIT_RE = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs')
NODE_RE = re.compile(r'node #\s*(\d+) \(\s*(\w+)\):')


def parse(path):
    """-> list of graphs, each a list of {'backend', 'ops'[, 'inputs']}."""
    graphs = []
    cur = None
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = SPLIT_RE.match(line)
            if m:
                if m.group(1) == '0':          # a new graph starts
                    cur = []
                    graphs.append(cur)
                elif cur is None:
                    continue
                cur.append({'backend': m.group(2), 'ops': [], 'inputs': int(m.group(3))})
                continue
            m = NODE_RE.match(line)
            if m and cur:
                cur[-1]['ops'].append(m.group(2))
    return graphs


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    path = argv[1]
    want_graph = None
    show_ops = '--ops' in argv
    if '--graph' in argv:
        want_graph = int(argv[argv.index('--graph') + 1])

    graphs = parse(path)
    if not graphs:
        print(f'{path}: no "## SPLIT" lines (was the run started with -v?)')
        return 1

    print(f'{path}: {len(graphs)} graph dump(s)')
    sel = graphs[want_graph if want_graph is not None else -1]
    print(f'graph {want_graph if want_graph is not None else len(graphs) - 1}: '
          f'{len(sel)} splits')

    by_backend = collections.Counter(s['backend'] for s in sel)
    print('  by backend: ' + ', '.join(f'{k} {v}' for k, v in by_backend.most_common()))

    for backend in ('CPU', 'GAUDI'):
        ops = collections.Counter(op for s in sel if s['backend'] == backend for op in s['ops'])
        if ops:
            print(f'  {backend} ops: ' + ', '.join(f'{k} {v}' for k, v in ops.most_common()))

    sizes = collections.Counter(len(s['ops']) for s in sel if s['backend'] == 'CPU')
    if sizes:
        print('  CPU split sizes (n ops -> count): ' +
              ', '.join(f'{k} {v}' for k, v in sorted(sizes.items())))

    if show_ops:
        print('\n  CPU splits in graph order (what each host round trip runs):')
        for i, s in enumerate(sel):
            if s['backend'] != 'CPU':
                continue
            print(f'    #{i:3d} {"+".join(s["ops"])}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
