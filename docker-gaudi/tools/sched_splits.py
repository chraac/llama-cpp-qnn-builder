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

Two ways to get a dump, and they differ in one detail that used to break this
script: `llama-bench -v` writes bare lines, while `llama-cli -lv 5` prefixes
every line with a timestamp and level ("0.00.196.153 D node #  0 ..."). The
parse below scans the whole text for the marker and the node records in one
pass, so both forms work. `-lv 5` is required for the second form because
`common_log` drops GGML_LOG_LEVEL_DEBUG below the LOG_DEFAULT_DEBUG = 5
threshold — `-lv 1` prints nothing at all.

Usage:  sched_splits.py <dump.log> [--graph N] [--ops] [--makers]

  --graph N   analyse the Nth graph dump (default: the last one, i.e. the
              steady-state decode graph when the run used -n 1)
  --ops       also print each CPU split's op list in order
  --makers    attribute every split to the op that starts it: the first CPU op
              after a device split is the op that ENDS the device run (the
              split maker — claim it, fuse it, or make the boundary cheap), and
              the first device op after a CPU split is where the device
              re-enters
"""

import sys
import re
import collections

TOKEN_RE = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs|node #\s*(\d+) \(\s*(\w+)\):')


def parse(path):
    """-> list of graphs, each a list of {'backend', 'ops', 'inputs'}.

    One pass over the text so a prefixed line (llama-cli -lv 5) parses exactly
    like a bare one (llama-bench -v).
    """
    graphs = []
    cur = None
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    for m in TOKEN_RE.finditer(text):
        if m.group(1) is not None:             # a split marker
            if m.group(1) == '0':             # a new graph starts
                cur = []
                graphs.append(cur)
            if cur is None:
                continue
            cur.append({'backend': m.group(2), 'ops': [], 'inputs': int(m.group(3))})
        elif cur:                              # a node record
            cur[-1]['ops'].append(m.group(5))
    return graphs


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    path = argv[1]
    want_graph = None
    show_ops = '--ops' in argv
    show_makers = '--makers' in argv
    if '--graph' in argv:
        want_graph = int(argv[argv.index('--graph') + 1])

    graphs = parse(path)
    if not graphs:
        print(f'{path}: no "## SPLIT" lines (was the run started with -v / -lv 5?)')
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

    if show_makers:
        enters_cpu = collections.Counter()
        enters_dev = collections.Counter()
        for i, s in enumerate(sel):
            if i == 0 or not s['ops']:
                continue
            (enters_cpu if s['backend'] == 'CPU' else enters_dev)[s['ops'][0]] += 1
        print('  split makers (first CPU op after a device split): ' +
              ', '.join(f'{k} {v}' for k, v in enters_cpu.most_common(16)))
        print('  first DEVICE op after a CPU split:                ' +
              ', '.join(f'{k} {v}' for k, v in enters_dev.most_common(16)))

    if show_ops:
        print('\n  CPU splits in graph order (what each host round trip runs):')
        for i, s in enumerate(sel):
            if s['backend'] != 'CPU':
                continue
            print(f'    #{i:3d} {"+".join(s["ops"])}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
