#!/usr/bin/env python3
"""Price a decode token's split structure: device bus time and host gaps by op family.

Pairs two artifacts of the SAME graph:
  * a `GGML_SCHED_DEBUG=2` dump (llama-bench -v, or llama-cli -lv 5), parsed in
    graph order into splits of (backend, ops);
  * a `GGML_GAUDI_PROFILE` CSV from a `-DGGML_GAUDI_PROFILING=on` build, where
    each `graph` span is one `graph_compute` call (one GAUDI split) and each
    `pass` span is its device bus time.

The alignment is by op count: the profile's Nth graph span must carry the same
number of ops as the Nth GAUDI split (the script tries a few offsets and
reports the match).

Families are assigned by walking the split order:
  * a CPU split with SOFT_MAX / ROPE / CONT opens an ATTENTION layer;
  * a CPU split with GATED_DELT / CONCAT / SSM_CONV / SOFTPLUS opens a
    DELTA layer;
  * everything before the first marker is "head" (embedding / first norms).
Every following GAUDI split (and the CPU split itself) is charged to that
layer's family until the next marker. Within one GAUDI split the device time is
split equally across its ops, so the printed op totals are a lower bound where
a split mixes types (they usually do not).

Usage:
  delta_share.py <sched.log> <profile.csv> [--graphs N] [--verbose]

`--graphs N` is the token window (default 400, one 27B decode step).
"""

import sys
import re
import collections
import csv

TOKEN_RE = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs|node #\s*(\d+) \(\s*(\w+)\):')
ATTN_MARK = {'SOFT_MAX', 'ROPE', 'CONT'}
DELTA_MARK = {'GATED_DELT', 'CONCAT', 'SSM_CONV', 'SOFTPLUS'}


def parse_sched(path):
    text = open(path, encoding='utf-8', errors='replace').read()
    graphs = []
    cur = None
    for m in TOKEN_RE.finditer(text):
        if m.group(1) is not None:
            if m.group(1) == '0':
                cur = []
                graphs.append(cur)
            if cur is None:
                continue
            cur.append({'backend': m.group(2), 'ops': []})
        elif cur:
            cur[-1]['ops'].append(m.group(5))
    return graphs


def load_profile(path):
    rows = []
    with open(path, encoding='utf-8', errors='replace') as f:
        r = csv.reader(f)
        header = next(r, None)
        for parts in r:
            if len(parts) != 7:
                continue
            try:
                rows.append((parts[0], parts[1], float(parts[2]), float(parts[3]),
                             int(float(parts[4])), int(float(parts[5])), int(float(parts[6]))))
            except ValueError:
                continue
    return rows


def tag_layers(splits):
    """-> per-split family name ('head', 'attention', 'delta')."""
    fam = []
    cur = 'head'
    for s in splits:
        if s['backend'] == 'CPU' and s['ops']:
            ops = set(s['ops'])
            if ops & ATTN_MARK:
                cur = 'attention'
            elif ops & DELTA_MARK:
                cur = 'delta'
        fam.append(cur)
    return fam


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    sched_path, prof_path = argv[1], argv[2]
    n_graphs = 400
    verbose = '--verbose' in argv
    if '--graphs' in argv:
        n_graphs = int(argv[argv.index('--graphs') + 1])

    splits = parse_sched(sched_path)[-1]
    gaudi = [s for s in splits if s['backend'] == 'GAUDI']
    fam = tag_layers(splits)

    rows = load_profile(prof_path)
    graphs = [r for r in rows if r[0] == 'graph'][-n_graphs:]
    passes = [r for r in rows if r[0] == 'pass']

    if not graphs or not gaudi:
        print('empty graph or dump — was GGML_GAUDI_PROFILING=on and -v set?')
        return 1

    # alignment by op count
    best = None
    for off in range(0, 4):
        n = min(len(graphs), len(gaudi) - off)
        ok = sum(1 for i in range(n) if graphs[i][4] == len(gaudi[i + off]['ops']))
        if best is None or ok > best[1]:
            best = (off, ok, n)
    off, ok, n = best
    print(f'sched {sched_path}: {len(splits)} splits, {len(gaudi)} GAUDI')
    print(f'profile {prof_path}: {len(graphs)} graphs')
    print(f'alignment: offset {off}, op-count match {ok}/{n}')

    # device time per graph: the pass that STARTS inside it (one pass per
    # graph_compute; a deferred pass can retire after the graph span)
    dev = []
    for g in graphs:
        g0, g1 = g[2], g[2] + g[3]
        d = sum(p[3] for p in passes if g0 <= p[2] <= g1)
        dev.append(d)

    g0 = graphs[0][2]
    g1 = graphs[-1][2] + graphs[-1][3]
    window = g1 - g0
    total_dev = sum(dev)

    # the ggml_prof.py split, for a consistent host-only number: union of graph
    # spans, then device execution that outlives them (S20's deferred wait)
    def union_len(iv):
        out = []
        for a, b in sorted(iv):
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return sum(b - a for a, b in out)

    def clip(iv):
        return [(max(a, g0), min(b, g1)) for a, b in iv if min(b, g1) > max(a, g0)]

    graph_union = union_len(clip([(g[2], g[2] + g[3]) for g in graphs]))
    pass_union = union_len(clip([(p[2], p[2] + p[3]) for p in passes]))
    pass_outside = union_len(clip([(g[2], g[2] + g[3]) for g in graphs] +
                                  [(p[2], p[2] + p[3]) for p in passes])) - graph_union
    host_only = window - graph_union - pass_outside

    # per family, device us and split count
    fam_dev = collections.defaultdict(float)
    fam_n = collections.Counter()
    op_dev = collections.defaultdict(float)
    op_n = collections.Counter()
    for i, d in enumerate(dev):
        idx = i + off
        s = gaudi[idx]
        f = fam[idx]
        fam_dev[f] += d
        fam_n[f] += 1
        inner = max(1, len(s['ops']))
        for op in s['ops']:
            op_dev[op] += d / inner
            op_n[op] += 1

    # host gaps: between two graph spans sits one CPU split, but S20 leaves the
    # previous pass in flight, so a gap also contains deferred DEVICE time.
    # Subtract the pass-covered part; the remainder is host-only work, charged
    # to the CPU split's family.
    gaps = []
    for i in range(len(graphs) - 1):
        a = graphs[i][2] + graphs[i][3]
        b = graphs[i + 1][2]
        if b <= a:
            gaps.append(0.0)
            continue
        covered = 0.0
        for p in passes:
            p0, p1 = p[2], p[2] + p[3]
            covered += max(0.0, min(b, p1) - max(a, p0))
        gaps.append(max(0.0, (b - a) - covered))
    fam_gap = collections.defaultdict(float)
    for i, gap in enumerate(gaps):
        idx = i + off + 1                      # the CPU split between two graphs
        if idx < len(fam):
            fam_gap[fam[idx]] += gap

    print()
    print(f't_token window {window/1e3:9.2f} ms  '
          f'({len(graphs)} graph_compute = {len(graphs)} GAUDI splits)')
    print(f'device busy    {total_dev/1e3:9.2f} ms  {100*total_dev/window:5.1f} %   '
          f'(pass spans, = ggml_prof.py device busy)')
    print(f'host-only wall {host_only/1e3:9.2f} ms  {100*host_only/window:5.1f} %   '
          f'(window - graph spans - deferred device)')
    print(f'not device     {(window-total_dev)/1e3:9.2f} ms  {100*(window-total_dev)/window:5.1f} %   '
          f'(window - device busy; includes host work overlapped with deferred passes)')
    print()
    print(f'{"family":10} {"splits":>6} {"device ms":>11} {"host ms":>9} '
          f'{"total ms":>9} {"% token":>8} {"% device":>9}')
    for f in ('delta', 'attention', 'head'):
        if fam_n[f]:
            tot = fam_dev[f] + fam_gap[f]
            print(f'{f:10} {fam_n[f]:6d} {fam_dev[f]/1e3:11.2f} {fam_gap[f]/1e3:9.2f} '
                  f'{tot/1e3:9.2f} {100*tot/window:7.1f}% {100*fam_dev[f]/total_dev:8.1f}%')
    print()
    print(f'{"device op":16} {"splits":>6} {"device ms":>11} {"% token":>8}')
    for op, us in sorted(op_dev.items(), key=lambda kv: -kv[1]):
        print(f'{op:16} {op_n[op]:6d} {us/1e3:11.2f} {100*us/window:7.1f}%')
    print()
    if verbose:
        print('per-graph (index, family, ops, device us):')
        for i, d in enumerate(dev):
            idx = i + off
            print(f'  {i:3d} {fam[idx]:9} {d:8.1f}  {"+".join(gaudi[idx]["ops"])}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
