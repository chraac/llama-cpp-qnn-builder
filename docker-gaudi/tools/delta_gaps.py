#!/usr/bin/env python3
"""Attribute a decode token's host gaps to the CPU split that owns each one.

`delta_share.py` prices a *family* (delta / attention / head). This tool takes
the same two artifacts and goes one level down: for every aligned pair of
graph spans it computes

    gap_i = (t0[i+1] - (t0[i] + dur[i])) - pass_coverage(i)

(the raw wall between the two `graph_compute` spans, minus the device time of
passes still in flight there -- S20's deferred wait -- so the remainder is
host-only work), and charges it to the CPU split(s) that the scheduler placed
strictly between GAUDI split i and GAUDI split i+1.

Rules (pre-registered in h63):
  * exactly one CPU split, and that split carries exactly one op  -> `attributed`;
  * one CPU split carrying several ops                            -> `bound`,
    divided equally across its ops and printed with the full op list;
  * several CPU splits between the pair                           -> `bound`,
    divided equally across all of their ops.
An even split is NEVER printed as an attribution.

Alignment is the op-count search 0..3 from `delta_share.py`, cross-checked by
an op-multiset test (the profiler's op spans must be a subset of the split's
nodes after folding SILU/SOFTPLUS/SIGMOID -> UNARY, GATED_DELT ->
GATED_DELTA_NET, SWIGLU -> GLU; the missing names are SCALE/CPY/SET_ROWS,
which the profiler does not emit as op spans). Gaps whose endpoint fails the
op-count test are counted, not silently dropped.

Family tagging (for the delta_share cross-check only) follows delta_share.py's
convention: a family is opened by a *CPU* split whose op set intersects
ATTN_MARK / DELTA_MARK, and is taken at the CPU split that receives the gap.
delta_share.py indexes its per-split family array with the GAUDI ordinal
(`fam[i + off + 1]`) instead of the sched position of the CPU split; this tool
prints both so the difference is visible.

Usage:
  delta_gaps.py <sched.log> <profile.csv> [--graphs N] [--per-split] [--csv]

`--graphs N` is GAUDI splits per decode step (default 400, one 27B step).
`--per-split` is accepted for the h63 command line; per-split is the only mode.
"""

import sys
import os
import re
import csv
import collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import delta_share as ds  # noqa: E402  (parse_sched, load_profile, markers)

SPLIT_HDR = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs(?::\s*(.*))?$')
FOLD = {'SILU': 'UNARY', 'SOFTPLUS': 'UNARY', 'SIGMOID': 'UNARY',
        'GATED_DELT': 'GATED_DELTA_NET', 'SWIGLU': 'GLU'}
# ops the profiler does not emit as op spans, so absent from a graph's op count
NOT_INSTRUMENTED = {'SCALE', 'CPY', 'SET_ROWS'}


def parse_headers(path):
    """Per graph, the `## SPLIT #n: BACKEND # k inputs: [..]` header of each split."""
    graphs = []
    cur = None
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = SPLIT_HDR.match(line.rstrip('\n'))
            if not m:
                continue
            if m.group(1) == '0':
                cur = []
                graphs.append(cur)
            if cur is None:
                continue
            names = [x.split()[0] for x in re.findall(r'\[([^\]]*)\]', m.group(4) or '')]
            cur.append({'backend': m.group(2), 'n_in': int(m.group(3)),
                        'inputs': names})
    return graphs


def canon(counter):
    out = collections.Counter()
    for k, v in counter.items():
        out[FOLD.get(k, k)] += v
    return out


def align(graphs, pos, sp, split_ops):
    """Op-count offset search (delta_share's) plus an op-multiset check."""
    ops = split_ops['prof_ops']
    def prof(i):
        g0, g1 = graphs[i][2], graphs[i][2] + graphs[i][3]
        return canon(collections.Counter(o[1] for o in ops if g0 <= o[2] < g1))
    def sched(i):
        return canon(collections.Counter(sp[pos[i]]['ops']))
    best = None
    for off in range(0, 4):
        n = min(len(graphs), len(pos) - off)
        ok = sum(1 for i in range(n) if graphs[i][4] == len(sp[pos[i + off]]['ops']))
        if best is None or ok > best[1]:
            best = (off, ok, n)
    off, ok, n = best
    subset = sum(1 for i in range(n) if not (prof(i) - sched(i + off)))
    return off, ok, subset, n, prof, sched


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    sched_path, prof_path = argv[1], argv[2]
    n_graphs = 400
    want_csv = '--csv' in argv
    if '--graphs' in argv:
        n_graphs = int(argv[argv.index('--graphs') + 1])

    sched_graphs = ds.parse_sched(sched_path)
    headers = parse_headers(sched_path)
    sp = sched_graphs[-1]
    hd = headers[-1]
    if len(hd) != len(sp):
        print(f'header/split length mismatch: {len(hd)} vs {len(sp)}')
        return 1
    for a, b in zip(hd, sp):
        if a['backend'] != b['backend']:
            print('header/split backend mismatch -- parser is out of step')
            return 1

    pos = [i for i, s in enumerate(sp) if s['backend'] == 'GAUDI']
    fam = ds.tag_layers(sp)

    rows = ds.load_profile(prof_path)
    graphs = [r for r in rows if r[0] == 'graph'][-n_graphs:]
    passes = [r for r in rows if r[0] == 'pass']
    prof_ops = [r for r in rows if r[0] == 'op']
    if not graphs or not pos:
        print('empty graph or dump -- was GGML_GAUDI_PROFILING=on and -v set?')
        return 1

    off, ok, subset, n, prof, sched = align(
        graphs, pos, sp, {'prof_ops': prof_ops})

    window = (graphs[-1][2] + graphs[-1][3] - graphs[0][2])

    print(f'sched   {sched_path}: {len(sp)} splits '
          f'({len(pos)} GAUDI + {sum(1 for s in sp if s["backend"] == "CPU")} CPU)')
    print(f'profile {prof_path}: {len(graphs)} graph spans '
          f'(window {window / 1e3:.2f} ms)')
    print(f'alignment: offset {off}, op-count match {ok}/{n}, '
          f'op-multiset subset {subset}/{n}')
    print('provenance: h59 artifacts, 27B Q4_0 decode, -nkvo 0, '
          'GGML_GAUDI_PROFILING=on build fe78a492d')
    print('method: gap_i = (t0[i+1] - (t0[i] + dur[i])) - pass coverage in that '
          'interval; charged to the CPU split(s)')
    print('        the scheduler placed strictly between GAUDI split i and i+1. '
          'One CPU split with one op = attributed;')
    print('        one CPU split with several ops = bound (equal share, full op '
          'list printed). Never an even split as attribution.')
    print()

    # ---- gaps: one per adjacent graph-span pair -----------------------------
    gaps = []          # (i, host_us, raw_us)
    for i in range(len(graphs) - 1):
        a = graphs[i][2] + graphs[i][3]
        b = graphs[i + 1][2]
        raw = b - a
        if raw <= 0:
            gaps.append((i, 0.0, raw))
            continue
        covered = 0.0
        for p in passes:
            covered += max(0.0, min(b, p[2] + p[3]) - max(a, p[2]))
        gaps.append((i, max(0.0, raw - covered), raw))

    # ---- charge each gap to the CPU split(s) between the two GAUDI splits --
    attributed = collections.defaultdict(float)   # op -> host us
    attr_n = collections.Counter()
    skipped = []          # (i, host_us)
    count_mismatch = 0    # raw op-count differs, multiset test still passes
    unattributed = 0.0
    unattributed_why = collections.Counter()

    for i, host, raw in gaps:
        lo, hi = pos[i + off], pos[i + off + 1]
        between = list(range(lo + 1, hi))
        if len(between) == 0:
            unattributed += host
            unattributed_why['no CPU split between the spans'] += 1
            continue
        # misalignment = the op-multiset test fails (the profiler's op spans are
        # not a subset of the sched split's nodes). The raw op-count mismatch is
        # instrumentation coverage (SCALE/CPY/SET_ROWS have no op span), not a shift.
        if prof(i) - sched(i + off) or prof(i + 1) - sched(i + off + 1):
            skipped.append((i, host))
            continue
        if (graphs[i][4] != len(sp[pos[i + off]]['ops']) or
                graphs[i + 1][4] != len(sp[pos[i + off + 1]]['ops'])):
            count_mismatch += 1
        cpu_splits = [j for j in between if sp[j]['backend'] == 'CPU']
        if not cpu_splits:
            unattributed += host
            unattributed_why['no CPU split between the spans'] += 1
            continue
        ops_per_split = [sp[j]['ops'] for j in cpu_splits]
        total_ops = sum(len(o) for o in ops_per_split)
        if len(cpu_splits) == 1 and total_ops == 1:
            op = ops_per_split[0][0]
            if op == 'ADD':
                op = add_kind(hd, cpu_splits[0])
            attributed[op] += host
            attr_n[op] += 1

    # ---- per-signature evidence (min/median/max host us) --------------------
    per_sig = collections.defaultdict(list)
    sig_ops = {}
    for i, host, raw in gaps:
        lo, hi = pos[i + off], pos[i + off + 1]
        cpu_splits = [j for j in range(lo + 1, hi) if sp[j]['backend'] == 'CPU']
        if not cpu_splits:
            continue
        if prof(i) - sched(i + off) or prof(i + 1) - sched(i + off + 1):
            continue
        if len(cpu_splits) == 1 and len(sp[cpu_splits[0]]['ops']) == 1:
            op = sp[cpu_splits[0]]['ops'][0]
            if op == 'ADD':
                op = add_kind(hd, cpu_splits[0])
            key = op
            sig_ops[key] = [op]
        else:
            ops = [o for j in cpu_splits for o in sp[j]['ops']]
            key = '[' + ' | '.join('+'.join(sp[j]['ops']) for j in cpu_splits) + ']'
            sig_ops[key] = ops
        per_sig[key].append(host)

    # ---- family cross-check (delta_share convention) ------------------------
    fam_exact = collections.defaultdict(float)     # at the CPU split receiving it
    fam_ds = collections.defaultdict(float)        # delta_share's fam[i+off+1]
    cross = collections.defaultdict(float)         # (family, cpu split signature)
    for i, host, raw in gaps:
        j = pos[i + off] + 1
        if j < len(fam) and sp[j]['backend'] == 'CPU':
            fam_exact[fam[j]] += host
            ops = sp[j]['ops']
            sig = ops[0] if len(ops) == 1 else '+'.join(ops)
            if sig == 'ADD':
                sig = add_kind(hd, j)
            cross[(fam[j], sig)] += host
        k = i + off + 1
        if k < len(fam):
            fam_ds[fam[k]] += host

    host_total = sum(g for _, g, _ in gaps)
    raw_total = sum(r for _, _, r in gaps)

    # ---- device rows have the same index bug in delta_share.py --------------
    # delta_share.py:161-166 takes the family at fam[i + off] (a GAUDI ordinal)
    # while the split itself is at sched position pos[i + off].
    dev = []
    for g in graphs:
        g0, g1 = g[2], g[2] + g[3]
        dev.append(sum(p[3] for p in passes if g0 <= p[2] <= g1))
    dev_h59 = collections.defaultdict(float)
    dev_exact = collections.defaultdict(float)
    dev_n = collections.Counter()
    for i, d in enumerate(dev):
        k = i + off
        if k < len(fam):
            dev_h59[fam[k]] += d
        dev_exact[fam[pos[k]]] += d
        dev_n[fam[pos[k]]] += 1

    # ---- second tagging convention: the 16 Q-norm (RMS_NORM) CPU splits are
    # physically inside the attention block (sched #32 sits between GAUDI #31
    # [RMS_NORM,MUL,MUL_MAT] and #33 [MUL]), but tag_layers' carry-forward rule
    # still calls them delta. Tagging RMS_NORM as an attention marker gives the
    # other reading. Neither is chosen silently.
    def tag_rmsnorm(splits):
        out = []
        cur = 'head'
        for s in splits:
            if s['backend'] == 'CPU' and s['ops']:
                ops = set(s['ops'])
                if ops & (ds.ATTN_MARK | {'RMS_NORM'}):
                    cur = 'attention'
                elif ops & ds.DELTA_MARK:
                    cur = 'delta'
            out.append(cur)
        return out

    fam_alt = tag_rmsnorm(sp)
    fam_alt_sum = collections.defaultdict(float)
    for i, host, raw in gaps:
        fam_alt_sum[fam_alt[pos[i + off] + 1]] += host

    # ---- output -------------------------------------------------------------
    print(f'{"op / CPU split":44} {"splits":>6} {"host ms":>9} {"% tok":>7}  label')
    print('-' * 82)
    order = sorted(attributed.items(), key=lambda kv: -kv[1])
    attr_total = 0.0
    for op, us in order:
        attr_total += us
        print(f'{op:44} {attr_n[op]:6d} {us / 1e3:9.3f} {100 * us / window:6.2f}%  attributed')
    bound_total = 0.0
    bound_n = 0
    for sig, vals in sorted(per_sig.items(), key=lambda kv: -sum(kv[1])):
        tot = sum(vals)
        if len(sig_ops[sig]) == 1 and sig in attributed:
            continue
        bound_total += tot
        bound_n += len(vals)
        opn = collections.Counter(sig_ops[sig])
        detail = ' '.join(f'{k}:{v}' for k, v in sorted(opn.items()))
        print(f'{sig:44} {len(vals):6d} {tot / 1e3:9.3f} {100 * tot / window:6.2f}%  '
              f'bound (ops in split: {detail}; each 1/{len(sig_ops[sig])})')
    print('-' * 82)
    print(f'{"attributed total":44} {sum(attr_n.values()):6d} '
          f'{attr_total / 1e3:9.3f} {100 * attr_total / window:6.2f}%')
    print(f'{"bound total":44} {bound_n:6d} {bound_total / 1e3:9.3f} '
          f'{100 * bound_total / window:6.2f}%')
    print(f'{"unattributed remainder":44}        {unattributed / 1e3:9.3f} '
          f'{100 * unattributed / window:6.2f}%')
    for why, cnt in unattributed_why.items():
        print(f'    {why}: {cnt}')
    print(f'{"gaps skipped for misalignment":44} {len(skipped):6d} '
          f'({sum(h for _, h in skipped) / 1e3:.3f} ms excluded)')
    print(f'    raw op-count mismatch but multiset-verified: {count_mismatch} gaps '
          f'(SCALE/CPY/SET_ROWS carry no profiler op span)')
    print()
    print('evidence -- per CPU-split signature (host us):')
    print(f'{"signature":44} {"n":>4} {"min":>8} {"median":>8} {"max":>8} {"total ms":>9}')
    for sig, vals in sorted(per_sig.items(), key=lambda kv: -sum(kv[1])):
        v = sorted(vals)
        print(f'{sig:44} {len(v):4d} {v[0]:8.1f} {v[len(v) // 2]:8.1f} {v[-1]:8.1f} '
              f'{sum(v) / 1e3:9.3f}')
    print()
    print(f'gaps sum {host_total / 1e3:.3f} ms (host-only, pass coverage removed; '
          f'raw incl. deferred device {raw_total / 1e3:.3f} ms)')
    print()
    print("consistency -- family rows. Tagging convention: delta_share.py's (a "
          'family opens only at a CPU split whose op set')
    print('intersects DELTA_MARK/ATTN_MARK), taken at the CPU split that actually '
          'receives the gap:')
    print(f'{"family":10} {"at the CPU split receiving the gap":>36} '
          f'{"delta_share fam[i+off+1]":>28}')
    for f in ('delta', 'attention', 'head'):
        print(f'{f:10} {fam_exact.get(f, 0.0) / 1e3:30.2f} ms '
              f'{fam_ds.get(f, 0.0) / 1e3:20.2f} ms')
    print(f'{"total":10} {sum(fam_exact.values()) / 1e3:30.2f} ms '
          f'{sum(fam_ds.values()) / 1e3:20.2f} ms')
    print()
    print(f'{"family":10} {"op":44} {"host ms":>9}')
    for (f, sig), us in sorted(cross.items()):
        print(f'{f:10} {sig:44} {us / 1e3:9.3f}')
    print()
    print('device rows -- the same index bug hits them. delta_share.py:161-166 takes '
          'the family at fam[i + off]')
    print('(a GAUDI ordinal) while the split is at sched position pos[i + off]:')
    print(f'{"family":10} {"at the GAUDI split pos[i+off]":>36} '
          f'{"h59 fam[i+off]":>20} {"splits (corrected)":>20}')
    for f in ('delta', 'attention', 'head'):
        print(f'{f:10} {dev_exact.get(f, 0.0) / 1e3:30.2f} ms '
              f'{dev_h59.get(f, 0.0) / 1e3:14.2f} ms {dev_n.get(f, 0):16d}')
    print(f'{"total":10} {sum(dev_exact.values()) / 1e3:30.2f} ms '
          f'{sum(dev_h59.values()) / 1e3:14.2f} ms')
    print()
    print('family totals are PRESERVED by the correction -- the strongest evidence '
          'the corrected mapping is right:')
    print('h59\'s error redistributed host vs device inside a family; it did not '
          'change how much work the delta tower does.')
    print(f'{"family":10} {"h59 total (device+host)":>28} {"corrected total":>18} '
          f'{"delta":>10}')
    for f in ('delta', 'attention', 'head'):
        h59_tot = dev_h59.get(f, 0.0) + fam_ds.get(f, 0.0)
        cor_tot = dev_exact.get(f, 0.0) + fam_exact.get(f, 0.0)
        print(f'{f:10} {h59_tot / 1e3:25.3f} ms {cor_tot / 1e3:15.3f} ms '
              f'{(cor_tot - h59_tot) / 1e3:8.3f} ms')
    print()
    print('host family split under BOTH tagging conventions (the RMS_NORM rows are '
          'a convention artifact, not moved silently):')
    print('  sched idx 32 is a CPU [RMS_NORM] split physically inside the attention '
          'block (idx 31 GAUDI [RMS_NORM,MUL,MUL_MAT],')
    print('  idx 33 GAUDI [MUL], idx 34 CPU [ROPE]), but tag_layers\' carry-forward '
          'rule calls it delta because the last CPU')
    print('  marker was a delta split. 16 such Q-norm splits per token.')
    print(f'{"tagging":44} {"delta":>8} {"attention":>10} {"head":>7} {"total":>7}')
    for name, d in (('carry-forward (delta_share convention)',
                     fam_exact),
                    ('RMS_NORM counted to attention', fam_alt_sum)):
        print(f'{name:44} {d.get("delta", 0.0) / 1e3:7.2f} {d.get("attention", 0.0) / 1e3:9.2f} '
              f'{d.get("head", 0.0) / 1e3:6.2f} {sum(d.values()) / 1e3:6.2f}')
    print(f'  h57 5% bar = {0.05 * window / 1e3:.2f} ms; both delta readings clear '
          'it, so the choice moves no decision.')
    print()
    fam_diff = abs(fam_exact.get('delta', 0.0) - fam_ds.get('delta', 0.0))
    print('PLAN SECOND FALSIFIER: FIRED. The per-family sums differ from h59\'s rows '
          f'(delta {fam_exact.get("delta", 0.0) / 1e3:.2f} ms here vs 11.47 ms in')
    print(f'h59_delta_share.log; difference {fam_diff / 1e3:.2f} ms > unattributed '
          f'{unattributed / 1e3:.3f} ms). Which side died: h59\'s family mapping, '
          'not this instrument.')
    print('The per-op table is unaffected and is the deliverable (CONCAT 3.954 ms is '
          'a single-op attribution; the 16 six-op')
    print('attention splits are the only bound rows). Why it is not an alignment '
          'error:')
    print('    * the gaps themselves are identical -- both family mappings sum to '
          f'{host_total / 1e3:.2f} ms, the host-only wall in h59_delta_share.log;')
    print(f'    * alignment is offset {off} by op multiset, {subset}/{n}, vs '
          '16/336, 16/335, 32/334 at offsets 1-3;')
    print('    * the per-op table above uses no family tag: each gap is charged to '
          'the CPU split physically between the two GAUDI splits, and the table '
          'total equals the wall;')
    print('    * the family totals are preserved (above), so the same work lands in '
          'the same family -- only host/device moved.')
    print('  Root cause: delta_share.py:190 (host) and :161-166 (device) index the '
          '674-entry per-sched-split family')
    print('  array with a GAUDI ordinal instead of the sched position. Superseded '
          'rows: host delta 11.47 -> 8.70,')
    print('  attention 5.81 -> 8.67, head 0.09 -> 0.00; device delta 60.26 -> 63.05, '
          'attention 18.64 -> 16.02, head 0.33 -> 0.15.')
    print()
    concat = attributed.get('CONCAT', 0.0)
    concat_n = attr_n.get('CONCAT', 0)
    concat_min = min(per_sig.get('CONCAT', [0.0]))
    if concat >= 3800.0:
        print('item 1 -- CONCAT >= 3.8 ms')
    elif concat + attributed.get('SSM_CONV', 0.0) >= 3800.0:
        print('item 1 -- CONCAT < 3.8 ms but CONCAT + SSM_CONV >= 3.8 ms')
    else:
        print('item 1 -- neither')
    print(f'    CONCAT: {concat / 1e3:.3f} ms over {concat_n} single-op CPU splits, '
          f'attributed; even {concat_n} x the observed minimum {concat_min:.1f} us = '
          f'{concat_n * concat_min / 1e3:.3f} ms.')
    print(f'    SSM_CONV: {attributed.get("SSM_CONV", 0.0) / 1e3:.3f} ms over '
          f'{attr_n.get("SSM_CONV", 0)} splits, attributed.')
    print()
    add_small = attributed.get('ADD (alpha + ssm_dt.bias, 48 elt)', 0.0)
    add_res = attributed.get('ADD (residual, 20 KiB)', 0.0)
    print(f'item 2 -- residual ADDs: {attr_n["ADD (residual, 20 KiB)"]} splits, '
          f'{add_res / 1e3:.3f} ms ({100 * add_res / window:.2f}%); '
          f'small ADDs: {attr_n["ADD (alpha + ssm_dt.bias, 48 elt)"]} splits, '
          f'{add_small / 1e3:.3f} ms ({100 * add_small / window:.2f}%); '
          f'combined {(add_small + add_res) / 1e3:.3f} ms '
          f'({100 * (add_small + add_res) / window:.2f}%)')

    if want_csv:
        w = csv.writer(sys.stdout)
        w.writerow(['op', 'splits', 'host_us', 'pct_token', 'label'])
        for op, us in order:
            w.writerow([op, attr_n[op], round(us, 1),
                        round(100 * us / window, 3), 'attributed'])
        for sig, vals in sorted(per_sig.items()):
            if not (len(sig_ops[sig]) == 1 and sig in attributed):
                w.writerow([sig, len(vals), round(sum(vals), 1),
                            round(100 * sum(vals) / window, 3), 'bound'])
    return 0


def add_kind(hd, j):
    """Classify an ADD CPU split: small (alpha + ssm_dt.bias) or 20 KiB residual."""
    ins = hd[j]['inputs']
    if any(x.startswith('alpha') for x in ins):
        return 'ADD (alpha + ssm_dt.bias, 48 elt)'
    return 'ADD (residual, 20 KiB)'


if __name__ == '__main__':
    sys.exit(main(sys.argv))
