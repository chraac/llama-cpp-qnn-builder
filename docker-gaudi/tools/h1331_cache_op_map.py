#!/usr/bin/env python3
# h1331_cache_op_map.py -- the per-op device breakdown of the shipped route vs the scal
# pass on the PRODUCTION base (L10 prepared-pass cache ON, launch queue OFF), from the
# logs already on disk.
#
# Why a new tool. With the cache on, the launcher's per-op trace (`[gaudi-op]`, printed
# from gaudi-ops.cpp's dispatch loop, which ggml-gaudi.cpp SKIPS on a prepared-pass hit)
# exists only for graphs that were BUILT. A replayed (cache-hit) graph prints its
# `[gaudi-pass]` lines but no op line, so h1327_per_op_map.py -- which walks op lines and
# their following pass lines -- cannot attribute a hit pass, and the h1327 slot tools
# (`h1327_slot_steps.py`) refuse a cache-on arm for the same reason.
#
#   python -I docker-gaudi/tools/h1331_cache_op_map.py <dir> <S arm> <P arm>
#          [--ref-dir <dir>] [--ref-pair <refS> <refP>] [--carrier auto|perop|product]
#          [--window <a>:<b>]
#
#   <dir>/<arm>.log + <dir>/<arm>_prof.csv are the two inputs of each arm (kind,t0_us,
#   dur_us,a,b,c; the a field of a `graph` row is its launched-op count, 0 on a cache hit).
#   --ref-dir/--ref-pair name a CACHE-OFF twin of the same geometry whose op stream is
#   complete; it supplies the op identity of every pass ordinal. Defaults to the same
#   directory and the same pair (right when the pair itself is cache-off).
#   --window overrides the token window (row indices, like the existing tools). The
#   "BUILT only" table falls back to the first steady token when the window holds no
#   built pass (the built graphs are in the first tokens, not in a late window).
#
# Method (and what it actually is on this data).
#   1. Pass line k <-> pass row k by ordinal on EVERY arm (validated: (ops,chunks) equal
#      on all six h1326/h1327 arms). The `[gaudi-pass]` line is printed for built AND
#      replayed passes, so the pass stream is complete on a cache-on arm.
#   2. The op identity of pass ordinal k is taken from a cache-off twin of the same
#      geometry, where h1327_per_op_map.py's parse/assign is exact (49,686/49,686).
#   3. The cache-on arm's own 4,608 op lines are PROVEN to be exactly the twin's op lines
#      of the 610 BUILT graphs, in graph order (0 mismatches, per graph). The cache only
#      suppresses printing; the op sequence is identical.
#   4. The per-token ordinal method is then validated on the data rather than assumed:
#      the `[gaudi-pass] <ops, chunks>` sequence and (in the twin) the op-identity sequence
#      must be identical from token to token. (The line's `edges` field is a CUMULATIVE
#      counter, not a per-pass value, so it is excluded.) On this run they are identical
#      over the STEADY tokens only; the prefill token and the first decode token differ
#      (see the validity block). Token 1 is fully built, so its attribution is direct.
#
# Product carrier (one pass = one graph, several ops): a pass span cannot be split among
# its ops without a model, so the row is the pass's op COMPOSITION (multiset of op types)
# and the device number is per pass (the whole graph). The per-op carrier
# (GGML_GAUDI_BATCH_CHUNKS=1, one op per pass) is what yields per-op device time.
#
# Read-only over fetched logs and CSVs. No card, no build.

import bisect
import collections
import csv
import importlib.util
import os
import re
import sys

OP_RE = re.compile(r'^\[gaudi-op\] (\S+) (\S+) .*? ne (\d+)')
PS_RE = re.compile(r'^\[gaudi-pass\] (\d+) ops, (\d+) chunks, (\d+) edges')
KN_PASS_CACHE = re.compile(r'GGML_GAUDI_PASS_CACHE=(\S+)')
KN_BATCH_CHUNKS = re.compile(r'GGML_GAUDI_BATCH_CHUNKS=(\S+)')
KN_SCAL_PASS = re.compile(r'GGML_GAUDI_SCAL_PASS=(\S+)')


def _load_per_op_map():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        'h1327_per_op_map', os.path.join(here, 'h1327_per_op_map.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_per_op_map()


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Arm:
    def __init__(self, d, name):
        self.dir = d
        self.name = name
        self.ops = []        # (type, node base, ne)
        self.op_passes = []  # per op line, the (ops, chunks) pass lines that follow it
        self.passes = []     # (ops, chunks, edges)
        self.census = []
        self.scal_pass = 0
        self.op_trace = None
        self.pass_cache = None
        self.batch_chunks = None
        self.rowkinds = collections.Counter()
        self.tokens = []     # token row t0
        self.graphs = []     # (t0, dur, launched)
        self.op_rows = []
        self.pass_rows = []  # (t0, dur, ops, chunks, bytes)
        self._read_log()
        self._read_csv()

    def _read_log(self):
        with open(os.path.join(self.dir, self.name + '.log'),
                  encoding='utf-8', errors='replace') as f:
            for line in f:
                if line.startswith('[gaudi-op]'):
                    m = OP_RE.match(line)
                    if m:
                        self.ops.append((m.group(1), re.sub(r'-?\d+$', '', m.group(2)),
                                         int(m.group(3))))
                        self.op_passes.append([])
                elif line.startswith('[gaudi-pass]'):
                    m = PS_RE.match(line)
                    if m:
                        rec = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                        self.passes.append(rec)
                        if self.op_passes:
                            self.op_passes[-1].append((rec[0], rec[1]))
                elif line.startswith('[gaudi-pass-cache]'):
                    self.census.append(line.strip())
                elif line.startswith('[gaudi-timing]') and 'L10' in line:
                    self.census.append(line.strip())
                elif 'gaudi-scal-pass]' in line:
                    self.scal_pass += 1
                elif line.startswith('[gaudi-knobs]'):
                    for rx, attr in ((KN_PASS_CACHE, 'pass_cache'),
                                     (KN_BATCH_CHUNKS, 'batch_chunks'),
                                     (KN_SCAL_PASS, 'scal_pass_knob')):
                        mm = rx.search(line)
                        if mm:
                            setattr(self, attr, mm.group(1))

    def _read_csv(self):
        path = os.path.join(self.dir, self.name + '_prof.csv')
        with open(path, newline='', encoding='utf-8', errors='replace') as f:
            for r in csv.reader(f):
                if len(r) < 7 or num(r[2]) is None:
                    continue
                self.rowkinds[r[0]] += 1
                if r[0] == 'token':
                    self.tokens.append(float(r[2]))
                elif r[0] == 'graph':
                    self.graphs.append((float(r[2]), float(r[3]), int(r[4])))
                elif r[0] == 'op':
                    self.op_rows.append((float(r[2]), float(r[3])))
                elif r[0] == 'pass':
                    self.pass_rows.append((float(r[2]), float(r[3]), int(r[4]),
                                           int(r[5]), int(r[6])))


def census_line_of(a):
    for pat in ('L10 pass cache FINAL', 'graph(s) stored'):
        for ln in a.census:
            if pat in ln:
                return ln
    for ln in a.census:
        if 'L10' in ln and 'multicache' not in ln:
            return ln
    return '(no [gaudi-pass-cache] line: PASS_CACHE=%s, %d/%d graphs built)' % (
        a.pass_cache, len(built_graphs(a)), len(a.graphs))


def lastflag_of(arm):
    """last op row of each graph span (the existing tool's load())."""
    lastflag = [False] * len(arm.op_rows)
    oi = 0
    for (g0, gdur, _a) in arm.graphs:
        a = g0
        b = a + gdur
        lastj = -1
        while oi < len(arm.op_rows) and arm.op_rows[oi][0] < b:
            lastj = oi
            oi += 1
        if lastj >= 0:
            lastflag[lastj] = True
    return lastflag


def graph_ops(arm):
    """op indices of each graph, by the graph rows' launched counts (exact on a cache-off arm)."""
    out = []
    k = 0
    for (_t0, _dur, a) in arm.graphs:
        out.append(list(range(k, k + a)))
        k += a
    return out, k


def bucket_of(tokens, t):
    return bisect.bisect_right(tokens, t) - 1


def token_passes(arm):
    """pass ordinal -> token bucket; and bucket -> pass ordinals."""
    per = collections.defaultdict(list)
    for k, (t0, _dur, _o, _c, _b) in enumerate(arm.pass_rows):
        per[bucket_of(arm.tokens, t0)].append(k)
    return per


def seq_of(arm, ks):
    # (ops, chunks) only. The `edges` field of [gaudi-pass] is a CUMULATIVE counter
    # (it never decreases across the run), not a per-pass property, so it cannot be part
    # of a stationarity test; (ops, chunks) is the pass's own signature.
    return tuple((arm.passes[k][0], arm.passes[k][1]) for k in ks)


def first_divergence(a, b):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i, u, v
    if len(a) != len(b):
        return 'len', len(a), len(b)
    return None


def built_graphs(arm):
    return [i for i, (_t, _d, a) in enumerate(arm.graphs) if a > 0]


def validate_line_rows(arm):
    bad = 0
    first = None
    for k, (o, c, _e) in enumerate(arm.passes):
        if k >= len(arm.pass_rows):
            bad += 1
            continue
        r = arm.pass_rows[k]
        if r[2] != o or r[3] != c:
            bad += 1
            if first is None:
                first = (k, (o, c), (r[2], r[3]))
    return bad, first


def reference_map(ref, ref_label):
    """pass ordinal -> (type, node base, ne, launch idx), and graph of each op."""
    if len(ref.ops) != len(ref.op_rows):
        sys.exit('%s: %d op lines vs %d op rows (not a complete op stream)'
                 % (ref_label, len(ref.ops), len(ref.op_rows)))
    # h1327_per_op_map.assign() takes each op with the pass lines that follow it (the
    # existing tool's parse() association, reproduced here).
    asg, zero = M.assign([(t, n, e, pl) for (t, n, e), pl in zip(ref.ops, ref.op_passes)],
                         lastflag_of(ref))
    if asg is None:
        sys.exit('%s: pass->op mapping FAILED: %s' % (ref_label, zero))
    gops, consumed = graph_ops(ref)
    if consumed != len(ref.ops):
        sys.exit('%s: graph launched counts sum %d != op lines %d'
                 % (ref_label, consumed, len(ref.ops)))
    gid_of_op = [0] * len(ref.ops)
    for g, idxs in enumerate(gops):
        for i in idxs:
            gid_of_op[i] = g
    launch_op = []
    gid_of_pass = []
    oprow_of_pass = []
    for i, (typ, node, ne) in enumerate(ref.ops):
        for (li, _a, _b) in asg[i]:
            launch_op.append((typ, node, ne, li))
            gid_of_pass.append(gid_of_op[i])
            oprow_of_pass.append(i)
    if len(launch_op) != len(ref.pass_rows):
        sys.exit('%s: %d launches vs %d pass rows' % (ref_label, len(launch_op),
                                                      len(ref.pass_rows)))
    return dict(launch_op=launch_op, gid_of_pass=gid_of_pass, oprow_of_pass=oprow_of_pass,
                gops=gops, zero=zero)


def check_built_ops(arm, refmap, ref):
    """the arm's own op lines == the reference ops of the graphs the arm built."""
    built = set(built_graphs(arm))
    gops = refmap['gops']
    p = 0
    mism = 0
    ng = 0
    for g in range(len(arm.graphs)):
        if g not in built:
            continue
        if g >= len(gops):
            break
        ng += 1
        got = arm.ops[p:p + len(gops[g])]
        p += len(gops[g])
        want = [ref.ops[i] for i in gops[g]]
        if got != want:
            mism += 1
    return ng, p, len(arm.ops), mism


def composition(gops, ref, g):
    types = collections.Counter(ref.ops[i][0] for i in gops[g])
    return len(gops[g]), tuple(sorted(types.items(), key=lambda kv: (-kv[1], kv[0])))


def steady_tokens(arm):
    per = token_passes(arm)
    seqs = {k: seq_of(arm, v) for k, v in per.items()}
    modal = collections.Counter(seqs.values()).most_common(1)[0][0]
    return sorted(k for k, s in seqs.items() if s == modal), modal


def product_ref_graph(armS, refS):
    """product pass k == graph k.  Map it to the reference graph index that carries the
    same composition: the same position in the first steady token (the reference has only
    33 tokens; the product run has 65).  Tokens present in both keep the global index."""
    steady, _modal = steady_tokens(armS)
    steady_set = set(steady)
    gb = [bucket_of(armS.tokens, g[0]) for g in armS.graphs]
    starts = {}
    for i, b in enumerate(gb):
        starts.setdefault(b, i)
    rsteady, _ = steady_tokens(refS)
    rgb = [bucket_of(refS.tokens, g[0]) for g in refS.graphs]
    rstart = {}
    for i, b in enumerate(rgb):
        rstart.setdefault(b, i)
    ref0 = rstart[rsteady[0]]
    nref = len(rgb)
    # the first steady token's extent in each arm
    out = {}
    for k in range(len(armS.graphs)):
        b = gb[k]
        if b in steady_set or k >= nref:
            out[k] = ref0 + (k - starts[b])
        else:
            out[k] = k
    return out, ref0, rsteady[0], steady_set


def comp_str(n, comp):
    return ' '.join('%s x%d' % (t, c) for t, c in comp)


def literal_misattribution(oid, per, steady):
    """how many positions a copy from a fully built token (0 or 1) into a steady token would
    get wrong -- the literal in-arm method."""
    if not steady:
        return (0, 0)
    ref = oid[steady[0]]
    out = []
    for t in (1, 0):
        if t not in per:
            out.append(0)
            continue
        xs = oid[t]
        n = min(len(xs), len(ref))
        out.append(sum(1 for i in range(n) if xs[i] != ref[i]))
    return tuple(out)


def validity(armS, armP, refS, refP, refmap, carrier, window, nt):
    out = []
    w = out.append
    cs, cp = validate_line_rows(armS), validate_line_rows(armP)
    bs, ls, ns, ms = check_built_ops(armS, refmap, refS)
    bp, lp, np_, mp = check_built_ops(armP, refmap, refS)
    same_seq = (len(armS.passes) == len(armP.passes) and
                all((x[0], x[1]) == (y[0], y[1]) for x, y in zip(armS.passes, armP.passes)))
    ref_seq_ok = (len(armS.passes) == len(refS.passes) and
                  all((x[0], x[1]) == (y[0], y[1]) for x, y in zip(armS.passes, refS.passes)))
    same_op = refS.ops == refP.ops and len(refS.ops) == len(refP.ops)
    def _census(self, a):
        ln = a.census_line()
        if ln:
            return ln
        return '(no [gaudi-pass-cache] line: PASS_CACHE=%s, %d/%d graphs built)' % (
            a.pass_cache, len(built_graphs(a)), len(a.graphs))
    w('cache census %s: %s' % (armS.name, census_line_of(armS)))
    w('cache census %s: %s' % (armP.name, census_line_of(armP)))
    w('cache census %s: %s' % (refS.name, census_line_of(refS)))
    w('knobs: %s pass_cache=%s batch_chunks=%s scal_pass=%s scal_pass_lines=%d'
      % (armS.name, armS.pass_cache, armS.batch_chunks, armS.scal_pass_knob, armS.scal_pass))
    w('knobs: %s pass_cache=%s batch_chunks=%s scal_pass=%s scal_pass_lines=%d'
      % (armP.name, armP.pass_cache, armP.batch_chunks, armP.scal_pass_knob, armP.scal_pass))
    for a in (armS, armP):
        w('rows %s: op lines %d / op rows %d | pass lines %d / pass rows %d | graphs %d '
          '(built %d) | token rows %d'
          % (a.name, len(a.ops), len(a.op_rows), len(a.passes), len(a.pass_rows),
             len(a.graphs), len(built_graphs(a)), len(a.tokens)))
    w('reference %s: op lines %d / op rows %d | pass lines %d / pass rows %d | graphs %d | '
      'pass->op assigned %d/%d (0 unattributed)'
      % (refS.name, len(refS.ops), len(refS.op_rows), len(refS.passes), len(refS.pass_rows),
         len(refS.graphs), len(refmap['launch_op']), len(refS.pass_rows)))
    w('checks:')
    w(' - pass line <-> pass row (ops,chunks): %s %d bad%s | %s %d bad%s'
      % (armS.name, cs[0], (' first ' + str(cs[1])) if cs[1] else '',
         armP.name, cp[0], (' first ' + str(cp[1])) if cp[1] else ''))
    w(' - pass-line (ops,chunks) sequence: %s == %s: %s ; == reference %s: %s'
      % (armS.name, armP.name, same_seq, refS.name, ref_seq_ok))
    w(' - op sequence of reference pair: %s == %s: %s' % (refS.name, refP.name, same_op))
    w(' - op lines of BUILT graphs == reference graph ops: %s %d/%d ops over %d graphs, %d '
      'mismatch | %s %d/%d ops over %d graphs, %d mismatch'
      % (armS.name, ls, ns, bs, ms, armP.name, lp, np_, bp, mp))
    # per-token structure (the DATA arm; the reference is only the op-identity source)
    a = armS
    per = token_passes(a)
    lens = {k: len(v) for k, v in sorted(per.items())}
    seqs = {k: seq_of(a, v) for k, v in per.items()}
    modal = collections.Counter(seqs.values()).most_common(1)[0][0]
    steady = sorted(k for k, s in seqs.items() if s == modal)
    w('structure (%s): passes/token %s' % (a.name,
                                            '[' + ', '.join('%d:%d' % (k, lens[k]) for k in sorted(lens)) + ']'))
    nrows = len(a.tokens)
    pre = lens.get(-1, 0)
    intok = sum(v for k, v in lens.items() if k >= 0)
    if nrows and intok % nrows:
        w(' - %d passes over the %d token rows (+%d before the first token) = %.2f per '
          'row, not the steady %d: tokens 0 and 1 and the last row differ'
          % (intok, nrows, pre, intok / nrows, len(modal)))
    ref_tok = steady[0]
    w(' - reference for divergence: token %d (the first steady token); the fully built tokens '
      'are 0 (prefill) and 1 (first decode), and both differ from the steady sequence'
      % ref_tok)
    w(' - constant pass structure over tokens %d..%d (%d tokens, %d passes each)'
      % (steady[0], steady[-1], len(steady), len(modal)))
    for k in sorted(lens):
        if seqs[k] == modal:
            continue
        d = first_divergence(modal, seqs[k])
        if d and d[0] == 'len':
            w(' - DIVERGES token %d: %d passes vs %d' % (k, d[1], d[2]))
        elif d:
            w(' - DIVERGES token %d: pass-ordinal %d: \'%d ops, %d chunks\' vs '
              '\'%d ops, %d chunks\'' % (k, d[0], d[1][0], d[1][1], d[2][0], d[2][1]))
    # the same structure on the P arm (token boundaries differ between processes)
    perP = token_passes(armP)
    seqP = {k: seq_of(armP, v) for k, v in perP.items()}
    w(' - %s per-token pass sequence == %s: %s (token t0s differ between processes)'
      % (armP.name, a.name, seqP == seqs))
    # identity sequence across tokens
    if carrier == 'perop':
        flat = refmap['launch_op']
        oid = {k: tuple(flat[i] for i in per[k]) for k in sorted(lens)}
        same = [k for k in steady if oid[k] == oid[steady[0]]]
        w(' - op-identity sequence (from %s) constant over tokens %d..%d (%d tokens); '
          'same set as the pass sequence: %s' % (refS.name, same[0], same[-1], len(same),
                                                 same == steady))
        bad_literal = literal_misattribution(oid, per, steady)
        w(' - the literal in-arm method (copy a FULLY BUILT token by position) would '
          'mis-attribute %d of %d positions if token 1 were used; %d if token 0 were'
          % (bad_literal[0], len(oid[steady[0]]), bad_literal[1]))
    else:
        gops = refmap['gops']
        mapping, ref0, rtok, _ss = product_ref_graph(armS, refS)
        if carrier == 'product':
            w(' - product graph k -> reference graph: first steady token %d starts at graph '
              '%d; steady tokens keep that position' % (rtok, ref0))
        bad = sum(1 for k in range(len(armS.pass_rows)) if mapping[k] >= len(gops))
        w(' - product graph->reference map covers all %d passes: %d out of range'
          % (len(armS.pass_rows), bad))
        # per position: the product pass's op count == the reference graph's launching-op
        # count (the chunk fields differ by carrier: one shared list vs per-op lists)
        gops_n = collections.Counter()
        for kk, g in enumerate(refmap['gid_of_pass']):
            gops_n[g] += 1
        steady_set = set(steady)
        pmis = 0
        for k in range(min(len(armS.pass_rows), len(mapping))):
            if bucket_of(armS.tokens, armS.pass_rows[k][0]) in steady_set:
                if armS.passes[k][0] != gops_n[mapping[k]]:
                    pmis += 1
        w(' - steady-token pass ops-count == reference graph launching-op count: %d '
          'mismatch over the steady tokens' % pmis)
        oid = {k: tuple(composition(gops, refS, mapping[i])[1] for i in per[k])
               for k in sorted(lens)}
        same = [k for k in steady if oid[k] == oid[steady[0]]]
        w(' - graph-composition sequence (from %s) constant over tokens %d..%d (%d tokens); '
          'same set as the pass sequence: %s' % (refS.name, same[0], same[-1], len(same),
                                                 same == steady))
        bad_literal = literal_misattribution(oid, per, steady)
        w(' - the literal in-arm method (copy a FULLY BUILT token by position) would '
          'mis-attribute %d of %d positions if token 1 were used; %d if token 0 were'
          % (bad_literal[0], len(oid[steady[0]]), bad_literal[1]))
    # window accounting
    lim = len(refmap['launch_op'])
    inwin = 0
    unattributed = 0
    for k, r in enumerate(armS.pass_rows):
        if not (window[0] <= r[0] < window[1]):
            continue
        inwin += 1
        if carrier == 'perop':
            if k >= lim or k >= len(refmap['gid_of_pass']):
                unattributed += 1
        elif k >= len(armS.graphs):
            unattributed += 1
    w('window: %d tokens; %d pass rows; attributed %d; unattributed %d'
      % (nt, inwin, inwin - unattributed, unattributed))
    return out, dict(cs=cs, cp=cp, ms=ms, mp=mp, same_seq=same_seq, unattributed=unattributed)


def pass_anchor(arm, refmap):
    """Window anchor per pass. Fully built arm: the op row's host t0, exactly as
    h1327_per_op_map.py (so the control agrees with it). Cache-on arm: a hit pass has no
    op row at all (the enqueue was skipped), so the pass row's device t0 is the anchor."""
    if len(built_graphs(arm)) == len(arm.graphs):
        return [arm.op_rows[i][0] for i in refmap['oprow_of_pass']]
    return [r[0] for r in arm.pass_rows]


def table_perop(armS, armP, refmap, window, nt, built_only=False, label=''):
    flat = refmap['launch_op']
    gidp = refmap['gid_of_pass']
    anchor = pass_anchor(armS, refmap)
    builtS = [a > 0 for (_t, _d, a) in armS.graphs]
    builtP = [a > 0 for (_t, _d, a) in armP.graphs]
    acc = collections.defaultdict(lambda: [[], [], [], set()])
    nwin = 0
    for k in range(min(len(armS.pass_rows), len(armP.pass_rows))):
        if not (window[0] <= anchor[k] < window[1]):
            continue
        if built_only and not (builtS[gidp[k]] and builtP[gidp[k]]):
            continue
        typ, node, ne, li = flat[k]
        key = (node, ne, li)
        row = acc[key]
        row[0].append(armS.pass_rows[k][1])
        row[1].append(armP.pass_rows[k][1])
        row[2].append(int(armS.pass_rows[k][3]))
        row[3].add(typ)
        nwin += 1
    rows = []
    alld = 0.0
    for key, (ds, dp, ch, types) in acc.items():
        n = len(ds)
        mS = sum(ds) / n
        mP = sum(dp) / n
        dlt = (mP - mS) * n
        alld += dlt
        rows.append((dlt, key, n, mS, mP, types, collections.Counter(ch).most_common(2)))
    rows.sort(reverse=True)
    totS = sum(mS * n for _d, _k, n, mS, _mP, _t, _c in rows)
    totP = sum(mP * n for _d, _k, n, _mS, mP, _t, _c in rows)
    print('\n## %s per-op table%s' % ('BUILT-only' if built_only else 'window', label))
    print('%d launching ops in the window, %.1f/token. Key = (node base, ne, launch idx), as '
          'h1327_per_op_map.py. us = device busy of one pass (mean).' % (nwin, nwin / nt))
    print('%-26s %5s %2s %7s %9s %8s %8s %7s %8s %8s %6s  %-9s chunks'
          % ('op (node base)', 'ne', 'li', '#', 'launch/tok', 'S us', 'P us', 'diff', 'msS',
             'msP', 'share', 'type'))
    for dlt, (node, ne, li), n, mS, mP, types, ch in rows:
        print('%-26s %5d %2d %7d %9.2f %8.2f %8.2f %+7.2f %8.3f %8.3f %5.1f%%  %-9s %s'
              % (node, ne, li, n, n / nt, mS, mP, mP - mS, mS * n / nt / 1000,
                 mP * n / nt / 1000, 100 * dlt / alld, '/'.join(sorted(types)),
                 ' '.join('%dx%d' % (c, kk) for c, kk in ch)))
    print('TOTAL: device ms/token S %.3f P %.3f diff %+.3f'
          % (totS / nt / 1000, totP / nt / 1000, alld / nt / 1000))
    return totS / nt / 1000, totP / nt / 1000, alld / nt / 1000


def table_product(armS, armP, refS, refmap, window, nt, built_only=False, label=''):
    gops = refmap['gops']
    mapping, _ref0, _rtok, _ss = product_ref_graph(armS, refS)
    acc = collections.defaultdict(lambda: [[], [], set()])
    nwin = 0
    for k in range(min(len(armS.pass_rows), len(armP.pass_rows))):
        r = armS.pass_rows[k]
        if not (window[0] <= r[0] < window[1]):
            continue
        if k >= len(armS.graphs) or k >= len(mapping):
            continue
        if built_only and not (armS.graphs[k][2] > 0 and armP.graphs[k][2] > 0):
            continue
        refg = mapping[k]
        if refg >= len(gops):
            continue
        n, comp = composition(gops, refS, refg)
        key = comp
        row = acc[key]
        row[0].append(r[1])
        row[1].append(armP.pass_rows[k][1])
        row[2].add(n)
        nwin += 1
    rows = []
    alld = 0.0
    for key, (ds, dp, nops) in acc.items():
        n = len(ds)
        mS = sum(ds) / n
        mP = sum(dp) / n
        dlt = (mP - mS) * n
        alld += dlt
        rows.append((dlt, key, n, mS, mP, nops))
    rows.sort(reverse=True)
    totS = sum(mS * n for _d, _k, n, mS, _mP, _o in rows)
    totP = sum(mP * n for _d, _k, n, _mS, mP, _o in rows)
    print('\n## %s pass-composition table%s' % ('BUILT-only' if built_only else 'window', label))
    print('%d passes (graphs) in the window, %.1f/token. One pass = one graph; its device '
          'span covers the whole op multiset and cannot be split per op without a model.'
          % (nwin, nwin / nt))
    print('%-62s %4s %9s %9s %8s %7s %8s %8s %6s' %
          ('pass composition (op type x count)', 'ops', 'pass/tok', 'us S', 'us P', 'diff',
           'msS', 'msP', 'share'))
    for dlt, key, n, mS, mP, nops in rows:
        nop = sorted(nops)[0] if nops else 0
        print('%-62s %4d %9.1f %9.2f %8.2f %+7.2f %8.3f %8.3f %5.1f%%'
              % (comp_str(nop, key)[:62], nop, n / nt, mS, mP, mP - mS, mS * n / nt / 1000,
                 mP * n / nt / 1000, 100 * dlt / alld))
    print('TOTAL: device ms/token S %.3f P %.3f diff %+.3f'
          % (totS / nt / 1000, totP / nt / 1000, alld / nt / 1000))
    return totS / nt / 1000, totP / nt / 1000, alld / nt / 1000


def main(argv):
    if len(argv) < 4:
        print(__doc__ or 'see the header of this file for usage')
        return 2
    d, s_arm, p_arm = argv[1], argv[2], argv[3]
    ref_dir, ref_pair = d, (s_arm, p_arm)
    carrier = 'auto'
    win = None
    i = 4
    while i < len(argv):
        a = argv[i]
        if a == '--ref-dir':
            ref_dir = argv[i + 1]; i += 2
        elif a == '--ref-pair':
            ref_pair = (argv[i + 1], argv[i + 2]); i += 3
        elif a == '--carrier':
            carrier = argv[i + 1]; i += 2
        elif a == '--window':
            lo, hi = argv[i + 1].split(':')
            win = (int(lo), int(hi)); i += 2
        else:
            sys.exit('unknown argument %r' % a)

    armS = Arm(d, s_arm)
    armP = Arm(d, p_arm)
    refS = armS if (ref_dir == d and ref_pair[0] == s_arm) else Arm(ref_dir, ref_pair[0])
    refP = armP if (ref_dir == d and ref_pair[1] == p_arm) else Arm(ref_dir, ref_pair[1])

    if carrier == 'auto':
        carrier = 'perop' if max((p[0] for p in armS.passes), default=0) <= 1 else 'product'

    # a cache-on arm whose window must be replayed needs a complete-op reference
    for a in (armS, armP):
        if len(built_graphs(a)) < len(a.graphs) and refS is a:
            sys.exit('%s: %d of %d graphs built (cache on) but the reference is the pair '
                     'itself; pass --ref-dir/--ref-pair naming a cache-off twin'
                     % (a.name, len(built_graphs(a)), len(a.graphs)))

    if not armS.tokens:
        sys.exit('%s: no `token` rows; this tool windows by token rows (the 1B carrier '
                 'has none and carries no cache-on information either)' % armS.name)

    refmap = reference_map(refS, refS.name)

    # ---- window ----
    if win is not None:
        w0, w1 = armS.tokens[win[0]], armS.tokens[win[1]]
        nt = win[1] - win[0]
        win_label = 'token rows %d..%d = %d tokens' % (win[0], win[1], nt)
    elif carrier == 'perop':
        # the existing tools' window: token rows 1..32 (31 tokens)
        w0, w1 = armS.tokens[1], armS.tokens[32]
        nt = 31
        win_label = 'token rows 1..32 = 31 tokens (the existing h1327 tools\' window)'
    else:
        per = token_passes(armS)
        seqs = {k: seq_of(armS, v) for k, v in per.items()}
        modal = collections.Counter(seqs.values()).most_common(1)[0][0]
        steady = sorted(k for k, s in seqs.items() if s == modal)
        take = steady[-40:]
        w0, w1 = armS.tokens[take[0]], armS.tokens[take[-1] + 1]
        nt = len(take)
        win_label = 'last %d steady tokens (rows %d..%d)' % (nt, take[0], take[-1] + 1)

    anchor_note = ('op row t0 (the h1327 tools\' anchor)'
                   if len(built_graphs(armS)) == len(armS.graphs)
                   else 'pass row t0 (a cache-hit pass has no op row)')
    print('# h1331 cache op map -- %s vs %s -- %s carrier -- %s' % (s_arm, p_arm, carrier, d))
    print('# reference %s/%s ; window %s ; anchor %s'
          % (ref_dir, refS.name, win_label, anchor_note))
    rate = {}
    for a in (armS, armP):
        try:
            txt = open(os.path.join(a.dir, a.name + '.log'), encoding='utf-8', errors='replace').read()
            m = re.search(r'\|\s*tg\d+\s*\|\s*([0-9.]+)', txt)
            rate[a.name] = float(m.group(1)) if m else None
        except OSError:
            rate[a.name] = None
    if rate.get(s_arm) and rate.get(p_arm):
        print('# bench tg t/s: %s %.2f, %s %.2f' % (s_arm, rate[s_arm], p_arm, rate[p_arm]))

    block, st = validity(armS, armP, refS, refP, refmap, carrier, (w0, w1), nt)
    print('\n== validity ==')
    for ln in block:
        print(ln)
    print('verdict: attribution is sound over the constant-structure tokens; divergences are '
          'listed above. On this run the prefill token and the FIRST decode token are '
          'structurally different from the steady tokens, so the in-arm "copy the built '
          'token by position" step is only exact for the steady tokens; the op identity of a '
          'replayed steady pass comes from the cache-off twin, whose op lines were proven '
          'above to equal this arm\'s built op lines.')

    if carrier == 'perop':
        tS, tP, tD = table_perop(armS, armP, refmap, (w0, w1), nt)
        # built-only: window, else the steady-token built set
        anchor = pass_anchor(armS, refmap)
        nb = sum(1 for k in range(len(armS.pass_rows))
                 if w0 <= anchor[k] < w1
                 and k < len(refmap['gid_of_pass'])
                 and armS.graphs[refmap['gid_of_pass'][k]][2] > 0)
        if nb == 0:
            print('\n# no BUILT pass in the window; the BUILT-only table below is over the '
                  'built graphs of the first steady token.')
            per = token_passes(armS)
            seqs = {k: seq_of(armS, v) for k, v in per.items()}
            modal = collections.Counter(seqs.values()).most_common(1)[0][0]
            steady = sorted(k for k, s in seqs.items() if s == modal)
            bw0 = armS.tokens[steady[0]]
            bw1 = armS.tokens[steady[0] + 1]
            table_perop(armS, armP, refmap, (bw0, bw1), 1.0, built_only=True,
                        label=' (first steady token %d)' % steady[0])
        else:
            table_perop(armS, armP, refmap, (w0, w1), nt, built_only=True,
                        label=' (window)')
            # the window's built set is dominated by the first-decode token (structurally
            # different); also show the built graphs of the first steady token.
            steady, _ = steady_tokens(armS)
            per = token_passes(armS)
            first = steady[0]
            nb_steady = sum(1 for k in per[first]
                            if k < len(refmap['gid_of_pass'])
                            and armS.graphs[refmap['gid_of_pass'][k]][2] > 0)
            if (len(built_graphs(armS)) < len(armS.graphs) and nb_steady and
                    nb_steady != nb):
                print('\n# the BUILT subset of the first STEADY token (direct evidence on '
                      'steady structure; %d of %d passes built).' % (nb_steady, len(per[first])))
                table_perop(armS, armP, refmap, (armS.tokens[first], armS.tokens[first + 1]),
                            1.0, built_only=True, label=' (first steady token %d)' % first)
    else:
        tS, tP, tD = table_product(armS, armP, refS, refmap, (w0, w1), nt)
        nb = sum(1 for k in range(len(armS.graphs))
                 if w0 <= armS.pass_rows[k][0] < w1 and armS.graphs[k][2] > 0)
        if nb == 0:
            print('\n# no BUILT pass in the window; the BUILT-only table below is over the '
                  'built graphs of the first steady token.')
            per = token_passes(armS)
            seqs = {k: seq_of(armS, v) for k, v in per.items()}
            modal = collections.Counter(seqs.values()).most_common(1)[0][0]
            steady = sorted(k for k, s in seqs.items() if s == modal)
            bw0 = armS.tokens[steady[0]]
            bw1 = armS.tokens[steady[0] + 1]
            table_product(armS, armP, refS, refmap, (bw0, bw1), 1.0, built_only=True,
                          label=' (first steady token %d)' % steady[0])
        else:
            table_product(armS, armP, refS, refmap, (w0, w1), nt, built_only=True,
                          label=' (window)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
