#!/usr/bin/env python3
# h1327_per_op_map.py -- the per-op table of the scal pass against the shipped route on the
# ONE-OP-PER-PASS carrier (the batch carrier with GGML_GAUDI_BATCH_CHUNKS=1; dev 6f6e33754b
# lowered the knob's floor to 1). Read-only over fetched logs and CSVs.
#
# Why a second tool: on the batch carrier every `pass` row is named `batch`, and the
# gaudi-op-profile tool keys its per-op branch on a kernel-named pass row, so it cannot
# attribute a pass to an op there. This tool does it from the LOG STREAM, and it is exact:
# on h1327's four arms it assigned 49,686 / 49,686 and 10,230 / 10,230 pass lines, each
# with (ops, chunks) equal to its pass row, zero sequence mismatches between the routes.
#
#   python -I docker-gaudi/tools/h1327_per_op_map.py <dir with K_<arm>_prof.csv and .log> <27|1> [--types]
#
#     27 -> arms K_S27 / K_P27 (window: token rows 1..32 of 33; the first token row is the warm-up)
#      1 -> arms K_S1  / K_P1  (window: the last 31 of the 33 graph rows -- the 1B has no token row)
#   --types  class by op TYPE instead of by node base name (unnamed nodes are `node_`)
#
# Prints the mapping proof lines, then one row per op class: launches, ops per token,
# chunks, device us per launch on the shipped route and under the pass, the difference,
# ms per token on each, the share of the difference and the chunk counts seen.
#
# THE CARRIER IS NOT THE PRODUCT PATH: every op pays a whole pass completion (shipped: one
# command stream and its wait; the pass: three protocol rounds), and its dependency wait
# is NOT folded into the op chunk (the h1312 fold needs a wait captured inside a pass).
# The product carrier's own attribution is by pass composition (decode-optimization-phase2
# section 8.1). Launch counts are read off the stream, not assumed: ADD `node_` (the
# bias-pair controls) and FILL launch nothing on the 27B.
#
# Method. With the cap at 1 at most one launch is ever pending.  After an op line Y come
# n(Y) pass lines:
#   Y not the last op of its graph:  flushes happen only inside Y's own enqueue:
#        n = [pending] + max(L-1, 0)
#   Y the last op of its graph:      plus the graph-end flush of what is pending afterwards:
#        pending before Y:  n = 1 (L=0) | 2 (L=1) | 3 (L=2)
#        no pending before: n = 0 (L=0) | 1 (L=1) | 2 (L=2)
# So each op's launch count L follows from (pending, n, last) alone.  The one residual case
# -- no pending, not last, n=0 -- is settled by type (RMS_NORM / UNARY launch nothing).
# Pass line k <-> pass row k by ordinal; op line j <-> op row j by ordinal.
import csv, re, sys, collections

NO_LAUNCH = ('RMS_NORM', 'UNARY')
OP_RE = re.compile(r'^\[gaudi-op\] (\S+) (\S+) .*? ne (\d+)')
PS_RE = re.compile(r'^\[gaudi-pass\] (\d+) ops, (\d+) chunks')


def parse(d, arm):
    ops = []
    cur = None
    for line in open('%s/%s.log' % (d, arm), encoding='utf-8', errors='replace'):
        if line.startswith('[gaudi-op]'):
            m = OP_RE.match(line)
            if m:
                cur = [m.group(1), re.sub(r'-?\d+$', '', m.group(2)), int(m.group(3)), []]
                ops.append(cur)
        elif line.startswith('[gaudi-pass]'):
            m = PS_RE.match(line)
            if m and cur is not None:
                cur[3].append((int(m.group(1)), int(m.group(2))))
    return ops


def assign(ops, lastflag):
    """out[i] = list of (launch idx, ops, chunks) for the launches of op i, in order"""
    out = [[] for _ in ops]
    pend = None            # (op index, launch idx) of the one pending launch
    zero = collections.Counter()
    for i, (typ, node, ne, pl) in enumerate(ops):
        n = len(pl); k = 0; g = lastflag[i]
        if g and pend is not None:
            L = {1: 0, 2: 1, 3: 2}.get(n)
            if L is None:
                return None, 'op %d (%s %s): last of graph, pending, %d pass lines' % (i, typ, node, n)
            if L == 0:                       # the graph-end flush retires the pending launch
                oi, li = pend; out[oi].append((li, pl[0][0], pl[0][1])); k = 1; pend = None
        elif g:
            L = {0: 0, 1: 1, 2: 2}.get(n)
            if L is None:
                return None, 'op %d (%s %s): last of graph, no pending, %d pass lines' % (i, typ, node, n)
        elif pend is not None:
            if n == 0:
                L = 0
            elif n == 1:
                L = 1
            else:
                L = 1 + (n - 1)
                oi, li = pend; out[oi].append((li, pl[0][0], pl[0][1])); k = 1
                pend = None
                L = n
        else:
            L = 0 if (n == 0 and typ in NO_LAUNCH) else max(1, 1 + n)
        if pend is not None and L >= 1:
            # Y's add flushed the pending launch: the first pass line after Y's line
            if k >= n:
                return None, 'op %d (%s %s): pending but no pass line' % (i, typ, node)
            oi, li = pend; out[oi].append((li, pl[k][0], pl[k][1])); k += 1; pend = None
        for li in range(L):
            if li < L - 1 or g:
                if k >= n:
                    return None, 'op %d (%s %s): ran out of pass lines (L=%d)' % (i, typ, node, L)
                out[i].append((li, pl[k][0], pl[k][1])); k += 1
            else:
                pend = (i, li)
        if k != n:
            return None, 'op %d (%s %s): %d pass lines, %d consumed (L=%d, last=%s)' % (i, typ, node, n, k, L, g)
        if L == 0 and typ not in NO_LAUNCH:
            zero['%s %s' % (typ, node)] += 1
    if pend is not None:
        return None, 'one launch never flushed'
    return out, zero


def load(d, arm, model27):
    rows = [r for r in csv.reader(open('%s/%s_prof.csv' % (d, arm), newline='', encoding='utf-8', errors='replace'))
            if r and len(r) >= 7]
    if model27:
        tok = [float(r[2]) for r in rows if r[0] == 'token']; t0, t1 = tok[1], tok[32]
    else:
        gr = [float(r[2]) for r in rows if r[0] == 'graph']; t0, t1 = gr[-32], float('inf')
    O = [r for r in rows if r[0] == 'op']; P = [r for r in rows if r[0] == 'pass']
    G = [r for r in rows if r[0] == 'graph']
    lastflag = [False] * len(O); oi = 0; covered = 0
    for gr in G:
        a = float(gr[2]); b = a + float(gr[3]); lastj = -1
        while oi < len(O) and float(O[oi][2]) < b:
            lastj = oi; oi += 1; covered += 1
        if lastj >= 0:
            lastflag[lastj] = True
    return O, P, G, lastflag, t0, t1, covered


def run(d, S, P, model27):
    res = {}
    for arm in (S, P):
        ops = parse(d, arm)
        O, PR, G, lastflag, t0, t1, covered = load(d, arm, model27)
        asg, info = assign(ops, lastflag)
        if asg is None:
            print(arm, 'MAPPING FAILED:', info); return None
        flat = []
        for i, (typ, node, ne, pl) in enumerate(ops):
            for (li, a, b) in asg[i]:
                flat.append((i, li, a, b))
        ok_ab = sum(1 for k, (i, li, a, b) in enumerate(flat) if k < len(PR) and int(PR[k][4]) == a and int(PR[k][5]) == b)
        torder = sum(1 for k, (i, li, a, b) in enumerate(flat) if k < len(PR) and float(PR[k][2]) >= float(O[i][2]) - 1e-6)
        print('%s: op lines %d (rows %d, inside a graph span %d) | graphs %d | pass lines assigned %d (rows %d) | '
              '(ops,chunks) == pass row %d/%d | pass t0 >= its op t0 %d/%d'
              % (arm, len(ops), len(O), covered, len(G), len(flat), len(PR), ok_ab, len(flat), torder, len(flat)))
        print('   ops of a launching type that launched NOTHING (type node -> count):', dict(info.most_common(8)))
        items = [(ops[i][0], ops[i][1], ops[i][2], li, b, float(PR[k][3]), i) for k, (i, li, a, b) in enumerate(flat)]
        res[arm] = (items, t0, t1, O)
    return res


def table(res, S, P, by_name=True):
    (IS, t0, t1, O), (IP, _, _, _) = res[S], res[P]
    acc = collections.defaultdict(lambda: [[], [], []])
    n_in = 0; mis = 0
    for xs, xp in zip(IS, IP):
        if xs[:4] != xp[:4]:
            mis += 1; continue
        if not (t0 <= float(O[xs[6]][2]) < t1):
            continue
        n_in += 1
        key = (xs[1] if by_name else xs[0], xs[2], xs[3])
        a = acc[key]; a[0].append(xs[5]); a[1].append(xp[5]); a[2].append(xs[4])
    nt = 31.0
    print('   window launches/token %.1f | S/P sequence mismatches %d' % (n_in / nt, mis))
    rows = []; alld = 0.0
    for key, (ds, dp, ch) in acc.items():
        n = len(ds); mS = sum(ds) / n; mP = sum(dp) / n
        alld += (mP - mS) * n
        rows.append(((mP - mS) * n, key, n, mS, mP, collections.Counter(ch).most_common(2)))
    rows.sort(reverse=True)
    print('%-26s %5s %2s %7s %8s %8s %7s %8s %8s %6s  chunks' % ('op (node base)', 'ne', '#', 'ops/tok', 'S us', 'P us', 'diff', 'msS', 'msP', 'share'))
    totS = totP = 0.0
    for dlt, (cls, ne, li), n, mS, mP, ch in rows:
        totS += mS * n; totP += mP * n
        print('%-26s %5d %2d %7.2f %8.2f %8.2f %+7.2f %8.3f %8.3f %5.1f%%  %s'
              % (cls, ne, li, n / nt, mS, mP, mP - mS, mS * n / nt / 1000, mP * n / nt / 1000,
                 100 * dlt / alld, ' '.join('%dx%d' % (c, k) for c, k in ch)))
    print('TOTAL: device ms/token S %.3f P %.3f diff %+.3f' % (totS / nt / 1000, totP / nt / 1000, alld / nt / 1000))


if __name__ == '__main__':
    d, m = sys.argv[1], sys.argv[2]
    a = ('K_S27', 'K_P27', True) if m == '27' else ('K_S1', 'K_P1', False)
    r = run(d, a[0], a[1], a[2])
    if r:
        table(r, a[0], a[1], by_name=('--types' not in sys.argv))
