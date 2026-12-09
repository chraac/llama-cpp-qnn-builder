#!/usr/bin/env python3
# h1327_slot_steps.py -- where one op's time goes on each route of the ONE-OP-PER-PASS carrier,
# in the gaudi-op-profile skill's step-table form (step, calls/op, calls/token, per call, ms/token).
#
#   python -I h1327_slot_steps.py <tool dir> <log dir> <shipped arm> <pass arm>
#
# Carrier: the batch carrier with GGML_GAUDI_BATCH_CHUNKS=1 and GGML_GAUDI_PASS_CACHE=0 (dev
# 6f6e33754b). Every op that launches is its own pass on both routes, so each launch is one
# `pass` row. The launch->pass-row mapping is h1327_per_op_map.py's (parse/assign), exact on
# all four h1327 arm pairs.
#
# Row model (established on the raw rows, re-checked here every run):
#   * The host enqueue runs AHEAD of the device. An op's own cost is its SLOT on the device:
#     its first launch's start -> the next launching op's first launch start. "start" is the
#     compute submission call's t0 on the shipped route and the pass row's t0 on the pass route.
#   * The enqueue span (op row) and the gap enqueue-end -> first-launch-start are host context:
#     they overlap earlier launches and are NOT part of the slot. They are printed apart.
#   * Shipped: one compute submission call per launch (api hlthunk_command_submission, compute
#     queue index 20, chunk field == the launch's chunk count), returning ~4 us before the pass
#     row. The pass route issues no driver call at all; its pass row contains the pass protocol.
#   * Inside the slot the rows partition exactly: sum(sub, pre, dev) over all launches
#     + within-op gaps + tail == slot. The tail of a graph-final op includes the graph boundary
#     (copies, drain, the next graph's start).
#
# THE ARM IS A TRACED CENSUS, NOT A RATE: the profiling tree's t/s is read only to bound the
# window (table c's total must equal 1000/tg32); it is not a product rate.
#
# Read-only over fetched logs and CSVs. No card, no build.

import sys, csv, re, collections, statistics, importlib.util

tool_dir, d, S, P = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
spec = importlib.util.spec_from_file_location('map', tool_dir + '/h1327_per_op_map.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

NT = 31.0                     # window = token rows 1..32 of the CSV
CHECKS = []


def check(name, ok, detail='', fatal=True):
    CHECKS.append((bool(ok), name, detail, fatal))


def read_rows(arm):
    with open('%s/%s_prof.csv' % (d, arm), newline='', encoding='utf-8', errors='replace') as f:
        return [r for r in csv.reader(f) if r and len(r) >= 7]


def load(arm):
    ops = M.parse(d, arm)
    rows = read_rows(arm)
    O = [r for r in rows if r[0] == 'op']
    PR = [r for r in rows if r[0] == 'pass']
    G = [r for r in rows if r[0] == 'graph']
    ALLSUB = [r for r in rows if r[0] == 'api' and r[1].startswith('hlthunk_command_submission')]
    CSUB = [r for r in ALLSUB if r[5] == '20']      # compute queue; q0 is copy/stage
    tok = [float(r[2]) for r in rows if r[0] == 'token']
    if len(tok) < 33:
        sys.exit('%s: only %d token rows (need 33)' % (arm, len(tok)))
    t0, t1 = tok[1], tok[32]

    # last op row of each graph, and graph id per op row
    lastflag = [False] * len(O)
    gid = [-1] * len(O)
    oi = 0
    for gi, gr in enumerate(G):
        a = float(gr[2]); b = a + float(gr[3]); lastj = -1
        while oi < len(O) and float(O[oi][2]) < b:
            gid[oi] = gi; lastj = oi; oi += 1
        if lastj >= 0:
            lastflag[lastj] = True

    asg, info = M.assign(ops, lastflag)
    if asg is None:
        sys.exit('%s: MAPPING FAILED: %s' % (arm, info))

    flat = []
    for i, (typ, node, ne, pl) in enumerate(ops):
        for (li, a, b) in asg[i]:
            flat.append((i, li, a, b))

    # every launch's (ops, chunks) == its pass row, in stream order
    bad = 0
    for k, (i, li, a, b) in enumerate(flat):
        if k >= len(PR) or int(PR[k][4]) != a or int(PR[k][5]) != b:
            bad += 1
    check('[%s] mapping: every launch (ops,chunks) == its pass row' % arm, bad == 0,
          '%d launches, %d pass rows, %d bad' % (len(flat), len(PR), bad))

    # submissions: ordinal-match the compute queue; shipped one per launch, pass none
    is_pass = (len(ALLSUB) == 0)
    sub = [None] * len(flat)
    if not is_pass:
        okn = len(CSUB) == len(flat)
        badc = 0; badt = 0; pgs = []
        for k in range(len(flat)):
            if k >= len(CSUB):
                continue
            s0 = float(CSUB[k][2]); sd = float(CSUB[k][3]); pt0 = float(PR[k][2])
            if int(CSUB[k][4]) != flat[k][3]:
                badc += 1
            if s0 + sd > pt0 + 1.0:            # the submission must return before the pass row
                badt += 1
            pgs.append(pt0 - (s0 + sd))
            sub[k] = (s0, sd)
        check('[%s] one compute submission per launch' % arm, okn and badc == 0 and badt == 0,
              'compute subs %d / launches %d, chunk-field bad %d, submission after pass %d, '
              'return->pass gap %.2f..%.2f us (%d > 25 us)'
              % (len(CSUB), len(flat), badc, badt, min(pgs), max(pgs), sum(1 for g in pgs if g > 25)))
    else:
        check('[%s] pass route issues no driver submission' % arm, len(ALLSUB) == 0,
              'hlthunk_command_submission rows %d' % len(ALLSUB))

    return dict(arm=arm, ops=ops, O=O, PR=PR, G=G, gid=gid, lastflag=lastflag, asg=asg,
                flat=flat, sub=sub, t0=t0, t1=t1, is_pass=is_pass, allsub=ALLSUB, csub=CSUB, tok=tok)


A = load(S)
B = load(P)
check('[%s/%s] one arm is shipped, the other is the pass' % (S, P),
      (not A['is_pass']) and B['is_pass'],
      '%s submissions %d, %s submissions %d' % (S, len(A['allsub']), P, len(B['allsub'])))

# S/P launch sequence and op sequence must be identical
seq_bad = 0
if len(A['flat']) != len(B['flat']):
    seq_bad = abs(len(A['flat']) - len(B['flat']))
else:
    for xa, xb in zip(A['flat'], B['flat']):
        if xa != xb:
            seq_bad += 1
op_bad = sum(1 for x, y in zip(A['ops'], B['ops']) if x[:3] != y[:3])
check('[%s/%s] launch and op sequences agree' % (S, P), seq_bad == 0 and op_bad == 0,
      'launch mismatches %d, op mismatches %d' % (seq_bad, op_bad))


def build(A):
    """one record per launching op in the window"""
    ops, O, PR, flat, sub, asg = A['ops'], A['O'], A['PR'], A['flat'], A['sub'], A['asg']
    t0, t1, gid = A['t0'], A['t1'], A['gid']
    kof = {}
    for k, (i, li, a, b) in enumerate(flat):
        kof.setdefault(i, k)
    launching = [i for i in range(len(ops)) if asg[i]]
    out = []
    for n, i in enumerate(launching):
        ot0 = float(O[i][2])
        if not (t0 <= ot0 < t1):
            continue
        k0 = kof[i]; L = len(asg[i])
        launches = []
        for li in range(L):
            k = k0 + li; pr = PR[k]; pt0 = float(pr[2]); dev = float(pr[3]); s = sub[k]
            launches.append(dict(
                chunks=flat[k][3], dev=dev, pt0=pt0,
                sub=s[1] if s else None, pre=(pt0 - (s[0] + s[1])) if s else None,
                start=(s[0] if s else pt0)))
        if n + 1 >= len(launching):
            # last launching op of the run: no next slot; do not let it into the window count
            continue
        kn = kof[launching[n + 1]]
        nstart = (A['sub'][kn][0] if A['sub'][kn] else float(PR[kn][2]))
        last_end = launches[-1]['pt0'] + launches[-1]['dev']
        intergap = 0.0; ngaps = 0
        for li in range(1, L):
            intergap += launches[li]['start'] - (launches[li - 1]['pt0'] + launches[li - 1]['dev'])
            ngaps += 1
        sub_tot = sum(v['sub'] for v in launches if v['sub'] is not None)
        pre_tot = sum(v['pre'] for v in launches if v['pre'] is not None)
        dev_tot = sum(v['dev'] for v in launches)
        slot = nstart - launches[0]['start']
        tail = nstart - last_end
        # graph-final: the next launching op is in a different graph
        final = gid[launching[n + 1]] != gid[i]
        out.append(dict(i=i, cls='%s %s' % (ops[i][0], ops[i][1]), ne=ops[i][2], L=L,
                        launches=launches, sub=sub_tot, pre=pre_tot, dev=dev_tot,
                        intergap=intergap, ngaps=ngaps, tail=tail, final=final,
                        slot=slot, chunks=[v['chunks'] for v in launches],
                        enq=float(O[i][3])))
    return out


SA = build(A)
SB = build(B)
check('[%s/%s] same launching ops in the window' % (S, P), len(SA) == len(SB),
      '%d vs %d' % (len(SA), len(SB)))

# per-op partition of the slot
bad_part = 0
for rec in SA + SB:
    if abs((rec['sub'] + rec['pre'] + rec['dev'] + rec['intergap'] + rec['tail']) - rec['slot']) > 1e-6:
        bad_part += 1
check('every op: sub + pre + dev + within-op gaps + tail == slot', bad_part == 0,
      '%d ops checked, %d bad' % (len(SA) + len(SB), bad_part))

# all-ops total == token wall
def bench_rate(arm):
    txt = open('%s/%s.log' % (d, arm), encoding='utf-8', errors='replace').read()
    m = re.search(r'\|\s*tg32\s*\|\s*([0-9.]+)', txt)
    return float(m.group(1)) if m else None


def mean(v):
    return sum(v) / len(v) if v else None


def pct(v, p):
    v = sorted(v); n = len(v)
    return v[min(n - 1, int(p * (n - 1)))] if n else None


def fmt(x, nd=2):
    return ('%.' + str(nd) + 'f') % x if x is not None else 'n/a'


def per_token_total(recs, key):
    return sum(r[key] for r in recs) / NT / 1000.0


rateS, rateP = bench_rate(S), bench_rate(P)
for arm, recs, rate in ((S, SA, rateS), (P, SB, rateP)):
    slotms = per_token_total(recs, 'slot')
    wall = 1000.0 / rate if rate else None
    dev = abs(slotms - wall) / wall * 100 if wall else None
    check('[%s] all-ops total == 1000/tg32' % arm, wall is not None and dev <= 0.5,
          '%.3f ms/token vs %.3f (%.2f %%)' % (slotms, wall, dev) if wall else 'no bench row')

# submission bucket cross-check
def bucket(arm):
    txt = open('%s/%s.log' % (d, arm), encoding='utf-8', errors='replace').read()
    msub = re.search(r'submit\s+([0-9.]+) us/launch\s+\(\s*([0-9.]+) us/call,\s*(\d+) calls\)', txt)
    ml = re.search(r'gaudi backend:\s*(\d+) launches', txt)
    mc = re.search(r'd2h copy \d+ B/(\d+), direct \d+ B/(\d+); h2d copy \d+ B/(\d+), direct \d+ B/(\d+); stage \d+ B/(\d+)', txt)
    if not (msub and ml and mc):
        return None
    launches = int(ml.group(1))
    us_launch, us_call, calls = float(msub.group(1)), float(msub.group(2)), int(msub.group(3))
    d2h, d2h_d, h2d, h2d_d, stage = (int(x) for x in mc.groups())
    noncomp = d2h + d2h_d + h2d + h2d_d + stage
    return dict(launches=launches, us_launch=us_launch, us_call=us_call, calls=calls,
                noncomp=noncomp, total_us=us_launch * launches)


def cross_check(Aa):
    arm = Aa['arm']
    if Aa['is_pass']:
        print('   [%s] pass route: no driver submission bucket to reconcile (0 calls)' % arm)
        check('[%s] submit bucket reconciles with the csv compute-submission spans' % arm,
              sum(float(r[3]) for r in Aa['allsub']) == 0.0, 'no submissions (pass route)')
        return
    b = bucket(arm)
    if b is None:
        check('[%s] submit-bucket cross-check' % arm, False, 'bucket lines not found'); return
    csv_all = sum(float(r[3]) for r in Aa['allsub'])
    csv_comp = sum(float(r[3]) for r in Aa['csub'])
    csv_q0 = sum(float(r[3]) for r in Aa['allsub'] if r[5] != '20')
    n_q0 = sum(1 for r in Aa['allsub'] if r[5] != '20')
    impl_comp = b['total_us'] - b['noncomp'] * b['us_call']
    tok = Aa['tok']
    nt_run = len(tok) - 1
    step_sub = sum(r['sub'] for r in (SA if Aa is A else SB)) / NT / 1000.0
    print('   [%s] bucket: %d launches, %d calls @ %.1f us/call = %.1f ms | copy+stage calls %d (csv q0 %d)'
          % (arm, b['launches'], b['calls'], b['us_call'], b['total_us'] / 1000.0, b['noncomp'], n_q0))
    print('   [%s] csv all-submission span sum %.1f ms | compute(q20) %.1f ms | q0 %.1f ms'
          % (arm, csv_all / 1000.0, csv_comp / 1000.0, csv_q0 / 1000.0))
    print('   [%s] bucket minus copy/stage (at its us/call) = %.1f ms compute -> %.2f ms/token over %d; '
          'table c submission = %.3f ms/token over 31' %
          (arm, impl_comp / 1000.0, impl_comp / 1000.0 / nt_run, nt_run, step_sub))
    check('[%s] submit bucket reconciles with the csv compute-submission spans' % arm,
          abs(impl_comp - csv_comp) / csv_comp <= 0.05,
          'bucket-implied %.1f ms vs csv %.1f ms (%+.1f %%)'
          % (impl_comp / 1000.0, csv_comp / 1000.0, 100.0 * (impl_comp - csv_comp) / csv_comp),
          fatal=False)


print('# h1327 slot steps -- %s (shipped) vs %s (scal pass)' % (S, P))
print('# carrier: one-op-per-pass (GGML_GAUDI_BATCH_CHUNKS=1, GGML_GAUDI_PASS_CACHE=0); 27B; '
      'window = token rows 1..32 = 31 tokens (a traced census, not a rate)')
print('# bench tg32: %s %.2f t/s -> %.3f ms/token; %s %.2f t/s -> %.3f ms/token'
      % (S, rateS, 1000 / rateS, P, rateP, 1000 / rateP))

print('\n### Submit-bucket cross-check (whole process, includes the 20 s warm-up token)')
cross_check(A)
cross_check(B)

# ---- gap distributions ----
print('\n### Mid-graph gap distributions (window)')
def gap_stats(Aa):
    PR, flat, sub, t0, t1 = Aa['PR'], Aa['flat'], Aa['sub'], Aa['t0'], Aa['t1']
    within = []; cross = []; fin = []
    for k in range(1, len(flat)):
        if not (t0 <= float(PR[k][2]) < t1):
            continue
        prevend = float(PR[k - 1][2]) + float(PR[k - 1][3])
        start = sub[k][0] if sub[k] else float(PR[k][2])
        g = start - prevend
        if flat[k][0] == flat[k - 1][0]:
            within.append(g)
        elif Aa['gid'][flat[k - 1][0]] == Aa['gid'][flat[k][0]]:
            cross.append(g)
        else:
            fin.append(g)
    return within, cross, fin


for arm, Aa in ((S, A), (P, B)):
    w, c, f = gap_stats(Aa)
    for label, v in (('within-op inter-launch gap', w), ('between-op gap (mid-graph)', c),
                     ('graph-boundary tail', f)):
        if v:
            print('- %s %s: n %d, median %.2f, p10 %.2f, p90 %.2f, p99 %.2f, max %.2f us'
                  % (arm, label, len(v), pct(v, .5), pct(v, .1), pct(v, .9), pct(v, .99), max(v)))
# pass-route gap structure: mid-graph between-op gap by the next launch's chunk count
def chunk_bucket(n):
    if n <= 6: return '4-6'
    if n <= 16: return '8-16'
    if n <= 26: return '18-26'
    return '27-50'


for arm, Aa in ((S, A), (P, B)):
    PR, flat, sub, t0, t1 = Aa['PR'], Aa['flat'], Aa['sub'], Aa['t0'], Aa['t1']
    buck = collections.OrderedDict((b, []) for b in ('4-6', '8-16', '18-26', '27-50'))
    for k in range(1, len(flat)):
        if not (t0 <= float(PR[k][2]) < t1):
            continue
        if flat[k][0] == flat[k - 1][0] or Aa['gid'][flat[k - 1][0]] != Aa['gid'][flat[k][0]]:
            continue
        g = (sub[k][0] if sub[k] else float(PR[k][2])) - (float(PR[k - 1][2]) + float(PR[k - 1][3]))
        buck[chunk_bucket(flat[k][3])].append(g)
    parts = ['%s: n %d med %.2f' % (b, len(v), pct(v, .5)) for b, v in buck.items() if v]
    print('- %s mid-graph between-op gap by next-launch chunks (median us): %s' % (arm, '; '.join(parts)))

# shipped submission-return -> pass start gap
if not A['is_pass']:
    pre = [v['pre'] for r in SA for v in r['launches'] if v['pre'] is not None]
    print('- %s submission-return -> pass-row-start: n %d, median %.2f, p10 %.2f, p90 %.2f, p99 %.2f, '
          'max %.2f us; %d of %d > 25 us'
          % (S, len(pre), pct(pre, .5), pct(pre, .1), pct(pre, .9), pct(pre, .99), max(pre),
             sum(1 for g in pre if g > 25), len(pre)))


# ---- table helpers ----
def group(recs):
    """class = op name + ne + launch count (as h1327_per_op_map.py's table)."""
    g = collections.OrderedDict()
    for r in recs:
        g.setdefault((r['cls'], r['ne'], r['L']), []).append(r)
    return g


def chunk_set(recs):
    seen = []
    for r in recs:
        ch = '+'.join(str(c) for c in r['chunks'])
        if ch not in seen:
            seen.append(ch)
    return ' / '.join(seen)


def step_table(title, key, note):
    gS_ = group(SA); gP_ = group(SB)
    k = next((kk for kk in gS_ if kk[0] == key[0] and kk[1] == key[1]), None)
    if k is None or k not in gP_:
        print('\n## %s -- not found' % title); return
    lst = list(zip(gS_[k], gP_[k]))
    n = len(lst); L = lst[0][0]['L']
    print('\n## %s' % title)
    print(note)
    print('\n| step | S calls/op | S calls/token | S per call (us) | S total (ms/token) | P calls/op | P calls/token | P per call (us) | P total (ms/token) |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')

    def row(label, scs, scp, fs, pcs, pcp, fp):
        sv = [fs(x) for x, y in lst]; pv = [fp(y) for x, y in lst]
        s = mean([v for v in sv if v is not None]) if any(v is not None for v in sv) else None
        p = mean([v for v in pv if v is not None]) if any(v is not None for v in pv) else None
        st = s * scp / 1000 if s is not None else 0.0
        pt = p * pcp / 1000 if p is not None else 0.0
        print('| %s | %s | %.1f | %s | %s | %s | %.1f | %s | %s |' %
              (label, scs, scp, fmt(s), fmt(st, 3), pcs, pcp, fmt(p), fmt(pt, 3)))

    # host context: not part of the slot
    print('| *host context (runs ahead of the device; not part of the slot)* | | | | | | | | |')
    for label, fs, fp in (
            ('enqueue span (op row)', lambda x: x['enq'], lambda y: y['enq']),
            ('gap: enqueue end -> first launch start',
             lambda x: x['launches'][0]['start'] - (float(A['O'][x['i']][2]) + x['enq']),
             lambda y: y['launches'][0]['start'] - (float(B['O'][y['i']][2]) + y['enq']))):
        row(label, 1, n / NT, fs, 1, n / NT, fp)
    # device slot: these rows sum to the op total
    print('| *device slot (these rows sum to the op total)* | | | | | | | | |')
    for li in range(L):
        ch = lst[0][0]['launches'][li]['chunks']
        if li > 0:
            row('gap: previous pass row end -> this launch start', 1, n / NT,
                lambda x, li=li: x['launches'][li]['start'] - (x['launches'][li - 1]['pt0'] + x['launches'][li - 1]['dev']),
                1, n / NT,
                lambda y, li=li: y['launches'][li]['start'] - (y['launches'][li - 1]['pt0'] + y['launches'][li - 1]['dev']))
        row('compute submission call -- launch %d (%d chunks)' % (li, ch), 1, n / NT,
            lambda x, li=li: x['launches'][li]['sub'], 0, 0.0, lambda y, li=li: y['launches'][li]['sub'])
        row('gap: submission return -> pass row start', 1, n / NT,
            lambda x, li=li: x['launches'][li]['pre'], 0, 0.0, lambda y, li=li: y['launches'][li]['pre'])
        row('device busy (pass row) -- launch %d (%d chunks)' % (li, ch), 1, n / NT,
            lambda x, li=li: x['launches'][li]['dev'], 1, n / NT, lambda y, li=li: y['launches'][li]['dev'])
    row('gap: last pass row end -> next op first launch start (tail)', 1, n / NT,
        lambda x: x['tail'], 1, n / NT, lambda y: y['tail'])
    print('| **OP TOTAL** (first launch start -> next op first launch start) | 1 | %.1f | %s | %s | 1 | %.1f | %s | %s |' %
          (n / NT, fmt(mean([x['slot'] for x, y in lst])), fmt(sum(x['slot'] for x, y in lst) / NT / 1000, 3),
           n / NT, fmt(mean([y['slot'] for x, y in lst])), fmt(sum(y['slot'] for x, y in lst) / NT / 1000, 3)))
    badS = sum(1 for x, y in lst if abs(x['sub'] + x['pre'] + x['dev'] + x['intergap'] + x['tail'] - x['slot']) > 1e-6)
    badP = sum(1 for x, y in lst if abs(y['sub'] + y['pre'] + y['dev'] + y['intergap'] + y['tail'] - y['slot']) > 1e-6)
    check('%s: step rows sum to op total' % title, badS == 0 and badP == 0, '%d ops' % n)
    print('\n*Launches with a matched submission call: %s %d of %d, %s %d of %d. '
          'The pass route issues no submission call, so its submission rows are 0 calls.*'
          % (S, sum(1 for x, y in lst for v in x['launches'] if v['sub'] is not None), n * L,
             P, sum(1 for x, y in lst for v in y['launches'] if v['sub'] is not None), n * L))


step_table('(a) one MUL_MAT ffn_up ne 17408 -- 64 per token, default fan-out',
           ('MUL_MAT ffn_up', 17408),
           'Gate/up GEMV with no quantize: one launch (36 chunks at the default hint 24 / 17 parts).')
step_table('(b) one MUL_MAT ffn_gate ne 17408 -- quantize + GEMV, 64 per token, default fan-out',
           ('MUL_MAT ffn_gate', 17408),
           'Two launches: launch 0 is the quantizer (6 chunks), launch 1 the GEMV (36 chunks).')

# ---- table c: every op per token ----
print('\n## (c) Every op, per token')
print('\nWindow: %d launching ops (%.1f/token), %d launches (%.1f/token), %d graph-final ops (%.1f/token).'
      % (len(SA), len(SA) / NT, sum(r['L'] for r in SA), sum(r['L'] for r in SA) / NT,
         sum(1 for r in SA if r['final']), sum(1 for r in SA if r['final']) / NT))
print('\n| step | S calls/op | S calls/token | S per call (us) | S total (ms/token) | P calls/op | P calls/token | P per call (us) | P total (ms/token) |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')


def agg(recs, key):
    return sum(r[key] for r in recs)


nlaunchS = sum(r['L'] for r in SA); nlaunchP = sum(r['L'] for r in SB)
ngapS = sum(r['ngaps'] for r in SA); ngapP = sum(r['ngaps'] for r in SB)
nmidS = sum(1 for r in SA if not r['final']); nfinS = sum(1 for r in SA if r['final'])
nmidP = sum(1 for r in SB if not r['final']); nfinP = sum(1 for r in SB if r['final'])
tmidS = sum(r['tail'] for r in SA if not r['final']); tfinS = sum(r['tail'] for r in SA if r['final'])
tmidP = sum(r['tail'] for r in SB if not r['final']); tfinP = sum(r['tail'] for r in SB if r['final'])

# (label, S cpt, S per-call us, P cpt, P per-call us)
rows_c = [
    ('compute submission call (per launch)', nlaunchS / NT, agg(SA, 'sub') / nlaunchS, 0.0, None),
    ('gap: submission return -> pass row start', nlaunchS / NT, agg(SA, 'pre') / nlaunchS, 0.0, None),
    ('device busy (pass row)', nlaunchS / NT, agg(SA, 'dev') / nlaunchS, nlaunchP / NT, agg(SB, 'dev') / nlaunchP),
    ('gap: within one op (between its launches)', ngapS / NT, agg(SA, 'intergap') / ngapS if ngapS else None,
     ngapP / NT, agg(SB, 'intergap') / ngapP if ngapP else None),
    ('gap: op tail, mid-graph', nmidS / NT, tmidS / nmidS if nmidS else None, nmidP / NT, tmidP / nmidP if nmidP else None),
    ('gap: op tail, graph-final (includes the graph boundary)', nfinS / NT, tfinS / nfinS if nfinS else None,
     nfinP / NT, tfinP / nfinP if nfinP else None),
]
for name, scpt, spc, pcpt, ppc in rows_c:
    stot = (spc * scpt / 1000) if spc is not None else 0.0
    ptot = (ppc * pcpt / 1000) if ppc is not None else 0.0
    print('| %s | 1 | %.1f | %s | %s | %s | %.1f | %s | %s |' %
          (name, scpt, fmt(spc), fmt(stot, 3), ('1' if pcpt else '0'), pcpt, fmt(ppc), fmt(ptot, 3)))
slotS = agg(SA, 'slot') / NT / 1000; slotP = agg(SB, 'slot') / NT / 1000
print('| **TOKEN WALL** (sum of the op slots) | 1 | %.1f | %s | **%.3f** | 1 | %.1f | %s | **%.3f** |'
      % (len(SA) / NT, fmt(slotS / len(SA) * 1000), slotS, len(SB) / NT, fmt(slotP / len(SB) * 1000), slotP))
sumS = sum((spc * scpt / 1000) if spc is not None else 0.0 for _, scpt, spc, _, _ in rows_c)
sumP = sum((ppc * pcpt / 1000) if ppc is not None else 0.0 for _, _, _, pcpt, ppc in rows_c)
check('(c) step rows sum to the token wall (shipped)', abs(sumS - slotS) < 1e-6, '%.3f vs %.3f' % (sumS, slotS))
check('(c) step rows sum to the token wall (pass)', abs(sumP - slotP) < 1e-6, '%.3f vs %.3f' % (sumP, slotP))

# ---- table d: every op class ----
print('\n## (d) Every op class, per op (means over the window)')
print('\nNo submissions on the pass route, so its submission and submission-return columns are "n/a". '
      '"gaps" = within-op gaps + tail; a graph-final row\'s tail includes the graph boundary.')
print('\n| op | ne | launches | n/token | chunks | graph-final | %s sub | %s pre | %s dev | %s gaps | %s total | %s sub | %s pre | %s dev | %s gaps | %s total | delta total |'
      % (S, S, S, S, S, P, P, P, P, P))
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
gS = group(SA); gP = group(SB)
rows_d = []
for key in gS:
    if key not in gP:
        continue
    xs = gS[key]; ys = gP[key]; n = len(xs)
    def m(recs, f):
        return sum(f(r) for r in recs) / n
    fin = sum(1 for r in xs if r['final']) / n
    rows_d.append((m(xs, lambda r: r['slot']), key, n, fin,
                   m(xs, lambda r: r['sub']), m(xs, lambda r: r['pre']), m(xs, lambda r: r['dev']),
                   m(xs, lambda r: r['intergap'] + r['tail']), m(xs, lambda r: r['slot']),
                   m(ys, lambda r: r['dev']), m(ys, lambda r: r['intergap'] + r['tail']), m(ys, lambda r: r['slot'])))
rows_d.sort(reverse=True)
print('\n%d classes.' % len(rows_d))
for slotv, (cls, ne, L), n, fin, ss, sp, sd, sg, st, pd_, pg, pt in rows_d:
    print('| %s | %d | %d | %.1f | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | n/a | n/a | %.2f | %.2f | %.2f | %+.2f |'
          % (cls, ne, L, n / NT, chunk_set(gS[(cls, ne, L)]), ('%.0f%%' % (100 * fin)),
             ss, sp, sd, sg, st, pd_, pg, pt, pt - st))

# ---- table e: gate/up by launch, this arm ----
print('\n## (e) Gate/up components at THIS arm\'s partition count')
print('\n| op | level | chunks | %s sub | %s pre | %s dev | %s gaps | %s total | %s sub | %s pre | %s dev | %s gaps | %s total | delta |'
      % (S, S, S, S, S, P, P, P, P, P))
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for cls, ne in (('MUL_MAT ffn_up', 17408), ('MUL_MAT ffn_gate', 17408)):
    key = next((k for k in gS if k[0] == cls and k[1] == ne), None)
    if key is None:
        continue
    xs = gS[key]; ys = gP[key]
    for li in range(len(xs[0]['launches'])):
        def ml(recs, f, li=li):
            return mean([f(r['launches'][li]) for r in recs])
        print('| %s | launch %d | %d | %s | %s | %.2f | n/a | n/a | n/a | n/a | %.2f | n/a | n/a | n/a |'
              % (cls, li, xs[0]['launches'][li]['chunks'], fmt(ml(xs, lambda v: v['sub'])),
                 fmt(ml(xs, lambda v: v['pre'])), ml(xs, lambda v: v['dev']), ml(ys, lambda v: v['dev'])))
    ss = sum(r['sub'] for r in xs) / len(xs); sp = sum(r['pre'] for r in xs) / len(xs)
    sd = sum(r['dev'] for r in xs) / len(xs); sg = sum(r['intergap'] + r['tail'] for r in xs) / len(xs)
    st = sum(r['slot'] for r in xs) / len(xs)
    pd_ = sum(r['dev'] for r in ys) / len(ys); pg = sum(r['intergap'] + r['tail'] for r in ys) / len(ys)
    pt = sum(r['slot'] for r in ys) / len(ys)
    print('| %s | **op** | %s | %.2f | %.2f | %.2f | %.2f | **%.2f** | n/a | n/a | %.2f | %.2f | **%.2f** | %+.2f |'
          % (cls, chunk_set(xs), ss, sp, sd, sg, st, pd_, pg, pt, pt - st))

print('\n## Checks (collected across all tables above)')
for ok, name, detail, fatal in CHECKS:
    tag = 'PASS' if ok else ('MISMATCH' if not fatal else 'FAIL')
    print('- %s: %s%s' % (tag, name, (' -- ' + detail) if detail else ''))

print('\n## Check summary')
nfail = sum(1 for ok, n, d, fatal in CHECKS if (not ok) and fatal)
nmis = sum(1 for ok, n, d, fatal in CHECKS if (not ok) and not fatal)
print('%d checks, %d hard failures, %d reported mismatches.' % (len(CHECKS), nfail, nmis))
for ok, n, det, fatal in CHECKS:
    if not ok:
        print('  %s: %s -- %s' % ('FAIL' if fatal else 'MISMATCH', n, det))
sys.exit(1 if nfail else 0)
