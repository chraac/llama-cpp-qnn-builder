#!/usr/bin/env python3
# h1327_parts_steps.py -- the per-launch step table of the scal pass against the shipped route on the
# ONE-OP-PER-PASS carrier, at one value of GGML_GAUDI_Q4_DECODE_PARTS (section 8.3 of
# agent-plans/llama.cpp/gaudi/decode-optimization-phase2.md). Uses the mapping of h1327_per_op_map.py.
# Read-only over fetched logs and CSVs.
#
#   python -I h1327_parts_steps.py <tool dir> <log dir> <shipped arm> <pass arm> [--all]
#
# Without --all it prints the gate/up launches only (ffn_gate, ffn_up); with it, every (op, ne, launch).
# Columns: host enqueue of the op, the driver submission call and its gap to the device row (shipped only),
# the device span, and the same on the pass. The device span on the shipped route is submission -> completion
# of that command stream; launches are serialised there (the next submission starts when the previous ends).
# The mapping is checked on every run: (ops, chunks) of each launch against its pass row, and the sequence
# between the two arms.
import sys, csv, collections, importlib.util
tool_dir, d, S, P = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ALL = '--all' in sys.argv
spec = importlib.util.spec_from_file_location('map', tool_dir + '/h1327_per_op_map.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

def arms(arm):
    ops = M.parse(d, arm)
    rows = [r for r in csv.reader(open('%s/%s_prof.csv' % (d, arm), newline='', encoding='utf-8', errors='replace'))
            if r and len(r) >= 7]
    O = [r for r in rows if r[0] == 'op']; PR = [r for r in rows if r[0] == 'pass']
    API = [r for r in rows if r[0] == 'api']
    G = [r for r in rows if r[0] == 'graph']
    lastflag = [False] * len(O); oi = 0
    for gr in G:
        a = float(gr[2]); b = a + float(gr[3]); lastj = -1
        while oi < len(O) and float(O[oi][2]) < b:
            lastj = oi; oi += 1
        if lastj >= 0:
            lastflag[lastj] = True
    asg, info = M.assign(ops, lastflag)
    if asg is None:
        print(arm, 'MAPPING FAILED', info); sys.exit(1)
    tok = [float(r[2]) for r in rows if r[0] == 'token']; t0, t1 = tok[1], tok[32]
    flat = []
    for i, (typ, node, ne, pl) in enumerate(ops):
        for (li, a, b) in asg[i]:
            flat.append((i, li, a, b))
    chk = sum(1 for k, (i, li, a, b) in enumerate(flat) if int(PR[k][4]) == a and int(PR[k][5]) == b)
    out = []; ap = 0
    for k, (i, li, a, b) in enumerate(flat):
        pr = PR[k]; op = O[i]
        pt0 = float(pr[2]); pd = float(pr[3]); ot0 = float(op[2]); od = float(op[3])
        while ap < len(API) and float(API[ap][2]) + float(API[ap][3]) < pt0 - 60.0:
            ap += 1
        if not (t0 <= ot0 < t1):
            continue
        sub = 0.0; nsub = 0; subgap = 0.0; j = ap
        while j < len(API) and float(API[j][2]) <= pt0 + pd:
            nm = API[j][1]; e = float(API[j][2]) + float(API[j][3])
            if nm == 'hlthunk_command_submission' and e <= pt0 + 1.0 and pt0 - e < 20.0:
                sub += float(API[j][3]); nsub += 1; subgap = pt0 - e
            j += 1
        out.append(dict(cls='%s %s' % (ops[i][0], ops[i][1]), ne=ops[i][2], li=li, chunks=b, op=od, gap=pt0 - (ot0 + od),
                        sub=sub if nsub else None, subgap=subgap if nsub else None, dev=pd, nsub=nsub))
    return out, (len(flat), len(PR), chk, len(ops), len(O))

A, ca = arms(S); B, cb = arms(P)
print('%s: launches %d pass rows %d (ops,chunks) match %d | op lines %d op rows %d' % (S, ca[0], ca[1], ca[2], ca[3], ca[4]))
print('%s: launches %d pass rows %d (ops,chunks) match %d | op lines %d op rows %d' % (P, cb[0], cb[1], cb[2], cb[3], cb[4]))
if len(A) != len(B):
    print('LENGTH MISMATCH'); sys.exit(1)
nt = 31.0
groups = collections.OrderedDict(); mis = 0
for x, y in zip(A, B):
    if x['cls'] != y['cls'] or x['li'] != y['li'] or x['chunks'] != y['chunks']:
        mis += 1
    groups.setdefault((x['cls'], x['ne'], x['li']), []).append((x, y))
print('S/P sequence or chunk mismatches: %d' % mis)
print('%-16s %5s %2s %6s %5s | %7s %8s %7s %8s | %7s %7s %8s | %8s' %
      ('op', 'ne', '#', 'n/tok', 'chunk', 'S enq', 'S submit', 'S->dev', 'S device', 'P enq', 'P->dev', 'P device', 'P-S dev'))
tot = 0.0
for key, lst in groups.items():
    cls, ne, li = key
    if not ALL and 'ffn_up' not in cls and 'ffn_gate' not in cls:
        continue
    n = len(lst)
    def mean(f, side): return sum(f(t[side]) for t in lst) / n
    subs = [t[0]['sub'] for t in lst if t[0]['sub'] is not None]
    print('%-16s %5d %2d %6.1f %5.1f | %7.2f %8.2f %7.2f %8.2f | %7.2f %7.2f %8.2f | %+8.2f' %
          (cls, ne, li, n / nt, mean(lambda x: x['chunks'], 0), mean(lambda x: x['op'], 0),
           (sum(subs) / len(subs)) if subs else float('nan'), mean(lambda x: x['gap'], 0), mean(lambda x: x['dev'], 0),
           mean(lambda x: x['op'], 1), mean(lambda x: x['gap'], 1), mean(lambda x: x['dev'], 1),
           mean(lambda x: x['dev'], 1) - mean(lambda x: x['dev'], 0)))
