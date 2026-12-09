#!/usr/bin/env python3
# h1327_parts_totals.py -- per-token totals of one shipped/pass arm pair on the one-op-per-pass carrier
# (section 8.3 of agent-plans/llama.cpp/gaudi/decode-optimization-phase2.md): device busy, host enqueue,
# driver submission and wait calls, passes and chunks per token. Read-only over fetched CSVs.
#
#   python -I h1327_parts_totals.py <log dir> <shipped arm> <pass arm>
#
# The window is token rows 1..32 of the profile CSV (31 tokens).
import sys, csv, collections
d, S, P = sys.argv[1], sys.argv[2], sys.argv[3]
def load(arm):
    rows = [r for r in csv.reader(open('%s/%s_prof.csv' % (d, arm), newline='', encoding='utf-8', errors='replace')) if r and len(r) >= 7]
    tok = [float(r[2]) for r in rows if r[0] == 'token']; t0, t1 = tok[1], tok[32]
    O = [r for r in rows if r[0] == 'op' and t0 <= float(r[2]) < t1]
    PR = [r for r in rows if r[0] == 'pass' and t0 <= float(r[2]) < t1]
    API = [r for r in rows if r[0] == 'api' and t0 <= float(r[2]) < t1]
    G = [r for r in rows if r[0] == 'graph' and t0 <= float(r[2]) < t1]
    n = 31.0
    dev = sum(float(r[3]) for r in PR) / n
    enq = sum(float(r[3]) for r in O) / n
    sub = sum(float(r[3]) for r in API if r[1] == 'hlthunk_command_submission') / n
    nsub = sum(1 for r in API if r[1] == 'hlthunk_command_submission') / n
    wait = sum(float(r[3]) for r in API if r[1] == 'hlthunk_wait_for_cs') / n
    nwait = sum(1 for r in API if r[1] == 'hlthunk_wait_for_cs') / n
    chunks = sum(int(r[5]) for r in PR) / n
    nop = sum(int(r[4]) for r in PR) / n
    return dict(dev=dev, enq=enq, sub=sub, nsub=nsub, wait=wait, nwait=nwait, chunks=chunks, nop=nop, npass=len(PR) / n)
a, b = load(S), load(P)
print('%-6s pass/tok %6.1f ops/pass %5.2f chunks/tok %8.1f | device %6.2f ms | op enqueue %6.2f ms | submission %6.2f ms (%6.1f calls) | wait_for_cs %6.2f ms (%6.1f calls)'
      % (S, a['npass'], a['nop'] / a['npass'], a['chunks'], a['dev'] / 1000, a['enq'] / 1000, a['sub'] / 1000, a['nsub'], a['wait'] / 1000, a['nwait']))
print('%-6s pass/tok %6.1f ops/pass %5.2f chunks/tok %8.1f | device %6.2f ms | op enqueue %6.2f ms | submission %6.2f ms (%6.1f calls) | wait_for_cs %6.2f ms (%6.1f calls)'
      % (P, b['npass'], b['nop'] / b['npass'], b['chunks'], b['dev'] / 1000, b['enq'] / 1000, b['sub'] / 1000, b['nsub'], b['wait'] / 1000, b['nwait']))
print('       P-S: device %+.2f ms | enqueue %+.2f ms | submission %+.2f ms | wait %+.2f ms' % ((b['dev'] - a['dev']) / 1000, (b['enq'] - a['enq']) / 1000, (b['sub'] - a['sub']) / 1000, (b['wait'] - a['wait']) / 1000))
