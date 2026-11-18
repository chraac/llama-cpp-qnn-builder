#!/usr/bin/env python3
"""h482 - the prefill curve's top, the attention term, and the pp1024 packet.

Everything is read from files already on disk: no card, no build, no model
load.  The four measured points come from h447's sweep2 log; the attention
decomposition comes from the h442 pp512 profile CSV plus its scheduler split
dump (GGML_SCHED_DEBUG=2), with pp128/pp32 profiles and the h447 pp512 profile
as scaling arms and a cross-check.

  sweep    h447_sweep2.b4baab5fc.log       pp32/128/256/512 t/s (one process)
  prof512  h442_prof512.2af5e2d14.{csv,log}
  prof128  h442_prof128.2af5e2d14.{csv,log}
  pp32     h435_pp32.2af5e2d14.csv + h435_prof_pp32.2af5e2d14.log
  xcheck   h447_prof512.b4baab5fc.csv      (no split dump: fixed split shape)

The profile CSV's `graph` spans are one GAUDI scheduler split each; the host
time between two of them is the CPU split that sits there.  The attention
tower is the CPU split `CONT+MUL_MAT+SOFT_MAX+MUL_MAT+CONT+CONT+SIGMOID`, so
its gap is located by mapping the split dump's index onto the graph-call
index (CPU split s follows GAUDI split s-1 = graph call (s-2)/2).  Inside that
gap the only per-op quantities the CSV carries are the copies: the split's one
d2h input (Qcur_full, O(n)) is measurable; the six CPU ops are not.  When the
per-op shares cannot be separated, one bucket is printed marked
"not measured" -- never reconstructed.

Usage:  prefill_curve.py [--root <builder>] [--sweep <log>] [--prof512 <csv>]
        prefill_curve.py --check [--sweep <log>]     # the reproducibility gate (h491)

`--check` reads only the sweep log and compares the four pp points against the
pin below; it prints the report only, never the decomposition.  Exit 0 = all
four inside their bands, 2 = a point outside its band or an input that cannot
be read (named, never a silent pass).
"""

import csv
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
LOGS = os.path.join(ROOT, 'run_logs', 'gaudi', 'device')

SWEEP = os.path.join(LOGS, 'h447_sweep2.b4baab5fc.log')
PROF512 = os.path.join(LOGS, 'h442_prof512.2af5e2d14.csv')
PROF128 = os.path.join(LOGS, 'h442_prof128.2af5e2d14.csv')
PP32 = os.path.join(LOGS, 'h435_pp32.2af5e2d14.csv')
PP32_LOG = os.path.join(LOGS, 'h435_prof_pp32.2af5e2d14.log')
XCHECK = os.path.join(LOGS, 'h447_prof512.b4baab5fc.csv')

TOWER_OPS = ('CONT', 'MUL_MAT', 'SOFT_MAX', 'MUL_MAT', 'CONT', 'CONT', 'SIGMOID')


# ---------------------------------------------------------------- input ---

def read_profile(path):
    """-> list of (kind, name, t0_us, dur_us, a, b, c)."""
    rows = []
    with open(path, encoding='utf-8', errors='replace') as f:
        header = f.readline().strip()
        if not header.startswith('kind,name,'):
            raise SystemExit(f'{path}: not a gaudi profile (first line {header[:40]!r})')
        for line in f:
            parts = line.rstrip('\n').split(',')
            if len(parts) != 7:
                continue
            try:
                rows.append((parts[0], parts[1], float(parts[2]), float(parts[3]),
                             int(float(parts[4])), int(float(parts[5])), int(float(parts[6]))))
            except ValueError:
                continue
    return rows


TOKEN_RE = re.compile(r'## SPLIT #(\d+): (\w+) # (\d+) inputs|'
                      r'node #\s*(\d+) \(\s*(\w+)\):')
NODE_RE = re.compile(r'^\s*node #\d+ \(\s*(\w+)\):.*?\(\s*([\d.]+)([KM]?)\)')


def read_split_dump(path):
    """-> (graphs, cpu_splits) where cpu_splits are (split_index, [ops])."""
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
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
    if not graphs:
        raise SystemExit(f'{path}: no "## SPLIT" lines (run with -v / -lv 5?)')
    sel = graphs[-1]
    cpu = [(i, s['ops']) for i, s in enumerate(sel) if s['backend'] == 'CPU']
    return sel, cpu


def tower_split_nodes(log_path):
    """The last dump's tower split -> [(op, printed_size), ...]."""
    with open(log_path, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    starts = [i for i, l in enumerate(lines) if l.startswith('## SPLIT #0:')]
    if not starts:
        return []
    blocks = []
    cur = None
    for line in lines[starts[-1]:]:
        if line.startswith('## SPLIT #'):
            cur = []
            blocks.append(cur)
            continue
        m = NODE_RE.match(line)
        if m and cur is not None:
            cur.append((m.group(1), m.group(2) + m.group(3)))
    for block in blocks:
        if any(op == 'SOFT_MAX' for op, _ in block):
            return block
    return []


def hparam(log_path, key):
    pat = re.compile(r'kv\s+\d+:\s+' + re.escape(key) + r'\s+\w+\s+=\s+(\d+)')
    with open(log_path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = pat.search(line)
            if m:
                return int(m.group(1))
    return None


# ----------------------------------------------------------------- math ---

def solve(a, b):
    """Gaussian elimination for a small dense system (no numpy)."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                for c in range(i, n + 1):
                    m[r][c] -= f * m[i][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def invert(a):
    n = len(a)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        d = m[i][i]
        m[i] = [x / d for x in m[i]]
        for r in range(n):
            if r != i:
                f = m[r][i]
                m[r] = [m[r][c] - f * m[i][c] for c in range(2 * n)]
    return [row[n:] for row in m]


def lstsq(xs, ys, deg):
    """-> (coef, pred, resid, se, sigma2); coef[k] multiplies x**k."""
    n = len(xs)
    k = deg + 1
    xtx = [[sum(x ** (i + j) for x in xs) for j in range(k)] for i in range(k)]
    xty = [sum(y * x ** i for x, y in zip(xs, ys)) for i in range(k)]
    coef = solve(xtx, xty)
    pred = [sum(coef[j] * x ** j for j in range(k)) for x in xs]
    resid = [y - p for y, p in zip(ys, pred)]
    rss = sum(r * r for r in resid)
    dof = n - k
    sigma2 = rss / dof if dof > 0 else float('nan')
    inv = invert(xtx)
    se = [(sigma2 * inv[i][i]) ** 0.5 if sigma2 == sigma2 else float('nan') for i in range(k)]
    return coef, pred, resid, se, sigma2


# --------------------------------------------------------- decomposition ---

def union_len(intervals):
    if not intervals:
        return 0.0
    iv = sorted(intervals)
    total = 0.0
    c0, c1 = iv[0]
    for a, b in iv[1:]:
        if a > c1:
            total += c1 - c0
            c0, c1 = a, b
        else:
            c1 = max(c1, b)
    return total + (c1 - c0)


def timed_iteration(graphs, expect=None):
    """The last full prefill iteration (the first one carries the load)."""
    if expect and len(graphs) >= expect:
        return graphs[-expect:]
    return graphs


def decompose(csv_path, log_path, expect=305):
    rows = read_profile(csv_path)
    graphs = sorted((r for r in rows if r[0] == 'graph'), key=lambda r: r[2])
    if not graphs:
        raise SystemExit(f'{csv_path}: no graph spans')
    g = timed_iteration(graphs, expect)
    t0 = g[0][2]
    t1 = g[-1][2] + g[-1][3]
    window = t1 - t0

    if log_path and os.path.exists(log_path):
        _sel, cpu = read_split_dump(log_path)
        tower_calls = [(s - 2) // 2 for s, ops in cpu if 'SOFT_MAX' in ops]
        ops = next(op for s, op in cpu if 'SOFT_MAX' in op)
    else:
        # fixed graph shape: 16 towers, one every 19 GAUDI splits, after call 18
        tower_calls = [18 + 19 * k for k in range(16)]
        ops = list(TOWER_OPS)

    psp = [(r[2], r[2] + r[3]) for r in rows if r[0] == 'pass' and r[2] < t1 and r[2] + r[3] > t0]
    graph_u = union_len([(r[2], r[2] + r[3]) for r in g])
    pass_u = union_len(psp)
    outside = window - graph_u
    pass_out = union_len([(r[2], r[2] + r[3]) for r in g] + psp) - graph_u

    gate = deferred = d2h = d2h_bytes = 0.0
    copies = 0
    d2h_sizes = set()
    for k in tower_calls:
        if k + 1 >= len(g):
            continue
        gap0 = g[k][2] + g[k][3]
        gap1 = g[k + 1][2]
        gate += gap1 - gap0
        ov = [(max(a, gap0), min(b, gap1)) for a, b in psp if a < gap1 and b > gap0]
        deferred += union_len([(a, b) for a, b in ov if b > a])
        for r in rows:
            if r[0] == 'copy' and r[5] == 1 and r[2] < gap1 and r[2] + r[3] > gap0:
                d2h += r[3]
                d2h_bytes += r[4]
                copies += 1
                d2h_sizes.add(r[4])
    host = gate - deferred
    return {
        'window': window, 'graph_u': graph_u, 'pass_u': pass_u,
        'host_gaps': outside - pass_out, 'gaps': gate, 'deferred': deferred,
        'host': host, 'd2h_ms': d2h, 'd2h_bytes': d2h_bytes, 'copies': copies,
        'd2h_sizes': sorted(d2h_sizes), 'residual': host - d2h,
        'tower_calls': tower_calls, 'ops': ops,
    }


# ------------------------------------------------------------------ main ---

def ms(x):
    return x / 1000.0


POINTS_RE = re.compile(r'\|\s*pp(\d+)\s*\|\s*([\d.]+)\s*\u00b1\s*([\d.]+)\s*\|')


def read_sweep_points(path):
    """-> ([(n, t/s, printed band)] sorted by n, rev) from a llama-bench log."""
    pts = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = POINTS_RE.search(line)
            if m:
                pts.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    pts.sort()
    rev = '?'
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.search(r'build: (\w+)', line)
            if m:
                rev = m.group(1)
    return pts, rev


def fmt_mib(n):
    return f'{n / 1048576.0:.3f} MiB'


def section_points(sweep):
    pts, rev = read_sweep_points(sweep)
    print(f'## item 0 - the curve (source {os.path.basename(sweep)}, rev {rev})')
    if len(pts) != 4:
        raise SystemExit(f'{sweep}: expected four pp rows, found {len(pts)}')
    ns = [p[0] for p in pts]
    wall = [1000.0 * p[0] / p[1] for p in pts]           # ms per prefill
    band = [1000.0 * p[0] * p[2] / p[1] ** 2 for p in pts]  # ms band
    print(f'  {"n":>4} {"t/s":>8} {"band":>7} {"ms/prefill":>11} {"band ms":>8}')
    for p, w, b in zip(pts, wall, band):
        print(f'  {p[0]:4d} {p[1]:8.2f} {p[2]:7.2f} {w:11.2f} {b:8.2f}')

    fits = {}
    for deg in (1, 2):
        coef, pred, resid, se, _ = lstsq(ns, wall, deg)
        fits[deg] = (coef, se)
        print(f'\n  a + b*n{" + c*n^2" if deg == 2 else ""}: '
              + '  '.join(f'{"abc"[k]}={coef[k]:.6g} ms' + ('/col' if k == 1 else '/col^2' if k == 2 else '')
                          for k in range(deg + 1)))
        print(f'  {"n":>4} {"pred ms":>10} {"obs ms":>10} {"resid ms":>10} {"resid %":>9}')
        for i, x in enumerate(ns):
            print(f'  {x:4d} {pred[i]:10.2f} {wall[i]:10.2f} {resid[i]:+10.2f} '
                  f'{100.0 * resid[i] / wall[i]:+8.2f}%')
        a = coef[0]
        b = coef[1]
        c = coef[2] if deg == 2 else 0.0
        marg = -a / 512.0 ** 2 + c
        print(f'  marginal token at 512: d(ms/token)/dn = {marg:+.7f} ms/col '
              f'({1000 * marg:+.3f} us/col)')

    c = fits[2][0][2]
    se_c = fits[2][1][2]
    a = fits[2][0][0]
    se_a = fits[2][1][0]
    print(f'\n  quadratic curvature c = {c:+.6g} +/- {se_c:.3g} ms/col^2 '
          f'(|c|/se = {abs(c) / se_c:.2f})')
    if c > 0:
        print(f'  knee at sqrt(a/c) = {math.sqrt(a / c):.0f} columns')
    else:
        print('  c < 0: per-token time still falling; no knee in the measured sign')
        for sig in (1, 2):
            cu = c + sig * se_c
            if cu > 0:
                lo = math.sqrt(max(a - se_a, 0.0) / cu)
                hi = math.sqrt((a + se_a) / cu)
                print(f'  if c were +{sig} sigma ({cu:.4g}): knee {lo:.0f}-{hi:.0f} columns')
    lin512 = fits[1][0][0] + fits[1][0][1] * 512
    quad512 = sum(fits[2][0][k] * 512 ** k for k in range(3))
    print(f'  at 512 the two fits give {lin512:.1f} vs {quad512:.1f} ms '
          f'({100 * abs(lin512 - quad512) / lin512:.2f}% apart; measured band +/-{band[-1]:.1f} ms)')
    print('  -> the fits are indistinguishable at 512; the top is NOT MEASURED PAST 512')
    return ns, wall, band, fits


def section_attention(profiles, primary_csv):
    print('\n## item 1 - the attention tower at pp512 (host-side CPU split)')
    print(f'  {"source":>8} {"window ms":>10} {"gap ms":>9} {"deferred":>9} {"host ms":>9} '
          f'{"host %":>7} {"d2h n":>6} {"d2h ms":>8} {"d2h MB":>8} {"d2h %":>7} '
          f'{"residual ms":>12} {"residual %":>10}')
    for label, csv_path, log_path, expect in profiles:
        d = decompose(csv_path, log_path, expect)
        w = d['window']
        print(f'  {label:>8} {ms(w):10.1f} {ms(d["gaps"]):9.1f} {ms(d["deferred"]):9.1f} '
              f'{ms(d["host"]):9.1f} {100 * d["host"] / w:7.2f} {d["copies"]:6d} '
              f'{ms(d["d2h_ms"]):8.2f} {d["d2h_bytes"] / 1e6:8.2f} '
              f'{100 * d["d2h_ms"] / w:7.2f} {ms(d["residual"]):12.1f} '
              f'{100 * d["residual"] / w:10.2f}')
    d = decompose(primary_csv, primary_csv.replace('.csv', '.log'), 305)
    print(f'\n  the pp512 tower split ({len(d["ops"])} ops, 16 towers per prefill): '
          + '+'.join(d['ops']))
    print('  per-op share: NOT MEASURED -- the split dump carries op names and plane sizes,')
    print('  the profile CSV carries no per-CPU-op span; the seven CPU ops are one bucket.')
    nodes = tower_split_nodes(primary_csv.replace('.csv', '.log'))
    if nodes:
        print('  op inventory from the pp512 dump (printed plane sizes, not times):')
        for op, size in nodes:
            print(f'    {op:10} output {size:>7}')


def section_extrapolation(ns, wall, fits):
    print('\n## item 2 - what pp1024 would be (EXTRAPOLATION, not a predicted t/s)')
    a, b = fits[1][0][:2]
    c_tower = 0.000477  # ms/col^2, h442's fit (+477 us/col^2); refit 0.000478
    w_lin = a + b * 1024
    w_q = w_lin + c_tower * 1024 ** 2
    print(f'  (a) linear law W(n)=a+b*n: W(1024) = {a:.2f} + {b:.4f}*1024 = {w_lin:.1f} ms '
          f'-> {1000 * 1024 / w_lin:.2f} t/s')
    print(f'  (b) law + tower quadratic (+{c_tower:.6f} ms/col^2 = {1000 * c_tower:.3f} us/col^2): '
          f'+{c_tower * 1024 ** 2:.1f} ms = {w_q:.1f} ms -> {1000 * 1024 / w_q:.2f} t/s')
    print(f'  the two forms differ by {c_tower * 1024 ** 2:.1f} ms '
          f'({100 * c_tower * 1024 ** 2 / w_lin:.2f}% of (a), '
          f'{100 * c_tower * 1024 ** 2 / w_q:.2f}% of (b))')
    quad = sum(fits[2][0][k] * 1024 ** k for k in range(3))
    print(f'  (c) the four-point quadratic fit itself: W(1024) = {quad:.1f} ms '
          f'-> {1000 * 1024 / quad:.2f} t/s (concave: c < 0)')
    ff = hparam(PROF512.replace('.csv', '.log'), 'qwen35.feed_forward_length') or 17408
    plane = (ff // 32) * 1024 * 4
    print(f'  the failing scratch: ({ff}/32) x 1024 x 4 = '
          f'{ff // 32} x 1024 x 4 = {plane:,} B ({fmt_mib(plane)})')
    print(f'    = 2 (double buffer) x ({ff}/32) x 512 (-ub) x 4 B; one of ten size-keyed')
    print('      scratch allocs, identical at pp512 and pp1024 (h455) -- not a pp1024 property')


def section_packet(fits):
    print('\n## item 3 - the pp1024 packet (a later card lane, one 27B load)')
    print('  ./llama-bench -m models/Qwen3.8-27B-q4.gguf -p 1024 -n 0 -ngl 99 '
          '-nkvo 1 -r 2 -lm dio')
    print('  existing point: h455 trace1024, rev b4baab5fc: pp1024 100.56 +/- 0.00 t/s')
    ws = 1000.0 * 1024 / 100.56
    a, b = fits[1][0][:2]
    w_lin = a + b * 1024
    w_tow = w_lin + 0.000477 * 1024 ** 2
    print(f'    (W = {ws:.1f} ms; the linear form predicts {w_lin:.1f} ms, '
          f'{100 * (w_lin - ws) / ws:+.2f}% vs the point; law+tower predicts '
          f'{w_tow:.1f} ms, {100 * (w_tow - ws) / ws:+.2f}%)')
    print('  allocation arithmetic:')
    print('    pool 96,768 MiB = 126 x 768 MiB pages; every alloc rounds up to one page')
    print('    one launcher = 14 pages (13 kernel ELFs + LUT arena); h455 item 1 pooled it to 1 per fd')
    print('    single context: model 19 + repack ~19 + launcher 1 (pooled; 14 pre-pool)')
    print('      + 10 scratch sizes = ~49 of 126 pages pooled (~62 pre-pool)')
    print('    ten scratch sizes: 1,280 / 4,352 / 10,240 / 34,816 / 655,360 / 786,432 /')
    print('      2,228,224 / 5,242,880 / 6,291,456 / 17,825,792 B  (one page each)')


# ------------------------------------------------ the reproducibility pin ---
#
# h491: the four points and their bands are pinned HERE as constants, on
# purpose.  A check that reads its own expected value -- or its own +/- --
# out of the log it is checking passes any perturbation of that log.  The
# bands are the +/- h447 printed next to each mean, in t/s.
CURVE_PIN = ((32, 73.87, 0.27), (128, 90.66, 0.44),
             (256, 100.18, 0.78), (512, 104.03, 1.23))


def check_curve(sweep):
    """--check: the four prefill points reproduce inside their pinned bands.

    Exit 0 = all four inside; 2 = a point outside its band, a missing or
    ambiguous point, or an input that cannot be read (always named).
    """
    if not os.path.exists(sweep):
        print(f'prefill_curve: {sweep}: missing input (the pinned sweep log)',
              file=sys.stderr)
        return 2
    try:
        pts, rev = read_sweep_points(sweep)
    except OSError as exc:
        print(f'prefill_curve: {sweep}: cannot read ({exc})', file=sys.stderr)
        return 2

    by_n = {}
    for n, t, b in pts:
        by_n.setdefault(n, []).append((t, b))
    print(f'## check - the four prefill points (source {os.path.basename(sweep)}, '
          f'rev {rev})')
    print(f'  {"n":>4} {"pinned":>8} {"band":>6} {"measured":>9} {"delta":>8} '
          f'{"ms/prefill":>11} {"verdict":>8}')
    ok = True
    for n, ref_t, ref_b in CURVE_PIN:
        rows = by_n.get(n, [])
        if len(rows) != 1:
            why = 'MISSING' if not rows else 'AMBIGUOUS'
            print(f'  {n:4d} {ref_t:8.2f} {ref_b:6.2f} {"--":>9} {"--":>8} '
                  f'{"--":>11} {why:>8}  ({len(rows)} pp{n} row(s) in the log)')
            ok = False
            continue
        t, printed_band = rows[0]
        d = t - ref_t
        good = abs(d) <= ref_b
        ok = ok and good
        note = '' if abs(printed_band - ref_b) < 1e-9 else \
            f'  (log prints +/-{printed_band:.2f}, pin is +/-{ref_b:.2f})'
        print(f'  {n:4d} {ref_t:8.2f} {ref_b:6.2f} {t:9.2f} {d:+8.2f} '
              f'{1000.0 * n / t:11.2f} {"PASS" if good else "MISS":>8}{note}')
    extra = sorted(set(by_n) - {p[0] for p in CURVE_PIN})
    if extra:
        print(f'  unexpected pp row(s) {extra} -- the input is not the pinned sweep')
        ok = False
    if ok:
        print('  -> the four points reproduce inside their bands')
        return 0
    print('  -> a point is outside its band: the curve is not reproducible')
    return 2


def main(argv):
    root = argv[argv.index('--root') + 1] if '--root' in argv else None
    logs = os.path.join(root, 'run_logs', 'gaudi', 'device') if root else LOGS

    def pick(flag, default):
        return argv[argv.index(flag) + 1] if flag in argv else default

    sweep = pick('--sweep', os.path.join(logs, os.path.basename(SWEEP)))
    prof = pick('--prof512', os.path.join(logs, os.path.basename(PROF512)))

    def p(name, default):
        return os.path.join(logs, name) if root else default

    if '--check' in argv:
        return check_curve(sweep)

    ns, wall, band, fits = section_points(sweep)
    profiles = [
        ('pp512', prof, prof.replace('.csv', '.log'), 305),
        ('pp128', p('h442_prof128.2af5e2d14.csv', PROF128),
         p('h442_prof128.2af5e2d14.log', PROF128.replace('.csv', '.log')), 305),
        ('pp32', p('h435_pp32.2af5e2d14.csv', PP32),
         p('h435_prof_pp32.2af5e2d14.log', PP32_LOG), 305),
        ('512x', p('h447_prof512.b4baab5fc.csv', XCHECK), None, 305),
    ]
    section_attention(profiles, prof)
    section_extrapolation(ns, wall, fits)
    section_packet(fits)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
