#!/usr/bin/env python3
"""h1477psram_summary.py -- offline summary + pre-registered verdict for the
h1477 Q8 pair/SRAM falsifier rung.

Reads record_<arm>.txt files under --out-root (written by
h1477psram_launch.sh) and the raw logs they point at. Prints:
  * preflight / correctness summary (verify PASS lines, resets, faults, gates)
  * per (shape, w, n_tok) 3-way table: chain_hbm / pair_hbm / pair_sram pass1,
    pass2 medians, means, and % deltas (pair_sram vs chain_hbm, pair_hbm vs
    chain_hbm, pair_sram vs pair_hbm), plus the cast-inside chain control
  * the pre-registered verdict: PROCEED / CLOSE with each bar's numbers.

Pre-registered rule (fixed before the card run):
  correctness: every verify arm gate PASS with 7 PASS lines, 0 FAIL; every arm
    rc=0/gate PASS, reset baseline unchanged, 0 fault lines.
  primary widths: 17408x5120 -> w=2048; 5120x17408 -> w=512 (secondary width
    17408x5120 w=512 is context only).
  bar A: at n_tok=32, mean of the 2 passes' pair_sram medians <= 0.90 *
    chain_hbm mean (>= 10 % faster) on BOTH shapes.
  bar B: at n_tok=512, pair_sram mean <= chain_hbm mean (not slower) on BOTH
    shapes.
"""
import argparse
import os
import re
import sys

ARM_RE = re.compile(
    r'^(\d+)x(\d+)_w(\d+)_nt(\d+)_(v2|v512|p1|p2|c1)_(verify|chain_hbm|chain|pair_hbm|pair_sram)$')


def parse_record(path):
    rec = {}
    with open(path, 'r', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n').replace('\r', '')
            if '=' in line:
                k, v = line.split('=', 1)
                rec[k] = v
    return rec


def parse_time_lines(raw):
    """Return list of dict fields for [PROF TIME] lines in the raw log."""
    out = []
    try:
        with open(raw, 'r', errors='replace') as f:
            for line in f:
                line = line.replace('\r', '').rstrip('\n')
                if line.startswith('[PROF TIME]'):
                    d = {}
                    for tok in line.split()[1:]:
                        if '=' in tok:
                            k, v = tok.split('=', 1)
                            d[k] = v
                    out.append(d)
    except OSError:
        pass
    return out


def parse_verify_lines(raw):
    res = []
    try:
        with open(raw, 'r', errors='replace') as f:
            for line in f:
                line = line.replace('\r', '').rstrip('\n')
                if line.startswith('[PROF VERIFY]'):
                    res.append(line)
    except OSError:
        pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--rev', default='')
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--warmup', type=int, default=5)
    args = ap.parse_args()

    recs = []
    for name in sorted(os.listdir(args.out_root)):
        if name.startswith('record_') and name.endswith('.txt'):
            rec = parse_record(os.path.join(args.out_root, name))
            m = ARM_RE.match(rec.get('arm', ''))
            if not m:
                continue
            rec['N_i'] = int(m.group(1))
            rec['K_i'] = int(m.group(2))
            rec['W_i'] = int(m.group(3))
            rec['nt_i'] = int(m.group(4))
            rec['tag'] = m.group(5)
            rec['label'] = m.group(6)
            rec['shape'] = f"{m.group(1)}x{m.group(2)}"
            recs.append(rec)

    print(f"h1477psram summary: {len(recs)} records under {args.out_root}"
          + (f" (rev {args.rev})" if args.rev else ""))

    # ---- correctness / gate summary -------------------------------------
    bad = []
    resets = []
    faults = 0
    ver_pass = 0
    ver_fail = 0
    for r in recs:
        arm = r['arm']
        if r.get('rc') != '0' or r.get('gate_rc') != '0':
            bad.append(f"{arm}: rc={r.get('rc')} gate_rc={r.get('gate_rc')}")
        if r.get('resets_before'):
            resets.append((arm, r.get('resets_before'), r.get('resets_after')))
        if r.get('resets_before') != r.get('resets_after'):
            bad.append(f"{arm}: reset changed {r.get('resets_before')}->{r.get('resets_after')}")
        try:
            faults += int(r.get('fault_lines') or 0)
        except ValueError:
            pass
        if r.get('label') == 'verify':
            raw = r.get('raw_log', '')
            vl = parse_verify_lines(raw)
            np_ = sum(1 for x in vl if 'result=PASS' in x)
            nf_ = sum(1 for x in vl if 'result=FAIL' in x)
            ver_pass += np_
            ver_fail += nf_
            if np_ != 7 or nf_ != 0:
                bad.append(f"{arm}: verify lines pass={np_} fail={nf_} (want 7/0)")
        elif r.get('label') in ('chain_hbm', 'chain', 'pair_hbm', 'pair_sram'):
            raw = r.get('raw_log', '')
            tl = [t for t in parse_time_lines(raw) if t.get('arm') == r.get('label')]
            if len(tl) != 1:
                bad.append(f"{arm}: [PROF TIME] arm={r.get('label')} lines={len(tl)}")
            else:
                t = tl[0]
                if int(t.get('runs', -1)) != args.runs or int(t.get('warmup', -1)) != args.warmup or t.get('ok') != '1':
                    bad.append(f"{arm}: time line runs={t.get('runs')} warmup={t.get('warmup')} ok={t.get('ok')}")

    rb = sorted(set((b, a) for _, b, a in resets))
    print(f"records={len(recs)} gate_bad={len(bad)} faults={faults} "
          f"resets_pairs={rb if rb else 'n/a'} verify_pass_lines={ver_pass} verify_fail_lines={ver_fail}")
    for b in bad[:20]:
        print("  BAD:", b)

    # ---- timed table ----------------------------------------------------
    # group by (N, K, W, nt) -> label -> {tag: median, p1/p2}
    table = {}
    for r in recs:
        if r.get('mode') != 'timed':
            continue
        key = (r['shape'], r['W_i'], r['nt_i'])
        raw = r.get('raw_log', '')
        tl = [t for t in parse_time_lines(raw) if t.get('arm') == r.get('label')]
        if not tl:
            continue
        med = float(tl[0]['median'])
        table.setdefault(key, {}).setdefault(r['label'], {})[r['tag']] = med

    def mean2(d):
        vals = [d[k] for k in ('p1', 'p2') if k in d]
        return sum(vals) / len(vals) if len(vals) == 2 else None

    print("")
    print("timed medians (us/run, full strip sequence after shared A cast; chain = cast inside control):")
    hdr = (f"{'shape':>11} {'w':>5} {'nt':>4} | {'chain_hbm p1/p2/mean':>29} | "
           f"{'pair_hbm p1/p2/mean':>29} | {'pair_sram p1/p2/mean':>29} | "
           f"{'chain(c-in)':>11} | {'ps/ch%':>7} {'ph/ch%':>7} {'ps/ph%':>7}")
    print(hdr)
    print('-' * len(hdr))

    deltas = {}
    for key in sorted(table.keys()):
        shape, w, nt = key
        g = table[key]
        def fmt(lab):
            d = g.get(lab, {})
            p1 = d.get('p1')
            p2 = d.get('p2')
            mm = mean2(d)
            s = f"{p1:.1f}/{p2:.1f}/{mm:.1f}" if (p1 is not None and p2 is not None and mm is not None) \
                else f"{p1}/{p2}/{mm}"
            return s
        ch = mean2(g.get('chain_hbm', {}))
        ph = mean2(g.get('pair_hbm', {}))
        ps = mean2(g.get('pair_sram', {}))
        cc = g.get('chain', {}).get('c1')
        d_ps_ch = (ps - ch) / ch * 100.0 if (ps is not None and ch) else None
        d_ph_ch = (ph - ch) / ch * 100.0 if (ph is not None and ch) else None
        d_ps_ph = (ps - ph) / ph * 100.0 if (ps is not None and ph) else None
        deltas[(shape, w, nt)] = (ch, ph, ps, d_ps_ch, d_ph_ch, d_ps_ph)
        print(f"{shape:>11} {w:>5} {nt:>4} | {fmt('chain_hbm'):>29} | {fmt('pair_hbm'):>29} | "
              f"{fmt('pair_sram'):>29} | {(f'{cc:.1f}' if cc is not None else 'n/a'):>11} | "
              f"{(f'{d_ps_ch:+.2f}' if d_ps_ch is not None else 'n/a'):>7} "
              f"{(f'{d_ph_ch:+.2f}' if d_ph_ch is not None else 'n/a'):>7} "
              f"{(f'{d_ps_ph:+.2f}' if d_ps_ph is not None else 'n/a'):>7}")

    # ---- pre-registered verdict ----------------------------------------
    primary = [('17408x5120', 2048), ('5120x17408', 512)]
    correctness_ok = (len(bad) == 0 and faults == 0 and len(recs) > 0)
    bars = []
    for shape, w in primary:
        for nt, thresh, name in ((32, -10.0, 'A(n32 >=10% faster)'), (512, 0.0, 'B(n512 not slower)')):
            d = deltas.get((shape, w, nt))
            if d is None or d[3] is None:
                bars.append((False, f"{shape} w={w} n_tok={nt} {name}: missing data"))
                continue
            ps_ch = d[3]
            ok = ps_ch <= thresh
            bars.append((ok, f"{shape} w={w} n_tok={nt} {name}: pair_sram vs chain_hbm "
                             f"{ps_ch:+.2f}% (ps={d[2]:.1f} ch={d[0]:.1f} us)"))
    for shape, w in primary:
        for nt in (32, 512):
            d = deltas.get((shape, w, nt))
            if d and d[2] is not None and d[1] is not None:
                print(f"context: {shape} w={w} n_tok={nt} pair_sram vs pair_hbm {d[5]:+.2f}% "
                      f"(ps={d[2]:.1f} ph={d[1]:.1f} us)")
    print("")
    for ok, msg in bars:
        print(f"bar {'PASS' if ok else 'FAIL'}: {msg}")
    all_ok = correctness_ok and all(ok for ok, _ in bars)
    print(f"correctness_gate={'PASS' if correctness_ok else 'FAIL'} (bad={len(bad)} faults={faults})")
    print(f"VERDICT={'PROCEED' if all_ok else 'CLOSE'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
