#!/usr/bin/env python3
"""h545 -- put the device's own clock on the host timeline and price the island.

The h538 island (16.58 ms/token) is defined by subtraction from HOST spans:
    island = raw gap - pass-union(host submit..wait) - d2h(host copy span)
The profiler attributes the device side "without timestamps" (gaudi-prof.h), so
the question is whether the uncovered host gap is really device-idle, or whether
device time leaks into it because the `pass` bracket starts after dispatch /
ends after retire.

This script reads the CSV of a GGML_GAUDI_DEV_RET=1 run. That instrument wraps
each queue's chunk run in every pass with two MSG_LONG op=1 packets and emits:
    dev_ret    t0 = start tick, dur = (retire-start) ticks, a = pass, b = qid
    dev_anchor t0 = host now_us when the pass's CS wait returned, dur = max end
               tick of that pass, a = pass
Two clocks measured the same run, so a least-squares fit host = alpha*tick+beta
maps the device intervals onto the host timeline. Everything after that is the
h538 decomposition (same windowing) with the device union laid over it.

Usage:
    python -I h545_analyze.py <csv> <decode_tokens> <token_ms> [--quiet]

Prints: kinds, the h538 decomposition, the clock fit (alpha, beta, residual),
the per-token table (gap / device-busy in gap / device-idle / island), the
device-busy inside the HOST-ONLY gaps, and the h545 verdict.
Exit: 0 = a verdict was reached, 2 = instrument not measurable ("not measured
-- why" is printed and no verdict is derived).
"""
import bisect
import sys
import statistics as st

WRAP = 1 << 32


def load(path):
    rows = []
    with open(path) as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) != 7:
                continue
            try:
                t0, dur = float(p[2]), float(p[3])
                a, b, c = int(float(p[4])), int(float(p[5])), int(float(p[6]))
            except ValueError:
                continue
            rows.append((p[0], p[1], t0, dur, a, b, c))
    return rows


def merge(ivs):
    if not ivs:
        return []
    ivs = sorted(ivs)
    out = [list(ivs[0])]
    for lo, hi in ivs[1:]:
        if lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def overlap_len(merged_ivs, t0, t1):
    """Length of (merged) interval union intersected with [t0,t1]."""
    if t1 <= t0 or not merged_ivs:
        return 0.0
    i = bisect.bisect_left(merged_ivs, (t0,))
    if i > 0:
        i -= 1
    total = 0.0
    for a, b in merged_ivs[i:]:
        if a >= t1:
            break
        if b > t0:
            total += min(b, t1) - max(a, t0)
    return total


def overlap_sum_unmerged(ivs, t0, t1):
    return overlap_len(merge(ivs), t0, t1)


def subtract(iv, cov_merged):
    """[a,b] minus a merged coverage list -> list of uncovered sub-intervals."""
    a, b = iv
    out = []
    cur = a
    i = bisect.bisect_left(cov_merged, (a,))
    if i > 0:
        i -= 1
    for lo, hi in cov_merged[i:]:
        if hi <= cur:
            continue
        if lo >= b:
            break
        if lo > cur:
            out.append((cur, min(lo, b)))
        cur = max(cur, hi)
        if cur >= b:
            break
    if cur < b:
        out.append((cur, b))
    return out


def cv(xs):
    return 100.0 * st.pstdev(xs) / st.mean(xs) if len(xs) > 1 and st.mean(xs) else 0.0


def lsq(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    a = sxy / sxx if sxx else 0.0
    return a, my - a * mx


def main():
    path = sys.argv[1]
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 35
    token_ms = float(sys.argv[3]) if len(sys.argv) > 3 else 116.144
    rows = load(path)

    kinds = {}
    for r in rows:
        kinds[r[0]] = kinds.get(r[0], 0) + 1
    print("kinds:", dict(sorted(kinds.items())))

    gaps = [r for r in rows if r[0] == "gap"]
    toks = [r for r in rows if r[0] == "token"]
    passes = [(r[2], r[2] + r[3]) for r in rows if r[0] == "pass"]
    pass_union = merge(passes)
    d2hs = [(r[2], r[2] + r[3]) for r in rows if r[0] == "copy" and r[5] == 1]
    d2h_union = merge(d2hs)
    syncs = [(r[2], r[2] + r[3]) for r in rows if r[0] == "sync"]
    sync_union = merge(syncs)
    graphs = sorted([r for r in rows if r[0] == "graph" and r[3] > 0], key=lambda r: r[2])
    ops = sorted([r for r in rows if r[0] == "op"], key=lambda r: r[2])
    dev_ret = [r for r in rows if r[0] == "dev_ret"]
    dev_anchor = [r for r in rows if r[0] == "dev_anchor"]
    print(f"gaps={len(gaps)} tokens={len(toks)} passes={len(passes)} "
          f"d2h={len(d2hs)} sync={len(syncs)} graphs={len(graphs)} "
          f"dev_ret={len(dev_ret)} dev_anchor={len(dev_anchor)}")

    # ---------------------------------------------------------- windowing --
    # Path A (h499's, and the one this CSV takes): the backend emits one
    # `token,cpu_split` row per decode read; a = gap count, b = end gap index.
    # Path B (measured token period S) is the fallback when that read is absent.
    if toks and len(toks) == want:
        by_index = {}
        for r in sorted(gaps, key=lambda r: r[2]):
            by_index[r[4]] = r
        dec = []
        for tr in sorted(toks, key=lambda r: r[2]):
            a_cnt, b_end = tr[4], tr[5]
            gs = [by_index[i] for i in range(b_end - a_cnt, b_end) if i in by_index]
            if gs:
                dec.append(gs)
        print(f"ACCEPT token rows: count == decode-token count ({len(toks)})")
    else:
        if len(graphs) < 4:
            print("not enough graph rows to window")
            return 2
        op_ts = [o[2] for o in ops]
        sigs = []
        for g in graphs:
            i0 = bisect.bisect_left(op_ts, g[2])
            i1 = bisect.bisect_right(op_ts, g[2] + g[3])
            sigs.append(tuple(o[1] for o in ops[i0:i1]))
        n = len(graphs)
        durs = [g[3] for g in graphs]
        thr = 4.0 * st.median(durs[-min(200, n):])
        decode_start = 0
        for i in range(n - 1, -1, -1):
            if durs[i] > thr:
                decode_start = i + 1
                break
        decode_n = n - decode_start
        US = decode_n // (want + 1)
        print(f"decode delim: decode_n={decode_n} upper bound S<={US}")
        if US < 4:
            print("  !! decode region too short to hold want+1 tokens; cannot window")
            return 2
        S = US
        for s in range(US, 3, -1):
            if all(sigs[i] == sigs[i - s] for i in range(n - (want + 1) * s, n)):
                S = s
                break
        print(f"measured token period S={S} graphs/token (signature-verified)")
        gs_sorted = sorted(gaps, key=lambda r: r[2])
        groups = []
        for gidx in range(want + 1):
            start = n - (gidx + 1) * S
            lo = start
            hi = start + S - 1
            groups.append(gs_sorted[lo:hi] if hi <= len(gs_sorted) else None)
        groups = groups[:want][::-1]
        dec = [g for g in groups if g]

    # ------------------------------------------------- host decomposition --
    def host_metrics(gs):
        raw = host_only = d2h = sb = 0.0
        for g in gs:
            g0, g1 = g[2], g[2] + g[3]
            raw += g[3]
            unc = subtract((g0, g1), pass_union)
            host_only += sum(b - a for a, b in unc)
            for a, b in unc:
                d2h += overlap_len(d2h_union, a, b)
            sb += overlap_len(sync_union, g0, g1)
        return raw, host_only, d2h, sb

    hm = [host_metrics(g) for g in dec]
    raws = [x[0] for x in hm]
    hos = [x[1] for x in hm]
    d2 = [x[2] for x in hm]
    isl = [max(0.0, x[1] - x[2]) for x in hm]
    sb = [x[3] for x in hm]
    print("--- h538 decomposition reproduced (ms/token) ---")
    print(f"raw gap     mean={st.mean(raws)/1e3:.2f} med={st.median(raws)/1e3:.2f} CV={cv(raws):.1f}%")
    print(f"pass-union  mean={(st.mean(raws)-st.mean(hos))/1e3:.2f} "
          f"({100.0*(st.mean(raws)-st.mean(hos))/st.mean(raws):.1f}% of raw)")
    print(f"host-only   mean={st.mean(hos)/1e3:.2f} med={st.median(hos)/1e3:.2f} CV={cv(hos):.1f}%")
    print(f"d2h         mean={st.mean(d2)/1e3:.3f} med={st.median(d2)/1e3:.3f}")
    print(f"island      mean={st.mean(isl)/1e3:.2f} med={st.median(isl)/1e3:.2f} CV={cv(isl):.1f}%")
    print(f"sync bracket mean={st.mean(sb)/1e3:.3f}")

    if len(dev_ret) < 100 or len(dev_anchor) < 100:
        print("NOT MEASURED -- no usable device timeline "
              f"(dev_ret={len(dev_ret)}, dev_anchor={len(dev_anchor)}).")
        print("  The instrument emits nothing unless GGML_GAUDI_DEV_RET was set on a")
        print("  profiling build; check the [h545-devret] line in the run log.")
        return 2

    # ------------------------------------------------------- clock fit -----
    # PAIRING BY FILE ORDER, not by the emitted pass index: llama-bench builds
    # TWO launchers in one process (pp32, then tg32) and each restarts
    # batch_passes_ at 0, so `a` is ambiguous across the two phases. The
    # launcher emits a pass row and then, contiguously in the same retire
    # call, that pass's dev_ret rows and its dev_anchor — file order is exact.
    dev_by_row = {}
    anchor_by_row = {}
    cur = -1
    for r in rows:
        if r[0] == "pass":
            cur += 1
        elif r[0] == "dev_ret" and cur >= 0:
            dev_by_row.setdefault(cur, []).append(r)
        elif r[0] == "dev_anchor" and cur >= 0:
            anchor_by_row[cur] = r
    print(f"device pairing: {len(dev_by_row)} pass rows carry dev_ret, "
          f"{len(anchor_by_row)} carry dev_anchor, of {len(passes)} pass rows")
    # LOCAL map, not a global line. Each pass's EARLIEST head timestamp is
    # written when the QMAN starts dispatching that pass; the pass row's t0 is
    # the host time just after the submit loop (batch_pass_t0_ in the
    # launcher). So (head tick, pass t0) is a tight anchor pair, and the
    # device interval of a pass is placed relative to its OWN submit:
    #     host(t) = t0_p + alpha * (tick - head_p)
    # alpha (us/tick) comes from the consecutive-anchor deltas (their median,
    # robust to a few passes whose dispatch lags the submit). A single GLOBAL
    # line was tried first and rejected: over the 46 s run the two oscillators
    # wander ~7 ms apart (~150 ppm), larger than this lane's 0.5-5 ms
    # discriminator. Locally (one pass = ~1 ms) the wander is 0.1 us, and the
    # only bias left is delta = t0 - dispatch <= one submit ioctl, which keeps
    # every mapped tail inside the pass bracket.
    pairs = []   # (pass row, raw earliest head tick, host submit us)
    for i in range(len(passes)):
        if i in dev_by_row and i in anchor_by_row:
            head = min(int(round(r[2])) for r in dev_by_row[i])
            pairs.append((i, head, passes[i][0]))
    if len(pairs) < 100:
        print("NOT MEASURED -- too few pass/head pairs "
              f"({len(pairs)}); no clock map.")
        return 2
    ratios = []
    for (p0, h0, t0), (p1, h1, t1) in zip(pairs, pairs[1:]):
        d = (h1 - h0) % WRAP
        if d < (WRAP // 2) and t1 > t0:
            ratios.append((t1 - t0) / d)
    ratios.sort()
    if len(ratios) < 100:
        print("NOT MEASURED -- too few consecutive pass deltas; no local clock map.")
        return 2
    alpha = ratios[len(ratios) // 2]
    pos = sum(1 for x in ratios if x > 0)
    print("--- device clock (LOCAL, per-pass head anchor) ---")
    print(f"passes paired={len(pairs)}; consecutive deltas={len(ratios)} "
          f"({100.0*pos/len(ratios):.1f}% positive)")
    print(f"alpha={alpha:.9f} us/tick (1/alpha={1.0/alpha if alpha else 0:.3f} ticks/us); "
          f"delta ratio p10={ratios[len(ratios)//10]:.6f} p90={ratios[9*len(ratios)//10]:.6f}")
    # per-pass local fit residual: how well does the head anchor track the
    # submit when propagated from the previous anchor? (a wander meter)
    loc = []
    for i in range(1, len(pairs)):
        p0, h0, t0 = pairs[i - 1]
        p1, h1, t1 = pairs[i]
        if p1 == p0 + 1:
            d = (h1 - h0) % WRAP
            if d < (WRAP // 2):
                loc.append(abs(t1 - (t0 + alpha * d)))
    if loc:
        loc.sort()
        print(f"local residual (step): median={loc[len(loc)//2]:.0f} us "
              f"p90={loc[9*len(loc)//10]:.0f} us")
    fit_ok = (alpha > 0 and pos > 0.99 * len(ratios)
              and ratios[len(ratios)//2] > 0)
    if not fit_ok:
        print("NOT MEASURED -- the head ticks do not advance with the host clock.")
        return 2

    # map each dev_ret interval relative to its own pass's head anchor
    dev_ivs = []
    dev_rows = []   # (pass row, host_start, host_end)
    bad = 0
    overhang = 0.0
    for p, head, t0 in pairs:
        for r in dev_by_row[p]:
            ds = (int(round(r[2])) - head) % WRAP
            de = (int(round(r[2] + r[3])) - head) % WRAP
            if ds > (WRAP // 2) or de > (WRAP // 2) or de <= ds:
                bad += 1
                continue
            h_start = t0 + alpha * ds
            h_end = t0 + alpha * de
            dev_ivs.append((h_start, h_end))
            dev_rows.append((p, h_start, h_end))
            if h_end - passes[p][1] > overhang:
                overhang = h_end - passes[p][1]
    dev_union = merge(dev_ivs)
    print(f"dev intervals mapped: {len(dev_ivs)} (bad {bad}); "
          f"union {sum(b-a for a,b in dev_union)/1e3:.2f} ms over the whole run")
    print(f"worst mapped tail beyond its pass-span end: {overhang/1e3:.2f} ms")
    # h545 item-1 gate: every dev_ret row must sit inside the pass span it
    # belongs to (the bracket's own claim, checked against the device clock)
    in_pass = 0
    for p, hs, he in dev_rows:
        if 0 <= p < len(passes) and overlap_len([(hs, he)], passes[p][0], passes[p][1]) > 0:
            in_pass += 1
    print(f"item-1 gate: dev_ret rows overlapping their own pass span "
          f"{in_pass}/{len(dev_rows)} ({100.0*in_pass/max(len(dev_rows),1):.1f}%)")

    # also: which pass does a gap belong to (for the bracket sanity line)
    print("--- per token (ms) ---")
    hdr = f"{'tok':>3} {'gap':>7} {'dev_in_gap':>10} {'dev_idle':>8} {'island':>7} " \
          f"{'dev_in_hostonly':>15} {'dev_in_island':>13} {'bracket_dev':>11}"
    print(hdr)
    t_gap, t_dg, t_ho, t_isl = [], [], [], []
    t_dh, t_di, t_bd = [], [], []
    # passes in submission order = emission order; bisect the token's span
    pass_t0 = [p[0] for p in passes]

    for i, gs in enumerate(dec):
        raw, ho, d2h, _ = hm[i]
        dev_gap = dev_hostonly = dev_island = 0.0
        for g in gs:
            g0, g1 = g[2], g[2] + g[3]
            dev_gap += overlap_len(dev_union, g0, g1)
            unc = subtract((g0, g1), pass_union)
            for a, b in unc:
                dev_hostonly += overlap_len(dev_union, a, b)
                for ia, ib in subtract((a, b), d2h_union):
                    dev_island += overlap_len(dev_union, ia, ib)
        bracket_dev = 0.0
        if gs:
            lo = bisect.bisect_left(pass_t0, gs[0][2])
            hi = bisect.bisect_right(pass_t0, gs[-1][2] + gs[-1][3])
            for p in passes[lo:hi]:
                if p[1] > gs[0][2] and p[0] <= gs[-1][2] + gs[-1][3]:
                    bracket_dev += overlap_len(dev_union, p[0], p[1])
        t_gap.append(raw); t_dg.append(dev_gap); t_ho.append(dev_hostonly)
        t_isl.append(max(0.0, ho - d2h)); t_dh.append(dev_hostonly)
        t_di.append(dev_island); t_bd.append(bracket_dev)
        print(f"{i:>3} {raw/1e3:>7.2f} {dev_gap/1e3:>10.2f} {(raw-dev_gap)/1e3:>8.2f} "
              f"{max(0.0, ho-d2h)/1e3:>7.2f} {dev_hostonly/1e3:>15.2f} "
              f"{dev_island/1e3:>13.2f} {bracket_dev/1e3:>11.2f}")
    print("--- medians / means over the timed tokens (ms) ---")
    print(f"gap            med={st.median(t_gap)/1e3:.2f} mean={st.mean(t_gap)/1e3:.2f}")
    print(f"device-busy in the gap         med={st.median(t_dg)/1e3:.2f} mean={st.mean(t_dg)/1e3:.2f}")
    print(f"device-idle in the gap         med={st.median([g-d for g,d in zip(t_gap,t_dg)])/1e3:.2f} "
          f"mean={st.mean([g-d for g,d in zip(t_gap,t_dg)])/1e3:.2f}")
    print(f"island (host, h538 form)       med={st.median(t_isl)/1e3:.2f} mean={st.mean(t_isl)/1e3:.2f}")
    print(f"device-busy in HOST-ONLY gaps  med={st.median(t_dh)/1e3:.2f} mean={st.mean(t_dh)/1e3:.2f} "
          f"p10={sorted(t_dh)[len(t_dh)//10]/1e3:.2f} p90={sorted(t_dh)[9*len(t_dh)//10]/1e3:.2f}")
    print(f"device-busy in the ISLAND      med={st.median(t_di)/1e3:.2f} mean={st.mean(t_di)/1e3:.2f}")
    print(f"bracket check: device inside pass spans mean={st.mean(t_bd)/1e3:.2f} "
          f"vs pass-union mean={(st.mean(raws)-st.mean(hos))/1e3:.2f} ms/token "
          f"(device/union={st.mean(t_bd)/(st.mean(raws)-st.mean(hos)):.2f})")
    print(f"share of the token ({token_ms:.2f} ms): island={100.0*st.mean(t_isl)/1e3/token_ms:.1f}% "
          f"device-in-island={100.0*st.mean(t_di)/1e3/token_ms:.1f}%")

    # ------------------------------------------------------------ verdict --
    v = st.mean(t_dh) / 1e3
    if v >= 5.0:
        print(f"VERDICT: ARTIFACT -- the device is busy {v:.2f} ms/token inside the "
              f"host-only gaps (>= 5 ms); the island is device time the `pass` bracket "
              f"missed, not a host pool.")
    elif v < 0.5:
        print(f"VERDICT: HOST -- the device is busy {v:.3f} ms/token (< 0.5 ms) inside "
              f"the host-only gaps; the island is genuinely host time.")
    else:
        print(f"VERDICT: UNDETERMINED -- {v:.2f} ms/token of device time sits in the "
              f"host-only gaps (0.5..5 ms band); not rounded to a side.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
