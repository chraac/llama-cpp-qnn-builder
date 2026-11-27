#!/usr/bin/env python3
"""copy_census.py -- name every d2h copy in one steady token (h968 / h961).

Reads a log produced with `GGML_GAUDI_Q8_TRACE=1 GGML_GAUDI_LAUNCH_TIMING=1`
on a real card build and prints the per-token d2h copy census.

FORMAT (read from the source, not guessed):
  ggml-gaudi: get_tensor: <name> (<op>) offset <n> size <n>[ va 0x<hex>]
  [gaudi-copy] gap: d2h +<n> B, h2d +<n> B

JOIN RULE (the offset trap, h968): the gap line printed at graph_begin reports
the copies issued for the graph that just closed, so a gap line's get_tensor
lines lie BETWEEN the previous gap line and it, NOT after. We therefore attach
the pending get_tensor lines to the gap line that follows them.

WINDOW RULE: a steady token is 337 consecutive nonzero-d2h gaps whose d2h sums
to 6,549,504 B (h955). Each gap's d2h must equal the sum of its attached
get_tensor sizes, else the one-graph offset leaked and the window is rejected.

Outputs:
  * the window's copy histogram by (size, op)
  * the size-24576 bucket's names (resolves the 24 KiB ambiguity)
  * for the 192 B bucket, each beta/gate pair's VA span (h961 adjacency)

Usage: python -I copy_census.py <log>
Exit 0 always; prints 'NOT MEASURED' blocks when the window is absent.
"""
import re
import sys
import collections

GT = re.compile(
    r'ggml-gaudi: get_tensor: (.+?) \(([A-Z_]+)\) offset (\d+) size (\d+)'
    r'(?: va (0x[0-9a-fA-F]+))?')
GAP = re.compile(r'\[gaudi-copy\] gap: d2h \+(\d+) B, h2d \+(\d+) B')

EXPECT_COPIES = 337
EXPECT_BYTES = 6549504


def parse(path):
    gaps = []          # list of {d2h, h2d, copies:[dict,...]}
    pending = []
    n_gt = 0
    with open(path, 'r', errors='replace') as f:
        for line in f:
            m = GT.search(line)
            if m:
                n_gt += 1
                pending.append({
                    'name': m.group(1), 'op': m.group(2),
                    'offset': int(m.group(3)), 'size': int(m.group(4)),
                    'va': int(m.group(5), 16) if m.group(5) else None,
                })
                continue
            m = GAP.search(line)
            if m:
                gaps.append({'d2h': int(m.group(1)), 'h2d': int(m.group(2)),
                             'copies': pending})
                pending = []
    return gaps, n_gt


def find_window(gaps):
    """The first run of EXPECT_COPIES consecutive nonzero-d2h gaps summing to
    EXPECT_BYTES, each self-consistent (d2h == sum of its copies' sizes)."""
    n = len(gaps)
    for s in range(n):
        if gaps[s]['d2h'] == 0:
            continue
        total = 0
        ok = True
        for e in range(s, min(s + EXPECT_COPIES, n)):
            g = gaps[e]
            if g['d2h'] == 0:
                ok = False
                break
            total += g['d2h']
            if total > EXPECT_BYTES:
                ok = False
                break
        if ok and total == EXPECT_BYTES and (s + EXPECT_COPIES) <= n:
            win = gaps[s:s + EXPECT_COPIES]
            # self-consistency: every gap's d2h equals its copies' byte sum
            for i, g in enumerate(win):
                csum = sum(c['size'] for c in g['copies'])
                if csum != g['d2h']:
                    print(f"  window at gap {s}: gap {s+i} d2h={g['d2h']} "
                          f"!= copies {csum} -- offset leak, rejecting")
                    return None, s
            return win, s
    return None, -1


def main():
    if len(sys.argv) != 2:
        print("usage: python -I copy_census.py <log>", file=sys.stderr)
        return 2
    gaps, ngt = parse(sys.argv[1])
    print(f"log: {sys.argv[1]}")
    print(f"gap lines: {len(gaps)}   get_tensor lines: {ngt}")
    win, start = find_window(gaps)
    if win is None:
        print("WINDOW: NOT MEASURED -- no 337-copy / 6,549,504 B run found")
        # fall back: report the largest observed per-gap byte value
        if gaps:
            print(f"  max gap d2h = {max(g['d2h'] for g in gaps)} B")
        return 0
    copies = [c for g in win for c in g['copies']]
    total = sum(c['size'] for c in copies)
    print(f"WINDOW: gaps {start}..{start+len(win)-1}  copies={len(copies)}  "
          f"bytes={total}")
    print(f"  sum check: {'OK' if total == EXPECT_BYTES else 'MISMATCH'} "
          f"(expect {EXPECT_BYTES})")

    hist = collections.Counter((c['size'], c['op']) for c in copies)
    print("\nby (size, op):")
    for (size, op), k in sorted(hist.items(), key=lambda kv: (-kv[1], kv[0][0])):
        print(f"  {k:4d} x {size:8d} B  {op}")

    names = collections.Counter(c['name'] for c in copies)
    print("\nby name (top 20):")
    for nm, k in names.most_common(20):
        print(f"  {k:4d}  {nm}")

    # 24 KiB ambiguity
    b24 = [c for c in copies if c['size'] == 24576]
    if b24:
        print(f"\n24 KiB bucket: {len(b24)} copies -- names/ops:")
        for (nm, op), k in collections.Counter(
                (c['name'], c['op']) for c in b24).most_common():
            print(f"  {k:4d}  {nm} ({op})")
    else:
        print("\n24 KiB bucket: none in the window")

    # 192 B adjacency (h961): group by layer suffix, report spans
    b192 = [c for c in copies if c['size'] == 192]
    if b192:
        print(f"\n192 B bucket: {len(b192)} copies -- VA spans per layer:")
        by_layer = collections.defaultdict(list)
        for c in b192:
            # name like beta-0 / gate-0 / beta-3 ...
            m = re.match(r'(.*?)-(\d+)$', c['name'])
            key = m.group(2) if m else '?'
            by_layer[key].append(c)
        spans = []
        for layer in sorted(by_layer, key=lambda x: (len(x), x)):
            cs = sorted(by_layer[layer], key=lambda c: c['va'] if c['va'] is not None else 0)
            if len(cs) < 2 or any(c['va'] is None for c in cs):
                print(f"  L{layer}: {[c['name'] for c in cs]}  (VA absent)")
                continue
            lo = min(c['va'] for c in cs)
            hi = max(c['va'] + c['size'] for c in cs)
            spans.append(hi - lo)
            print(f"  L{layer}: {[c['name'] for c in cs]}  span={hi-lo} B")
        if spans:
            print(f"  span: min={min(spans)} max={max(spans)} B over {len(spans)} layers")
            coverable = sum(1 for s in spans if s <= 4096)
            print(f"  coverable by one <=4 KiB range: {coverable}/{len(spans)}")
    else:
        print("\n192 B bucket: none in the window")
    return 0


if __name__ == '__main__':
    sys.exit(main())
