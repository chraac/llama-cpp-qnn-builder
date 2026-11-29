#!/usr/bin/env python3
# h1145 offline parser: per-class device/host census from a GGML_GAUDI_PERF_LOGGER
# log + the [gaudi-timing] summary. Run: python -I h1145_parse.py <log> [label]
import re, sys, collections

RE_ROW = re.compile(r"^([A-Z_0-9]+)\((.*)\): (\d+) x ([\d.]+) us = ([\d.]+) us"
                    r"(?: \(([\d.]+) GFLOPS\))?(?: \[dev ([\d.]+) / host ([\d.]+)\])?")
RE_TOTAL = re.compile(r"^Total time: ([\d.]+) us\. \(device ([\d.]+), host ([\d.]+)\)")
RE_TROW = re.compile(r"^\[gaudi-timing\] (\w+)\s+([\d.]+) us/launch \(\s*([\d.]+) us/call, (\d+) calls\)")
RE_THEAD = re.compile(r"^\[gaudi-timing\] --- (\w[\w -]*): (\d+) launches ---")
RE_PP = re.compile(r"pp16384\s*\|\s*([\d.]+)\s*±")
RE_WALL = re.compile(r"fill_wall_us=(\d+)")

def parse_tables(lines):
    tables = []          # each: dict op -> [n, dev, host]
    totals = []          # (tot, dev, host) per table
    cur = None
    for ln in lines:
        if ln.startswith("Gaudi Timings:"):
            cur = collections.defaultdict(lambda: [0, 0.0, 0.0]); tables.append(cur); continue
        if cur is None: continue
        m = RE_TOTAL.match(ln)
        if m:
            totals.append((float(m.group(1)), float(m.group(2)), float(m.group(3)))); cur = None; continue
        m = RE_ROW.match(ln)
        if m:
            op, n = m.group(1), int(m.group(3))
            tot = float(m.group(5))
            if m.group(7) is not None:
                dev, host = float(m.group(7)), float(m.group(8))
            else:
                dev, host = 0.0, tot
            e = cur[op]; e[0] += n; e[1] += dev; e[2] += host
    return tables, totals

def parse_timing(lines):
    # last dump block that has a header with launches>0 AND a wait line
    dumps = []
    cur = None
    for ln in lines:
        mh = RE_THEAD.match(ln)
        if mh:
            cur = {"tag": mh.group(1), "launches": int(mh.group(2)), "b": {}}; dumps.append(cur); continue
        if cur is not None:
            mt = RE_TROW.match(ln)
            if mt:
                cur["b"][mt.group(1)] = (float(mt.group(3)) * int(mt.group(4)), int(mt.group(4)))  # total us, calls
    dumps = [d for d in dumps if d["launches"] > 0 and d["b"]]
    return dumps[-1] if dumps else None

def main():
    path = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else path
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    tables, totals = parse_tables(lines)
    tim = parse_timing(lines)
    pp = [float(x) for x in (RE_PP.search(l).group(1) for l in lines if RE_PP.search(l))]
    wall_us = [int(x) for x in (RE_WALL.search(l).group(1) for l in lines if RE_WALL.search(l))]

    whole = collections.defaultdict(lambda: [0, 0.0, 0.0])
    ntab = len(tables)
    for t in tables:
        for op, (n, d, h) in t.items():
            w = whole[op]; w[0] += n; w[1] += d; w[2] += h
    dev_sum = sum(v[1] for v in whole.values())
    host_sum = sum(v[2] for v in whole.values())

    print(f"===== {label}  ({path}) =====")
    print(f"tables={ntab}  classes={len(whole)}  dev_sum={dev_sum/1e6:.2f}s  host_sum={host_sum/1e6:.2f}s")
    if pp: print(f"llama-bench pp16384: {pp[0]:.2f} t/s -> wall {16384/pp[0]:.2f} s")
    if wall_us: print(f"fill_wall_us (last): {max(wall_us)/1e6:.2f} s")
    if tim:
        print(f"timing: {tim['tag']} launches={tim['launches']}")
        for k in ("build", "stage", "compute", "submit", "wait", "host_map", "unmap"):
            if k in tim["b"]:
                tot, calls = tim["b"][k]
                each = tot / calls if calls else 0.0
                per = tot / tim["launches"] if tim["launches"] else 0.0
                print(f"  {k:8s} {tot/1e6:9.2f}s  ({calls} calls, {each:.1f} us/call, {per:.1f} us/launch)")
    # per-class dev share (whole-fill sums)
    print(f"\n{'op':<12} {'n':>9} {'dev_s':>8} {'dev%':>6} {'host_s':>8} {'host%':>6} {'us/dev-op':>10}")
    for op, (n, d, h) in sorted(whole.items(), key=lambda kv: -kv[1][1]):
        ds = d / dev_sum * 100 if dev_sum else 0.0
        hs = h / host_sum * 100 if host_sum else 0.0
        udo = d / n if n else 0.0
        print(f"{op:<12} {n:>9} {d/1e6:>8.3f} {ds:>5.1f}% {h/1e6:>8.3f} {hs:>5.1f}% {udo:>10.1f}")

if __name__ == "__main__":
    main()
