#!/usr/bin/env python3
"""h38 item 0: classify every differing word between the per-op and batch CBs
of the D4-Q4_0 pair launch.

Usage: python -I h38_cbdiff.py <perop_dir> <batch_dir> [max_pairs]
"""
import os
import re
import sys
from collections import Counter


def parse_txt(path):
    d = {"t": {}}
    with open(path, "r") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            k = p[0]
            if k.startswith("t") and k[1:].isdigit():
                d["t"][int(k[1:])] = (int(p[1], 16), int(p[3], 16), [int(x) for x in p[5:]])
            elif k in ("pub_va", "carry", "so_addr", "tid_base", "tid_size", "part", "parts",
                       "qid", "records", "n_inputs", "n_outputs", "cb_size", "seq"):
                d[k] = int(p[1], 0)
            elif k == "mode":
                d[k] = p[1]
            elif k == "kernel":
                d[k] = p[1]
            elif k in ("off_so", "off_tid_base", "off_tid_size", "off_pub"):
                d[k] = int(p[1], 0)
    return d


def load(d):
    out = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"):
            continue
        seq = int(fn.split("_")[0])
        meta = parse_txt(os.path.join(d, fn))
        binf = os.path.join(d, fn[:-4] + ".bin")
        with open(binf, "rb") as f:
            meta["bytes"] = f.read()
        out[seq] = meta
    return out


def classify(off, m, other, classes):
    """Return the class of a differing byte at CB offset `off`."""
    bulk = m.get("off_so", 0) - 0x500
    # environment: the kernel ELF's device VA (the standalone icache-hi word at
    # CB 0 and the descriptor copy of kernel_base_lo/hi) and the LUT arena base
    # (the wreg32 preamble before the bulk descriptor). Two separate processes
    # place both differently; neither is a launch-shape difference.
    if off == 0 or bulk + 0x504 <= off < bulk + 0x50C:
        return "env_kernel"
    if off < bulk:
        return "env_lut"
    for name, key in (("so", "off_so"), ("tid_base", "off_tid_base"),
                      ("tid_size", "off_tid_size"), ("pub", "off_pub")):
        o = m.get(key, 0)
        if o and o <= off < o + 8:
            return name
    # tensor records: record i starts at bulk + 0x50*i - 4 (record 0 is the
    # standalone wreg32, descriptor offset 0, handled by the class below)
    for i in range(max(m.get("records", 0), other.get("records", 0))):
        start = bulk + 0x50 * i - 4 if i > 0 else m.get("off_so", 0) - 0x504
        if start <= off < start + 0x50:
            return "mail" if i >= min(m.get("n_inputs", 0) + m.get("n_outputs", 0),
                                      other.get("n_inputs", 0) + other.get("n_outputs", 0)) else "operand"
    return "unexplained"


def main():
    perop = load(sys.argv[1])
    batch = load(sys.argv[2])
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
    common = sorted(set(perop) & set(batch))[:limit]
    agg = Counter()
    per_seq = []
    for seq in common:
        a, b = perop[seq], batch[seq]
        ba, bb = a["bytes"], b["bytes"]
        n = min(len(ba), len(bb))
        diffs = [i for i in range(n) if ba[i] != bb[i]]
        # collapse to 4-byte words
        words = sorted({i & ~3 for i in diffs})
        cls = Counter()
        unexplained = []
        for w in words:
            c = classify(w, b, a, cls)
            cls[c] += 1
            if c == "unexplained":
                unexplained.append(w)
        meta_diffs = []
        if a.get("records") != b.get("records"):
            meta_diffs.append("records %s/%s" % (a.get("records"), b.get("records")))
        for t in sorted(set(a["t"]) | set(b["t"])):
            ta, tb = a["t"].get(t), b["t"].get(t)
            if ta != tb:
                meta_diffs.append("t%d %s/%s" % (t, ta, tb))
        per_seq.append((seq, len(diffs), dict(cls), unexplained, meta_diffs))
        agg.update(cls)
    print("pairs compared: %d" % len(common))
    print("word classes : %s" % dict(agg))
    n_un = sum(len(u) for _, _, _, u, _ in per_seq)
    print("unexplained words: %d" % n_un)
    for seq, nd, cls, un, md in per_seq[:8]:
        print("  seq %6d: %4d bytes differ  %s  unexplained %s  meta %s"
              % (seq, nd, cls, un[:6], md[:4]))
    if n_un:
        seq, nd, cls, un, md = next(x for x in per_seq if x[3])
        a, b = perop[seq], batch[seq]
        for w in un[:12]:
            va = int.from_bytes(a["bytes"][w:w + 4], "little")
            vb = int.from_bytes(b["bytes"][w:w + 4], "little")
            print("  UNEXPLAINED seq %d off 0x%x: perop 0x%08x batch 0x%08x"
                  % (seq, w, va, vb))


if __name__ == "__main__":
    main()
