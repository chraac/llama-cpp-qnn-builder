#!/usr/bin/env python3
"""h89 item 0 - the rounds census over a GGML_GAUDI_OP_TRACE dump.

For every quantized GEMV launch the launcher sees, a launch has

    items  = nrb = ceil(ne[0] / 256)        # 256 MAC lanes == one work item
    parts  = min(sram_parts, phase_cap, items)   # decode: min(24, 12, items)
    rounds = ceil(items / parts)

and each round is one work item per active TPC.  A round is what serializes:
two launches on the same TPC queue cost their rounds one after the other.

The packed form fuses N launches that read the SAME activation pointer into
one launch over sum(items), parts = min(cap, sum(items)), so
rounds = ceil(sum(items) / cap) instead of sum(ceil(items_i / cap_i)).

Usage:
    py -3 rounds_census.py <op_trace.log> [--phase decode|prefill]
                           [--sram-parts 24] [--decode-parts 12]

The trace lines used:
    [gaudi-op] MUL_MAT <name> ... ne <N> <ntok> src0 <w> src1 <x>
    [gaudi-d6] q8 K <k> n_tok <ntok> ...
    [gaudi-d4] fused up+gate K <k> n_tok <ntok> nrb <nrb>
"""

import argparse
import math
import re
import sys

OP_RE = re.compile(
    r"\[gaudi-op\] MUL_MAT (?P<name>\S+) .*? ne (?P<ne>\d+) (?P<ntok>\d+) "
    r"src0 (?P<w>0x[0-9a-f]+) src1 (?P<x>0x[0-9a-f]+)"
)
D6_RE = re.compile(
    r"\[gaudi-d6\] q8 K (?P<k>\d+) n_tok (?P<ntok>\d+)"
)
D4_RE = re.compile(
    r"\[gaudi-d4\] fused up\+gate K (?P<k>\d+) n_tok (?P<ntok>\d+) nrb (?P<nrb>\d+)"
)
PASS_RE = re.compile(r"\[gaudi-pass\] (?P<ops>\d+) ops, (?P<chunks>\d+) chunks")


def round_up(a, b):
    return (a + b - 1) // b


class Launch:
    __slots__ = ("name", "items", "k", "ntok", "activation", "note")

    def __init__(self, name, items, k, ntok, activation, note=""):
        self.name = name
        self.items = items
        self.k = k
        self.ntok = ntok
        self.activation = activation
        self.note = note

    def parts(self, sram_parts, decode_parts):
        # GEMV is exempt from GGML_GAUDI_MIN_ITEMS_PER_PART (launcher: the
        # strncmp(d.kernel_name, "ggml_gemv", 9) guard) and there is no
        # parts_hint on this path, so the cap is the phase cap only.
        cap = sram_parts if self.ntok > 1 else min(sram_parts, decode_parts)
        p = min(cap, self.items)
        return max(p, 1)

    def rounds(self, sram_parts, decode_parts):
        return round_up(self.items, self.parts(sram_parts, decode_parts))


def parse(path):
    """Return (launches, passes) for every MUL_MAT launch in trace order."""
    launches = []
    passes = []
    pending = None          # (name, ne, ntok, w, x) awaiting its d6 K line
    last_two = []           # last two MUL_MAT launches, for the D4 pair rule

    with open(path, "r", errors="replace") as f:
        for line in f:
            m = PASS_RE.search(line)
            if m:
                passes.append((int(m.group("ops")), int(m.group("chunks")), len(launches)))
                continue

            m = OP_RE.search(line)
            if m:
                pending = (m.group("name"), int(m.group("ne")),
                           int(m.group("ntok")), m.group("w"), m.group("x"))
                continue

            m = D6_RE.search(line)
            if m and pending is not None:
                name, ne, ntok, w, x = pending
                pending = None
                k = int(m.group("k"))
                if ne % 256 != 0:
                    nrb = round_up(ne, 256)
                else:
                    nrb = ne // 256
                L = Launch(name, nrb, k, ntok, x)
                launches.append(L)
                last_two = (last_two + [L])[-2:]
                continue

            m = D4_RE.search(line)
            if m:
                # The pair became ONE launch over 2*nrb items. Drop the two
                # halves just recorded and add the fused launch.
                fused_items = 2 * int(m.group("nrb"))
                k = int(m.group("k"))
                ntok = int(m.group("ntok"))
                act = last_two[-1].activation if last_two else ""
                if len(last_two) == 2:
                    launches.remove(last_two[0])
                    launches.remove(last_two[1])
                launches.append(Launch("ffn_gate+up(fused)", fused_items, k, ntok,
                                       act, note="D4"))
                last_two = []
    return launches, passes


def group_by_token(launches):
    """One generation token == everything from one `Qcur-0` up to the next.

    The trace's [gaudi-pass] lines fire when a pass image is flushed, which
    happens mid-layer, so they are not a usable boundary.
    """
    out = []
    cur = []
    for l in launches:
        if l.name.startswith("Qcur-0") and cur:
            out.append(cur)
            cur = []
        cur.append(l)
    if cur:
        out.append(cur)
    return out


def summarize(name, ls, sram_parts, decode_parts):
    items = sum(l.items for l in ls)
    rounds = sum(l.rounds(sram_parts, decode_parts) for l in ls)
    # weight each round by its K relative to K=2048: an item is
    # 256 rows x K weights, so rounds at a larger K cost proportionally more.
    wrounds = sum(l.rounds(sram_parts, decode_parts) * l.k / 2048.0 for l in ls)
    return {
        "name": name, "launches": len(ls), "items": items,
        "rounds": rounds, "wrounds": wrounds,
    }


def packed(ls, sram_parts, decode_parts):
    """The same launches fused into one over sum(items)."""
    if not ls:
        return 0, 0.0
    items = sum(l.items for l in ls)
    cap = sram_parts if ls[0].ntok > 1 else min(sram_parts, decode_parts)
    parts = max(min(cap, items), 1)
    rounds = round_up(items, parts)
    k = max(l.k for l in ls)
    return rounds, rounds * k / 2048.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--phase", choices=["decode", "prefill", "all"], default="decode")
    ap.add_argument("--sram-parts", type=int, default=24)
    ap.add_argument("--decode-parts", type=int, default=12)
    args = ap.parse_args()

    launches, passes = parse(args.trace)
    groups = group_by_token(launches)
    if not groups:
        print("no MUL_MAT launches parsed", file=sys.stderr)
        return 2

    phases = []
    for ls in groups:
        ntok = ls[0].ntok
        phases.append(("prefill" if ntok > 1 else "decode", ls))

    # One representative token per phase (the trace repeats the same graph).
    rep = {}
    for ph, ls in phases:
        if ph not in rep:
            rep[ph] = ls

    print(f"trace: {args.trace}")
    print(f"sram_parts={args.sram_parts} decode_parts={args.decode_parts}")
    print()

    for ph in ("prefill", "decode"):
        if ph not in rep or (args.phase != "all" and args.phase != ph):
            continue
        ls = rep[ph]
        print(f"== {ph} token ==")
        print(f"{'launch':26s} {'items':>5s} {'parts':>5s} {'rounds':>6s} {'K':>6s}")
        for l in ls:
            p = l.parts(args.sram_parts, args.decode_parts)
            r = l.rounds(args.sram_parts, args.decode_parts)
            tag = f"  [{l.note}]" if l.note else ""
            print(f"{l.name:26s} {l.items:5d} {p:5d} {r:6d} {l.k:6d}{tag}")
        tot = summarize("TOTAL", ls, args.sram_parts, args.decode_parts)
        print(f"{'TOTAL':26s} {tot['items']:5d} {'':5s} {tot['rounds']:6d}")
        print(f"  weighted rounds (K/2048): {tot['wrounds']:.1f}")
        print()

        # ---- the q/k/v candidates -------------------------------------
        # The pack is PER LAYER: the three (or two) launches of one layer read
        # the same activation and are held/fused into one launch.  Fusing
        # across layers is a different (and unimplementable) form.
        by_name = {}
        for l in ls:
            by_name.setdefault(l.name, []).append(l)

        def pick(prefixes):
            out = []
            for name, ll in by_name.items():
                if any(name.startswith(p) for p in prefixes):
                    out.extend(ll)
            return out

        def by_layer(sel):
            layers = {}
            for l in sel:
                suffix = l.name.rsplit("-", 1)[-1]
                layers.setdefault(suffix, []).append(l)
            return layers

        qkv = pick(["Qcur", "Kcur", "Vcur"])
        vk = pick(["Vcur", "Kcur"])
        for label, sel in (("q/k/v (3-output)", qkv), ("v+k (2-output)", vk)):
            if not sel:
                continue
            base = sum(l.rounds(args.sram_parts, args.decode_parts) for l in sel)
            base_w = sum(l.rounds(args.sram_parts, args.decode_parts) * l.k / 2048.0
                         for l in sel)
            pr = pw = 0.0
            for layer, ll in by_layer(sel).items():
                r, w = packed(ll, args.sram_parts, args.decode_parts)
                pr += r
                pw += w
            d_rounds = base - pr
            print(f"  {label}: {base} rounds -> {pr:.0f} rounds  (saves {d_rounds:.0f})")
            share = 100.0 * (base_w - pw) / tot["wrounds"]
            print(f"    weighted {base_w:.0f} -> {pw:.0f}  "
                  f"saving {share:.2f} % of the token's weighted rounds")
        print()


if __name__ == "__main__":
    sys.exit(main())
