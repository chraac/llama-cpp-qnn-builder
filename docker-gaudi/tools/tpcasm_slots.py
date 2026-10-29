"""VLIW bundle audit for a tpc-clang `.tpcasm` dump.

The TPC is a 4-slot VLIW: one op per slot per cycle-word, slots printed in the
dump as `Load ; SPU ; VPU ; Store`. Per-slot instruction *budgets* (tpc guide
"VLIW, four slots") mean the cost of a loop is the number of cycle-words it
occupies, and a slot only binds when its op count is close to that word count.

This tool parses the dump, finds the `loop`/`jmpr` loops, and for any loop body
prints per-slot op counts, nop filler, and the slot lower bound
(`max(ops per slot)` words). Run it on a kernel to answer "which slot saturates
this loop" from emitted bundles instead of a source-level estimate.

Usage:
    python tpcasm_slots.py <file.tpcasm> [--all] [--list]

    (default)  innermost loops, one table each
    --all      every loop, outermost first
    --list     just the loop map (labels, bounds, word counts)
"""

import argparse
import re
import sys

SLOTS = ("Load", "SPU", "VPU", "Store")

LABEL_RE = re.compile(r"^(\.?[\w.$]+):\s*$")
LOOP_RE = re.compile(r"\bloop\s+.*?,\s*(\.?[\w.$]+)\s*$")
JMP_RE = re.compile(r"\bjmpr\s+(\.?[\w.$]+)")


class Word:
    __slots__ = ("slots", "raw")

    def __init__(self, raw):
        # drop trailing comment (`// compressed, part 2 , ...`)
        body = raw.split("//", 1)[0]
        fields = [f.strip() for f in body.split(";")]
        while len(fields) < 4:
            fields.append("")
        self.slots = fields[:4]
        self.raw = raw

    def ops(self):
        """Per-slot mnemonic, or None for an empty/nop slot."""
        out = []
        for f in self.slots:
            if not f or f == "nop":
                out.append(None)
            else:
                out.append(f.split()[0])
        return out

    def is_empty(self):
        return all(o is None for o in self.ops())


def parse(path):
    words = []          # list[(label_or_None, Word, line_no)]
    label = None
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    started = False
    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if not s:
            continue
        if s.startswith("TPC architecture"):
            continue
        if s == "Disassembly of section .text:":
            continue
        if s in ("main:",) or (LABEL_RE.match(s) and not started):
            started = True
        m = LABEL_RE.match(s)
        if m:
            label = m.group(1)
            continue
        if not started:
            continue
        if s.startswith("./") or s.startswith("file format"):
            continue
        words.append((label, Word(ln), i))
    return words


def find_loops(words):
    """Return loops as dicts: label, start, end (exclusive word indices), target."""
    label_pos = {}
    for idx, (lab, _, _) in enumerate(words):
        if lab is not None and lab not in label_pos:
            label_pos[lab] = idx

    loops = []
    for idx, (_, w, _) in enumerate(words):
        for slot in w.slots:
            if not slot or slot == "nop":
                continue
            m = LOOP_RE.search(slot)
            if m and slot.split()[0] == "loop":
                target = m.group(1)
                if target not in label_pos:
                    continue
                # `loop` is the last word of the preheader; body runs from the
                # next word to the target label.
                loops.append({
                    "label": words[idx][0],
                    "start": idx + 1,
                    "end": label_pos[target],
                    "line": words[idx][2],
                })
    # jmpr back edges (do-while form)
    for idx, (_, w, _) in enumerate(words):
        for slot in w.slots:
            if not slot or slot == "nop":
                continue
            m = JMP_RE.search(slot)
            if m and slot.split()[0] == "jmpr":
                target = m.group(1)
                if target in label_pos and label_pos[target] < idx:
                    loops.append({
                        "label": target,
                        "start": label_pos[target],
                        "end": idx,
                        "line": words[idx][2],
                    })
    loops.sort(key=lambda l: (l["start"], -l["end"]))
    return loops


def innermost(loops):
    keep = []
    for i, a in enumerate(loops):
        nested = any(
            b is not a and a["start"] <= b["start"] and b["end"] <= a["end"]
            and (b["start"], b["end"]) != (a["start"], a["end"])
            for b in loops
        )
        if not nested:
            keep.append(a)
    return keep


def report(words, loop):
    body = [w for _, w, _ in words[loop["start"]:loop["end"]]]
    nwords = len(body)
    per_slot = [0] * 4
    mnemonics = [{} for _ in range(4)]
    empty = 0
    for w in body:
        if w.is_empty():
            empty += 1
        for si, op in enumerate(w.ops()):
            if op is not None:
                per_slot[si] += 1
                mnemonics[si][op] = mnemonics[si].get(op, 0) + 1
    total = sum(per_slot)
    print(f"\nloop preheader {loop['label']} (line {loop['line']}): "
          f"body {words[loop['start']][0] or '?'}..{words[loop['end'] - 1][0] or '?'}"
          f" -> {nwords} cycle-words, {total} ops, {empty} empty words")
    print(f"  {'slot':6} {'ops':>4} {'occ':>6}  mnemonics")
    for si, name in enumerate(SLOTS):
        occ = per_slot[si] / nwords if nwords else 0
        top = ", ".join(f"{k}x{v}" for k, v in
                        sorted(mnemonics[si].items(), key=lambda kv: -kv[1]))
        print(f"  {name:6} {per_slot[si]:>4} {occ:>6.0%}  {top}")
    bound = max(per_slot)
    print(f"  slot lower bound: {bound} words "
          f"(scheduled {nwords}; {nwords / bound:.2f}x the bound)")
    return {"words": nwords, "per_slot": per_slot,
            "bound": bound, "empty": empty, "total": total,
            "mnemonics": mnemonics}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("tpcasm")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv[1:])

    words = parse(args.tpcasm)
    loops = find_loops(words)
    sel = loops if args.all else innermost(loops)
    print(f"{args.tpcasm}: {len(words)} words, {len(loops)} loops")
    for lo in sel:
        if args.list:
            print(f"  {lo['label']:12} words {lo['start'] + 1}..{lo['end']} "
                  f"({lo['end'] - lo['start']} words)")
        else:
            report(words, lo)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
