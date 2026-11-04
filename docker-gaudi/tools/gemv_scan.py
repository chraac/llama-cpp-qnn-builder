#!/usr/bin/env python3
"""Scan every built GEMV kernel for the K42 signature: a hot loop that is still
rolled (one MAC per body) with empty slots and a large schedule-vs-bound gap.

Runs docker-gaudi/tools/tpcasm_slots.py per file and keeps the densest loop
(most mac.i8) per kernel, so the table compares like with like.
"""
import glob
import pathlib
import re
import subprocess
import sys

TOOL = str(pathlib.Path(__file__).resolve().parent / "tpcasm_slots.py")
BODY = re.compile(r"body .*?-> (\d+) cycle-words, (\d+) ops, (\d+) empty words")
# the whole mnemonic list, not just the first token: a kernel whose densest
# loop leads with and.i8/shr.i8 still carries its mac.xN later on the line, and
# the old (\S+) capture silently dropped the shipped q4_0 pair (zp decode and
# the tok_zw tile) from the scan
VPU = re.compile(r"VPU\s+\d+\s+\d+% +(\S.*)$")
BOUND = re.compile(r"slot lower bound: (\d+) words \(scheduled (\d+); ([\d.]+)x")
MAC = re.compile(r"mac\.([a-z0-9_]+?)x(\d+)")


def macs(spec):
    """(i8 MACs, f32 MACs) in a VPU mnemonic list.

    The two are different widths (mac.i8 is the 256-lane weight dot, mac.f32 the
    4-lane block-scale fold), so they must not be summed into one 'MACs' figure:
    71 words / 8 i8 MACs is q6_K's 8.9 w/MAC, while adding the 4 f32 folds
    would report 5.9 and flatter the kernel.
    """
    i8 = f32 = 0
    for part in spec.split(","):
        m = MAC.match(part.strip())
        if not m:
            continue
        if m.group(1).startswith("i8"):
            i8 += int(m.group(2))
        elif m.group(1).startswith("f32"):
            f32 += int(m.group(2))
    return i8, f32


def scan(path):
    try:
        out = subprocess.run([sys.executable, "-I", TOOL, path], capture_output=True,
                             text=True, timeout=120).stdout
    except Exception:
        return None
    best = None
    cur = {}
    for line in out.split("\n"):
        m = BODY.search(line)
        if m:
            cur = {"words": int(m.group(1)), "ops": int(m.group(2)), "empty": int(m.group(3))}
            continue
        m = VPU.search(line)
        if m and cur:
            cur["mac_i8"], cur["mac_f32"] = macs(m.group(1))
            cur["macs"] = cur["mac_i8"] or cur["mac_f32"]
            continue
        m = BOUND.search(line)
        if m and cur:
            cur["bound"] = float(m.group(3))
            if cur.get("macs") and (best is None or cur["macs"] > best["macs"]):
                best = cur
            cur = {}
    return best


if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob(sys.argv[1])):
        b = scan(f)
        if not b:
            continue
        name = f.rsplit("/", 1)[-1].replace("_gaudi2.tpcasm", "")
        rows.append((b["words"] / max(b["macs"], 1), name, b))
    rows.sort()
    print(f"{'kernel':34}{'words':>6}{'macs':>5}{'kind':>6}{'w/MAC':>7}{'empty':>6}{'bound':>7}")
    for wpm, name, b in rows:
        kind = "i8" if b["mac_i8"] else "f32"
        print(f"{name:34}{b['words']:6}{b['macs']:5}{kind:>6}{wpm:7.1f}"
              f"{b['empty']:6}{b['bound']:6.2f}x")
