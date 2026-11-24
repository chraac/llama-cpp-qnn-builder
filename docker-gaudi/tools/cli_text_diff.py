"""Compare the generated text of two llama-cli logs (greedy, fixed prompt).

Strips ANSI CSI sequences and control bytes, takes the lines strictly between
the echoed prompt line and the `[ Prompt:` perf line, normalises blank lines,
and prints the sha256 of each normalised text plus whether they are identical.

Usage:
    python -I cli_text_diff.py <control.log> <candidate.log> [--prompt "The capital of France is"]
"""
import argparse
import hashlib
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def extract(path, prompt):
    lines = ANSI.sub("", CTRL.sub("", open(path, encoding="utf-8", errors="replace").read())).splitlines()
    start = next((i for i, l in enumerate(lines) if l.strip() == "> " + prompt), None)
    if start is None:
        start = next((i for i, l in enumerate(lines) if l.strip().endswith(prompt)), None)
    if start is None:
        raise SystemExit(f"{path}: prompt echo not found")
    end = next((i for i, l in enumerate(lines) if i > start and l.lstrip().startswith("[ Prompt:")), None)
    if end is None:
        raise SystemExit(f"{path}: perf line not found")
    body = [l.rstrip() for l in lines[start + 1:end]]
    while body and not body[0]:
        body.pop(0)
    while body and not body[-1]:
        body.pop()
    return "\n".join(body)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--show", action="store_true")
    ns = ap.parse_args(argv[1:])
    ta, tb = extract(ns.a, ns.prompt), extract(ns.b, ns.prompt)
    for name, t in ((ns.a, ta), (ns.b, tb)):
        print(f"{hashlib.sha256(t.encode('utf-8')).hexdigest()}  {len(t):>4} chars  {name}")
    print("IDENTICAL" if ta == tb else "DIFFERENT")
    if ns.show or ta != tb:
        print("--- a ---\n" + ta + "\n--- b ---\n" + tb)
    return 0 if ta == tb else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
