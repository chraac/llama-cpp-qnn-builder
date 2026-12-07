"""Compare the generated text of two llama-cli logs (greedy, fixed prompt).

Strips ANSI CSI sequences and control bytes and the backend's instrumentation
lines (h1246: `[gaudi-...]` chatter and the `ggml-gaudi: launch|q4 trace:` /
knob lines print INSIDE the generated span when a trace knob or -v is on, so
an unfiltered compare reads DIFFERENT on identical text -- the raw logs are now
comparable without a separate filter step), takes the lines strictly between
the echoed prompt line and the `[ Prompt:` perf line, normalises blank lines,
and prints the sha256 of each normalised text plus whether they are identical.

Usage:
    python -I cli_text_diff.py <control.log> <candidate.log> [--prompt "The capital of France is"]
    --keep-instrumentation restores the pre-h1246 behaviour (compare raw spans).
"""
import argparse
import hashlib
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# h1246: the backend's instrumentation, which can appear between the prompt echo
# and the perf line, and can arrive MID-LINE (a `[gaudi-pass-cache]` line can
# land inside a generated line: "We[gaudi-pass-cache] 1536 graph(s) stored ...",
# h1238). The rule below is build_check/h1237/i4_census/filter_cli.py's, the
# validated one: from the tag to the end of its line. Generated text never
# contains "[gaudi-", and a REAL text difference (h1240's failed claim:
# c010d9c1 vs d7a04dbe) does not contain the tag, so it survives untouched.
# h1319 (2026-12-08): the scal pass prints `[h738] scal alloc site=...` lines to
# stderr unconditionally (one per allocation, also mid-line), and they are not
# `[gaudi-...]`. Two identical texts read DIFFERENT on a scal-pass arm (h1319
# Items 0-2), so the tag class is any `[h<digits>` backend tag. Generated text
# does not start a bracket tag with "h" and digits.
CHATTER = re.compile(r"\[(?:gaudi-|h\d+)[^\n]*\n?")
# whole-line instrumentation without the tag (a trace line alone on its line)
INSTR_LINE = re.compile(r"^\s*(?:ggml-gaudi: (?:launch|q4) trace:|CHAIN \d+)")


def extract(path, prompt, keep_instrumentation=False):
    text = open(path, encoding="utf-8", errors="replace").read()
    text = ANSI.sub("", text)
    if not keep_instrumentation:
        text = CHATTER.sub("", text)
        text = INSTR_LINE.sub("", text)
    lines = CTRL.sub("", text).splitlines()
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
    ap.add_argument("--keep-instrumentation", action="store_true")
    ns = ap.parse_args(argv[1:])
    ta, tb = extract(ns.a, ns.prompt, ns.keep_instrumentation), extract(ns.b, ns.prompt, ns.keep_instrumentation)
    for name, t in ((ns.a, ta), (ns.b, tb)):
        print(f"{hashlib.sha256(t.encode('utf-8')).hexdigest()}  {len(t):>4} chars  {name}")
    print("IDENTICAL" if ta == tb else "DIFFERENT")
    if ns.show or ta != tb:
        print("--- a ---\n" + ta + "\n--- b ---\n" + tb)
    return 0 if ta == tb else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
