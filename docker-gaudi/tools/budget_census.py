#!/usr/bin/env python3
"""budget_census.py -- h1278: the two-way census of the kernel budget rows.

The spill and word gates do not police each other's table: check_spill_counts
iterates the built ``*.spill.txt`` (never the rows), and check_word_counts
iterates the ROWS (never the objects). This driver joins the two directions:

  ROW -> measured   every spill/word row names a live built object, and the row
                    is not LOOSER than that object's measured report;
  OBJECT -> rows    every manifest object with a measured report is at/below
                    the default 40/0/0 or has a spill row.

One line per budget row: name, budget, measured, verdict. Verdicts:

  ok         measured equals the budget on every dimension
  looser     measured is below the budget (headroom; a WARN, not a failure)
  tighter    measured is ABOVE the budget (the build gate would reject it)
  NO OBJECT  the row names no built report (a stale tree, or a sim-only body)
  STALE      the report is older than its object (a leftover from an old build)

Exit: 0 clean (looser is a WARN); 1 on ``tighter``, ``STALE`` or ``NO OBJECT``
(excepted only by --allow-sim-only / --allow-no-object, which a NO OBJECT row
for a manifest sim-only object honours); 2 could not run.

The word side reuses ``tpcasm_slots.py``'s "largest innermost loop" so the
census and check_word_counts.cmake derive the same cycle-word number.
"""
import argparse
import importlib.util
import os
import re
import sys

DEFAULT_SPILL_VRF = 40
DEFAULT_SPILL_VLM = 0
DEFAULT_SPILL_SLM = 0
# A report written in the same build as its object lands within a second or
# two; a leftover from an earlier build is minutes/hours older. A small
# tolerance keeps sub-second write ordering from reading as STALE while still
# catching a genuine stale report.
STALE_TOLERANCE_S = 5.0

SPILL_ROW_RE = re.compile(r'^\s*"([A-Za-z0-9_]+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)"')
WORD_ROW_RE = re.compile(r'^\s*"([A-Za-z0-9_]+)[ \t]+(\d+)"')
MANIFEST_ROW_RE = re.compile(r'^\s*"([^"|]+)\|')
VRF_RE = re.compile(r"([0-9]+) VRF registers? used")
SLM_RE = re.compile(r"Spill SLM used: ([0-9]+) bytes")
VLM_RE = re.compile(r"Spill VLM used:.*: ([0-9]+) bytes")


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_manifest(path):
    """name -> LIST_A (field 1 of a `NAME|LIST_A|...` row)."""
    out = {}
    if not os.path.isfile(path):
        return out
    for line in read(path).splitlines():
        m = MANIFEST_ROW_RE.match(line)
        if not m:
            continue
        fields = line.strip().strip('"').split("|")
        if len(fields) < 2:
            continue
        try:
            out[m.group(1)] = int(fields[1])
        except ValueError:
            out[m.group(1)] = 1
    return out


def parse_spill_rows(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    for line in read(path).splitlines():
        m = SPILL_ROW_RE.match(line)
        if m:
            rows.append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return rows


def parse_word_rows(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    for line in read(path).splitlines():
        m = WORD_ROW_RE.match(line)
        if m:
            rows.append((m.group(1), int(m.group(2))))
    return rows


def parse_spill_report(path):
    if not os.path.isfile(path):
        return None
    txt = read(path)
    if "SLM used:" not in txt:
        return None
    def grab(rx):
        m = rx.search(txt)
        return int(m.group(1)) if m else 0
    return (grab(VRF_RE), grab(VLM_RE), grab(SLM_RE))


def load_tpcasm_slots():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "tpcasm_slots.py")
    spec = importlib.util.spec_from_file_location("tpcasm_slots", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cycle_words(tps, path):
    words = tps.parse(path)
    loops = tps.innermost(tps.find_loops(words))
    return max((len(words[l["start"]:l["end"]]) for l in loops), default=0)


def is_stale(report_path, obj_path):
    if not (os.path.isfile(report_path) and os.path.isfile(obj_path)):
        return False
    return os.path.getmtime(obj_path) - os.path.getmtime(report_path) > STALE_TOLERANCE_S


def main(argv):
    ap = argparse.ArgumentParser(description="h1278 budget row <-> measured census")
    ap.add_argument("--dev", help="llama.cpp dev repo root (manifest + budget defaults)")
    ap.add_argument("--kernels", required=True, help="built kernels dir (the *.spill.txt / *.tpcasm)")
    ap.add_argument("--manifest", help="elf_manifest.cmake (default under --dev)")
    ap.add_argument("--spill-budgets", help="spill_budgets.cmake (default under --dev)")
    ap.add_argument("--word-budgets", help="word_budgets.cmake (default under --dev)")
    ap.add_argument("--allow-sim-only", action="store_true",
                    help="a NO OBJECT row whose manifest object is LIST_A=0 is allowed (WARN)")
    ap.add_argument("--allow-no-object", action="append", default=[], metavar="NAME",
                    help="explicitly allow a NO OBJECT row by name (repeatable)")
    ap.add_argument("--strict", action="store_true", help="treat 'looser' as a failure too")
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args(argv)

    kdir = args.kernels
    manifest = args.manifest or (os.path.join(args.dev, "ggml/src/ggml-gaudi/kernels/elf_manifest.cmake")
                                 if args.dev else None)
    spill_budgets = args.spill_budgets or (os.path.join(args.dev, "ggml/src/ggml-gaudi/kernels/spill_budgets.cmake")
                                           if args.dev else None)
    word_budgets = args.word_budgets or (os.path.join(args.dev, "ggml/src/ggml-gaudi/kernels/word_budgets.cmake")
                                         if args.dev else None)

    for label, p in (("manifest", manifest), ("spill-budgets", spill_budgets), ("word-budgets", word_budgets)):
        if not p or not os.path.isfile(p):
            print("budget_census: MISSING %s at %r" % (label, p), file=sys.stderr)
            return 2
    if not os.path.isdir(kdir):
        print("budget_census: MISSING kernels dir %r" % kdir, file=sys.stderr)
        return 2

    man = parse_manifest(manifest)
    spill_rows = parse_spill_rows(spill_budgets)
    word_rows = parse_word_rows(word_budgets)
    tps = load_tpcasm_slots()

    fatal = 0
    n_looser = n_tighter = n_stale = n_noobj = n_ok = 0
    out = []  # (kind, name, budget_str, measured_str, verdict, fatal)

    def shownoobj(name, why):
        nonlocal fatal, n_noobj
        allowed = name in args.allow_no_object or (args.allow_sim_only and man.get(name) == 0)
        n_noobj += 1
        if not allowed:
            fatal += 1
        return "NO OBJECT" + (" (sim-only allowed)" if allowed and why == "sim" else
                              " (allowed)" if allowed else (" (sim-only body)" if why == "sim" else ""))

    for name, bv, ba, bb in spill_rows:
        rep = os.path.join(kdir, name + "_gaudi2.spill.txt")
        obj = os.path.join(kdir, name + "_gaudi2.o")
        measured = parse_spill_report(rep)
        budget_s = "%d/%d/%d" % (bv, ba, bb)
        if measured is None:
            why = "sim" if man.get(name) == 0 else "missing"
            verdict = shownoobj(name, why)
            out.append(("SPILL", name, budget_s, "-", verdict, verdict.startswith("NO OBJECT") and "allowed" not in verdict))
            continue
        meas_s = "%d/%d/%d" % measured
        if is_stale(rep, obj):
            n_stale += 1
            fatal += 1
            verdict = "STALE"
        elif measured[0] > bv or measured[1] > ba or measured[2] > bb:
            n_tighter += 1
            fatal += 1
            verdict = "tighter"
        elif measured[0] < bv or measured[1] < ba or measured[2] < bb:
            n_looser += 1
            if args.strict:
                fatal += 1
            verdict = "looser"
        else:
            n_ok += 1
            verdict = "ok"
        out.append(("SPILL", name, budget_s, meas_s, verdict, verdict in ("tighter", "STALE")))

    for name, bc in word_rows:
        asm = os.path.join(kdir, name + "_gaudi2.tpcasm")
        obj = os.path.join(kdir, name + "_gaudi2.o")
        budget_s = "%d" % bc
        if not os.path.isfile(asm):
            why = "sim" if man.get(name) == 0 else "missing"
            verdict = shownoobj(name, why)
            out.append(("WORD", name, budget_s, "-", verdict, verdict.startswith("NO OBJECT") and "allowed" not in verdict))
            continue
        cw = cycle_words(tps, asm)
        meas_s = "%d" % cw
        if is_stale(asm, obj):
            n_stale += 1
            fatal += 1
            verdict = "STALE"
        elif cw > bc:
            n_tighter += 1
            fatal += 1
            verdict = "tighter"
        elif cw < bc:
            n_looser += 1
            if args.strict:
                fatal += 1
            verdict = "looser"
        else:
            n_ok += 1
            verdict = "ok"
        out.append(("WORD", name, budget_s, meas_s, verdict, verdict in ("tighter", "STALE")))

    # OBJECT-SIDE: a manifest object with a measured report, over the default
    # 40/0/0, and no spill row is unclassified (a 'tighter' on the object side).
    spill_names = {r[0] for r in spill_rows}
    over_default_no_row = 0
    for fn in sorted(os.listdir(kdir)):
        if not fn.endswith("_gaudi2.spill.txt"):
            continue
        name = fn[: -len("_gaudi2.spill.txt")]
        if name not in man or name in spill_names:
            continue  # stale artifact (not in the manifest) or already budgeted
        measured = parse_spill_report(os.path.join(kdir, fn))
        if measured is None:
            continue
        if measured[0] > DEFAULT_SPILL_VRF or measured[1] > DEFAULT_SPILL_VLM or measured[2] > DEFAULT_SPILL_SLM:
            over_default_no_row += 1
            fatal += 1
            print("UNCLASSIFIED %s measured %d/%d/%d over default %d/%d/%d with no row"
                  % (name, measured[0], measured[1], measured[2],
                     DEFAULT_SPILL_VRF, DEFAULT_SPILL_VLM, DEFAULT_SPILL_SLM), file=sys.stderr)

    if args.csv:
        print("kind,name,budget,measured,verdict")
        for kind, name, b, m, v, _f in out:
            print("%s,%s,%s,%s,%s" % (kind, name, b, m, v))
    else:
        print("BUDGET CENSUS  kernels=%s" % kdir)
        print("%-6s %-40s %-14s %-14s %s" % ("kind", "name", "budget", "measured", "verdict"))
        for kind, name, b, m, v, _f in out:
            print("%-6s %-40s %-14s %-14s %s" % (kind, name, b, m, v))
        print()
        print("spill rows=%d word rows=%d | ok=%d looser=%d tighter=%d stale=%d no-object=%d"
              % (len(spill_rows), len(word_rows), n_ok, n_looser, n_tighter, n_stale, n_noobj))
        print("object-side: unclassified (over default, no row)=%d" % over_default_no_row)
        if fatal:
            print("VERDICT: FAIL (%d fatal)" % fatal)
        else:
            print("VERDICT: PASS%s" % (" (looser WARN)" if n_looser else ""))
    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
