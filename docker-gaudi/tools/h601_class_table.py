#!/usr/bin/env python3
"""h601_class_table.py -- the h601 3-cell / per-rep pp512 host class table, as
one reproducible driver.

The h601 table was produced by two scratch files outside both repos
(f:/temp/h601/split_passes.py + spread.py) plus five rep JSONs per cell, so the
class attribution could not be checked from the record.  This file is that
pipeline.  It slices each cell CSV into one measured pass per rep, runs the
COMMITTED prefill_classes.py (same directory) with --warmup 1 on the slice,
takes the per-cell median of the five reps and the 3-cell median, and prints
the same table.

USAGE
  python -I docker-gaudi/tools/h601_class_table.py \
      run_logs/gaudi/device/h601_prof512.5c8d35c45.cell1.csv \
      run_logs/gaudi/device/h601_prof512.5c8d35c45.cell2.csv \
      run_logs/gaudi/device/h601_prof512.5c8d35c45.cell3.csv
  The split-dump log is the CSV path with .csv -> .log; --log-dir DIR overrides.
  --reps 5 (default), --splits N forces the GAUDI graph period, --json also
  dumps the raw per-rep rows.  Exit 0 iff every rep's falsifiers pass and every
  report row (below) is present with its advertised launch count.

THE WINDOW AND THE REPS
  A cell CSV is one process of 27B pp512 (-r 5): six passes of S = 305 GAUDI
  graph_compute rows (the dump has 610 splits = 305 GAUDI + 305 CPU).  Pass 0
  is cold.  Rep k (k = 1..5) is pass k, measured alone: the driver keeps the
  rows with t0 in [start(pass k-1), end(pass k)] and lets prefill_classes.py
  --warmup 1 drop the preceding pass.  No pass is shared by two reps.  The
  window is first GAUDI graph start .. last GAUDI graph end of the measured
  pass; the per-cell window_ms is the median of its five rep windows.

THE FLAT TEST (a threshold, not a measurement)
  A row is "flat@X" when its `spread` (the three cell medians' max-min over
  their median) is <= X %.  X is 2.80 %, the prefill rep-window bracket derived
  at h631 from these cells at rev 5c8d35c45: 4,807.23/4,676.49-1 over the 15
  rep-windows.  It replaces the never-derived 4.6 % (h445's 5.17 ms/token
  decode profiler-print share).  Changing it re-labels rows; it does not move a
  single millisecond.  Re-derive with --flat-pct / H601_FLAT_PCT.

THE CLASSES (what forms each row)
  Every value is NET host milliseconds from prefill_classes.py:
  net = gross - device_inside - copy.
  (a) Gap classes -- CSV `gap` rows, attributed by the CPU split the `## SPLIT`
      dump places between GAUDI split i-1 and i; the class name is the sorted
      SET of that split's op names, and its launches are the inter-graph
      intervals whose bracketing CPU split has that signature.  gross = union
      of the `gap` rows in those intervals; device_inside = union overlap of
      CSV `pass` spans with [min gap start, max gap end] of the interval;
      copy = sum of CSV `copy` rows with b=1 starting in that range.  The h601
      rows:
        "GDN CPY/GATED_DELT/SIGMOID (48)" = signature CPY/GATED_DELT/SIGMOID
            (the CPU split's CPY, GATED_DELT and SIGMOID ops; 48 such splits).
        "2nd split (48)" = CONCAT/CPY/GET_ROWS/RMS_NORM/SCALE/SILU/SSM_CONV.
        "tower (16)" = CONT/MUL_MAT/SIGMOID/SOFT_MAX; its full dump op
            sequence is CONT MUL_MAT SOFT_MAX MUL_MAT CONT CONT SIGMOID.
      The other five gap signatures (RMS_NORM 16, SILU 48, SOFTPLUS 48, ROPE
      32, CPY/GET_ROWS/SCALE 48) are printed too; the 305th CPU split
      (DUP/GET_ROWS, 1) has no inter-graph slot and is never attributed.
  (b) "d2h copy (240)" -- CSV `copy` rows with the b column = 1 (c[5] == 1)
      whose t0 is in the window; value = sum of their durations.  These are
      the host device-to-host transfer spans, 240 per warm pass.
  (c) "graph residual (305)" -- the tool's `graph span not itemized`: union of
      the 305 CSV `graph` spans - union of the CSV `op` rows inside them - the
      sum of `api hlthunk_command_submission` rows in the window.
  (d) "op enqueue subtotal (1,285)" -- union of all CSV `op` rows whose t0 is
      inside the window's graph spans; the 1,285 are MUL_MAT 497, MUL 321,
      RMS_NORM 193, ADD 176, GLU 64, SET_ROWS 32, GET_ROWS 2.  The per-name
      `* enqueue` rows are plain sums by name.
  (e) The other rows (`cs submit inside graphs`, `SIGMOID enqueue`, `h2d
      copy`) follow the same source rules; `pass` spans and `wait_for_cs` are
      brackets, printed and NEVER summed into a class.

DE-OVERLAP RULES (one sentence each)
  copy rows: pairwise disjoint (their union equals their sum to <0.1 ms in all
    three cells), so the d2h class is their direct sum and copy time is never
    added to any other class.
  pass spans: an overlapping bracket -- only the union intersection with a gap
    is subtracted from that gap (device_inside); the spans are never a class.
  gap rows: unioned inside one inter-graph interval while the intervals are
    disjoint by construction, so no gap area is counted twice.
  op rows: unioned (op spans nest/overlap inside a graph span); the graph
    residual subtracts that one union and the cs-submit sum once.
  wait_for_cs: nested inside copy/pass spans; reported as a bracket, never
    subtracted a second time.
  reps: the (pass k-1, pass k) slice exists only to give --warmup 1 a pass to
    drop, so each measured pass appears in exactly one rep.

WHY A NAIVE d2h SUM IS 4,574 ms AND THE CLASS IS 321 ms
  A naive sum of every d2h `copy` row in cell1.csv is 4,574.0 ms because the
  file holds six passes: the cold pass alone carries 737 d2h rows (2,968.5 ms)
  and the five warm passes carry 240 rows each (1,604.7 ms).  That is not an
  overlap -- union == sum for these rows -- it is window selection: the class
  keeps only the 240 rows whose t0 falls in the measured pass.  The driver
  prints this check for every cell.

REPRODUCES (h601 report, per-cell medians)
  window_ms 4704.38 / 4738.10 / 4697.26 ; GDN net_ms 520.4 / 534.5 / 520.6.
"""

import argparse
import collections
import contextlib
import io
import json
import os
import statistics
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.dont_write_bytecode = True   # reproduce without writing __pycache__ into the repo
try:
    import prefill_classes as pc
except ImportError as exc:  # pragma: no cover - configuration error
    raise SystemExit(
        f"h601_class_table: prefill_classes.py must sit next to this file ({HERE}): {exc}")


# The h601 report's row labels -> (prefill_classes class, launch count).
REPORT_ROWS = [
    ("GDN CPY/GATED_DELT/SIGMOID (48)", "CPY/GATED_DELT/SIGMOID", 48),
    ("2nd split (48)", "CONCAT/CPY/GET_ROWS/RMS_NORM/SCALE/SILU/SSM_CONV", 48),
    ("tower (16)", "CONT/MUL_MAT/SIGMOID/SOFT_MAX", 16),
    ("d2h copy (240)", "d2h copy", 240),
    ("graph residual (305)", "graph span not itemized", 305),
    ("op enqueue subtotal (1,285)", "op enqueue subtotal", 1285),
]

ANCHOR_MS = 4796.0   # the h601 report's anchor for the % deltas

# THE FLAT TEST -- a THRESHOLD, and the measurements it judges are unchanged.
#   A row is marked "flat@X" when its `spread` (max-min of the three cell
#   medians / their median) is <= X %.  The bar is the prefill rep-window
#   bracket derived at h631 from the h601 cells at rev 5c8d35c45:
#       4,807.23 / 4,676.49 - 1 = 2.796 %  ->  2.80 %
#   over the 15 rep-windows (5 reps x 3 cells).
#   It replaces 4.6 %, whose only derivation was h445:163 -- "Profiler print
#   cost 5.17 ms/token (4.6 %)" -- a DECODE instrument share, not a prefill
#   window tolerance.  Re-derive without editing: --flat-pct / H601_FLAT_PCT.
#   Changing this constant moves the threshold, never the numbers in the table.
FLAT_PCT = 2.80
FLAT_PCT_REV = "5c8d35c45"
FLAT_PCT_DERIV = "4807.23/4676.49-1 over the 15 rep-windows"


def log_for(csv_path, log_dir):
    stem = os.path.splitext(csv_path)[0]
    return os.path.join(log_dir, os.path.basename(stem) + ".log") if log_dir \
        else stem + ".log"


def graph_period(graphs, dumps, forced):
    """The GAUDI graph_compute rows per pass, as split_passes.py resolves it."""
    if forced:
        return forced, "forced"
    if dumps:
        cand = collections.Counter(
            sum(1 for sp in d if sp["backend"] != "CPU") for d in dumps if d)
        fits = [n for n in cand if n and len(graphs) % n == 0]
        if fits:
            s = max(fits, key=lambda n: (cand[n], n))
            return s, f"split dump ({cand[s]} dump(s) with this GAUDI count)"
        return cand.most_common(1)[0][0], "split dump (no exact period)"
    return 305, "default 305 (no split dump in the log)"


def write_slice(rows, w0, w1, path):
    """The (pass k-1, pass k) pair, byte-for-byte the split_passes.py form."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("kind,name,t0_us,dur_us,a,b,c\n")
        for kind, name, t0, dur, a, b, c in rows:
            if w0 <= t0 <= w1:
                f.write(f"{kind},{name},{t0:.3f},{dur:.3f},{a},{b},{c}\n")


def run_rep(slice_path, log_path):
    """prefill_classes.main in-process; -> its --json block."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pc.main(["prefill_classes.py", slice_path, log_path, "--warmup", "1", "--json"])
    text = buf.getvalue()
    i = text.rfind("\n{\n")
    if i < 0:
        raise SystemExit(f"no json in prefill_classes output for {slice_path}\n"
                         + text[-2000:])
    return json.loads(text[i + 1:])


def run_cell(csv_path, args):
    rows = pc.load_csv(csv_path)
    log_path = log_for(csv_path, args.log_dir)
    dumps, rev = pc.parse_dumps(log_path)
    graphs = sorted((r for r in rows if r[0] == "graph"), key=lambda r: r[2])
    if not graphs:
        raise SystemExit(f"{csv_path}: no graph rows -- nothing to window")
    s, s_src = graph_period(graphs, dumps, args.splits)
    k_passes = len(graphs) // s
    if k_passes < args.reps + 1:
        raise SystemExit(f"{csv_path}: only {k_passes} pass groups of {s} graphs; "
                         f"need {args.reps}+1")
    starts = [graphs[i * s][2] for i in range(k_passes)]
    ends = [graphs[i * s + s - 1][2] + graphs[i * s + s - 1][3]
            for i in range(k_passes)]
    reps = []
    with tempfile.TemporaryDirectory(prefix="h601_") as td:
        for k in range(k_passes - args.reps, k_passes):
            w0 = starts[k - 1] if k > 0 else starts[k]
            w1 = ends[k]
            path = os.path.join(td, f"rep{k - (k_passes - args.reps) + 1}.csv")
            write_slice(rows, w0, w1, path)
            j = run_rep(path, log_path)
            j["rep"] = k - (k_passes - args.reps) + 1
            j["pass_index"] = k
            reps.append(j)
    return {"csv": csv_path, "log": log_path, "rev": rev, "S": s,
            "s_src": s_src, "passes": k_passes, "starts": starts,
            "ends": ends, "rows": rows, "reps": reps}


def d2h_attribution(cell, args):
    """Print why the whole-file d2h sum is not the class: window, not overlap."""
    rows = cell["rows"]
    d2h = [c for c in rows if c[0] == "copy" and c[5] == 1]
    starts, ends, k = cell["starts"], cell["ends"], cell["passes"]
    print(f"  {os.path.basename(cell['csv'])}: whole CSV {len(d2h)} d2h rows = "
          f"{sum(c[3] for c in d2h) / 1000.0:.1f} ms", end="")
    if k > args.reps:
        cold = [c for c in d2h if starts[0] <= c[2] <= ends[0]]
        print(f" (cold pass {len(cold)} rows / "
              f"{sum(c[3] for c in cold) / 1000.0:.1f} ms)", end="")
    parts = []
    for rep in cell["reps"]:
        kk = rep["pass_index"]
        sel = [c for c in d2h if starts[kk] <= c[2] <= ends[kk]]
        u = pc.union_len([(c[2], c[2] + c[3]) for c in sel])
        parts.append(f"pass{kk} {len(sel)} rows={sum(c[3] for c in sel) / 1000.0:.1f} ms"
                     f" (union {u / 1000.0:.1f})")
    print("; " + "; ".join(parts))


def summarize(cells, classname):
    per_cell = []
    for reps in cells:
        vals = [r[classname] / 1000.0 for r in reps if classname in r]
        if not vals:
            return None
        per_cell.append(statistics.median(vals))
    med3 = statistics.median(per_cell)
    spread = 100.0 * (max(per_cell) - min(per_cell)) / med3 if med3 else 0.0
    ratio = 100.0 * (max(per_cell) / min(per_cell) - 1.0) if min(per_cell) else 0.0
    bands = []
    for reps in cells:
        vals = [r[classname] / 1000.0 for r in reps if classname in r]
        bands.append((min(vals), max(vals)))
    return per_cell, med3, spread, ratio, bands


def main(argv):
    ap = argparse.ArgumentParser(description="reproduce the h601 3-cell class table")
    ap.add_argument("cells", nargs="+", help="one profiled pp512 CSV per cell")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--splits", type=int, default=None,
                    help="force the GAUDI graph period (default: from the dump)")
    ap.add_argument("--log-dir", default=None,
                    help="where the split-dump logs live (default: beside the CSVs)")
    ap.add_argument("--json", action="store_true", help="dump the raw per-rep rows")
    ap.add_argument("--flat-pct", type=float,
                    default=float(os.environ.get("H601_FLAT_PCT", FLAT_PCT)),
                    help="the flat-test threshold in percent (default 2.80 = h631's "
                         "%s: %s). Override to re-derive without an edit; it "
                         "moves the bar, not the table."
                         % (FLAT_PCT_REV, FLAT_PCT_DERIV))
    args = ap.parse_args(argv[1:])

    parsed = [run_cell(c, args) for c in args.cells]
    cells = []
    ok = True
    for cell in parsed:
        repdicts = []
        for rep in cell["reps"]:
            d = {row["class"]: row["net_host_us"] for row in rep["rows"]}
            d.update({"__n_" + row["class"]: row["launches"] for row in rep["rows"]})
            d["__window"] = rep["window_us"]
            repdicts.append(d)
            ok = ok and bool(rep["falsifiers_ok"])
        cells.append(repdicts)
        print(f"# {os.path.basename(cell['csv'])} rev "
              f"{cell['rev'][0] if cell['rev'] else '?'} S={cell['S']} "
              f"({cell['s_src']}) passes={cell['passes']} reps={len(cell['reps'])}",
              file=sys.stderr)
        for rep in cell["reps"]:
            print(f"#   rep {rep.get('rep', '?')} (pass {rep['pass_index']}): window "
                  f"{rep['window_us'] / 1000.0:.2f} ms, falsifiers_ok "
                  f"{rep['falsifiers_ok']}", file=sys.stderr)

    win = summarize(cells, "__window")
    if win is None:
        raise SystemExit("no window rows -- the cells produced no table")
    print("WINDOW (ms):", ["%.2f" % v for v in win[0]], "median %.2f" % win[1],
          "spread(max-min/med) %.2f%%" % win[2], "max/min-1 %.2f%%" % win[3])
    print("  anchor %.2f ->" % ANCHOR_MS,
          ["%+.2f%%" % (100 * (v - ANCHOR_MS) / ANCHOR_MS) for v in win[0]])
    print()

    def pct_of(ms, w):
        return 100.0 * ms / w

    names = [k for k in cells[0][0] if not k.startswith("__")]
    order = sorted(names, key=lambda n: -summarize(cells, n)[1])
    flat = args.flat_pct
    print(f"flat test: spread <= {flat:.2f}%  (THRESHOLD h631 {FLAT_PCT_REV} "
          f"{FLAT_PCT_DERIV}; the measurements are unchanged"
          + ("" if abs(flat - FLAT_PCT) < 1e-9 else
             f"; overridden from {FLAT_PCT:.2f}%") + ")")
    print(f"{'class':46} {'c1':>8} {'c2':>8} {'c3':>8} {'med':>8} "
          f"{'%win':>6} {'spread':>7} {'max/min':>7}  verdict")
    for n in order:
        per, med, spread, ratio, bands = summarize(cells, n)
        winmed = win[1]
        verdict = "QUOTABLE@10" if spread <= 10.0 else "RANGE"
        if spread <= flat:
            verdict += f" (flat@{flat:.2f})"
        print(f"{n:46} {per[0]:8.1f} {per[1]:8.1f} {per[2]:8.1f} {med:8.1f} "
              f"{pct_of(med, winmed):6.2f} {spread:6.2f}% {ratio:6.2f}%  {verdict}")
        print(f"{'':46} rep bands: " + " ".join("[%.1f..%.1f]" % b for b in bands))

    print()
    print("the h601 report rows, by label (per-cell medians, ms):")
    for label, cls, want in REPORT_ROWS:
        got = summarize(cells, cls)
        if got is None:
            print(f"  {label:34} MISSING (no `{cls}` row)")
            ok = False
            continue
        per, med, spread, ratio, _ = got
        n = cells[0][0].get("__n_" + cls)
        flag = "" if n is None or n == want else f"  LAUNCHES {n} != {want}"
        if flag:
            ok = False
        print(f"  {label:34} {per[0]:8.1f} {per[1]:8.1f} {per[2]:8.1f} "
              f"= `{cls}`{flag}")

    print()
    print("d2h attribution: naive whole-CSV sum vs the class (per measured pass)")
    for cell in parsed:
        d2h_attribution(cell, args)

    top = [n for n in order if n in ("CPY/GATED_DELT/SIGMOID",
           "CONCAT/CPY/GET_ROWS/RMS_NORM/SCALE/SILU/SSM_CONV",
           "CONT/MUL_MAT/SIGMOID/SOFT_MAX", "d2h copy")]
    print()
    print("ordering per cell (gap classes + d2h, by NET ms):")
    for i in range(3):
        o = sorted(top, key=lambda n: -summarize(cells, n)[0][i])
        print(f"  cell{i + 1}:", " > ".join(o))

    if args.json:
        print()
        print(json.dumps(parsed, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
