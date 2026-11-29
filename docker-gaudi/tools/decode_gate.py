#!/usr/bin/env python3
"""decode_gate.py -- the card-free pre-card decode gate (h1167).

Answers ONE question before a 27B slot is spent on a decode hypothesis:

    given a decode hypothesis, is a 27B lane licensed (PROCEED) or not (CLOSE)?

It is the decode analogue of the Amdahl gate.  It is **card-free by
construction**: it loads no model, touches no card, runs no build.  It reads
exactly two things:

  1. the *ladder* -- the one card-free depth-scaling model we already have:
     the h1156 27B tg128 cells 13.61 / 8.75 / 3.31 t/s at -d 0/4096/16384,
     plus the -nkvo 0 cell at d0 (9.77 t/s).  Per-token time T(d) = 1000/tps,
     and the depth-attributable budget is delta(d) = T(d) - T(0).
  2. a handful of *record constants* (rev-cited) that bound the levers the
     earlier rounds already flattened: the h1146 ordering ceiling, the L10
     host residual.

Why the ladder is a legitimate model: T(0) already pays the full GEMV body
(every weight is read once per token, independent of context length), so the
GEMV body is depth-FLAT and cannot be the depth term.  Whatever makes the
d16384 token 302 ms instead of 73.5 ms is therefore *non-body* work.  The
gate prices each hypothesis against that measured delta -- no card required.

The five hypotheses (the plan's item-0 table):

  A ordering-shrink   : can the ordering serialization shrink?
  B gemv-body         : can a decode GEMV body speed decode?
  C host-shrink       : can the host term shrink further?
  D depth-nonbody     : is the depth term a non-body term (worth splitting)?
  E kv-regime-by-depth: does the KV regime (nkvo) effect move with depth?

A hypothesis is PROCEED only when its term is BOTH material (> BAND_PCT of the
relevant token) AND not already floored by a measured bound.  A term below the
band is immaterial (CLOSE); a term at a measured floor with a closed route is
unshrinkable (CLOSE).  See the per-row reason printed in the table.

Exit: 0 = inputs verified and verdicts emitted; 2 = an input is missing, stale
(no expected rev), or drifted outside its pin band (fail closed -- never 0).
"""
import argparse
import os
import re
import sys

# ── the materiality band: a term worth a lane is > 3 % of the token ──────────
BAND_PCT = 3.0

# ── record constants (rev-cited; the levers the prior rounds flattened) ──────
# h1146 (a478efd44): ordering = 14.93 ms = 20.1 % of a 74.24 ms d0 token --
# a CEILING (lower bound).  h1152: the shrinkable serialization (9.68 ms)
# shrinks only via a cheaper wait (S26: 6.2x slower prefill, closed) or NOORDER
# (incoherent, closed), so the coherent route is empty -> floored.
ORDERING_MS = 14.93
ORDERING_TOKEN_MS = 74.24
# L10 (decode-optimizations.md:502): the host pool is drained to a 10.6 ms
# residual (4.75 of it CS submit + the graph-side loop); no further cache buys
# a named sub-band lever.
HOST_RESIDUAL_MS = 10.6

# ── the pinned h1156 (98ed54a09) inputs the log must reproduce (fail closed) ──
PIN_REV = "98ed54a09"
PIN = {
    "d0": 13.61,     # tg128,        -nkvo 1
    "d4096": 8.75,   # tg128 @ d4096
    "d16384": 3.31,  # tg128 @ d16384
    "nk0_d0": 9.77,  # tg128,        -nkvo 0
}
PIN_TOL_PCT = 5.0  # the ladder re-pin band is +-1.18/2.7 %; +-5 % is gross drift

DEFAULT_LOG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "run_logs", "gaudi", "device",
    "bash_._h1156_probe.sh_main.98ed54a09.log",
)

TG_RE = re.compile(r"^tg128( @ d\d+)?$")
NUM_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)")


def parse_log(path):
    """Return {'d0','d4096','d16384','nk0_d0': tps} from the 27B bench rows.

    A 27B row carries an extra -nkvo column when nkvo=1 (9 non-empty fields
    after splitting on '|'); the -nkvo 0 row lacks it (8 fields).  Rows are
    filtered to model '27B' so the 1B cells in the same log never leak in.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None, None
    cells = {}
    for line in text.splitlines():
        if "27B" not in line or "±" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        parts = [p for p in parts if p]
        for i, p in enumerate(parts):
            if not TG_RE.match(p):
                continue
            m = NUM_RE.match(parts[i + 1])
            if not m:
                continue
            val = float(m.group(1))
            nk = 1 if len(parts) >= 9 else 0
            key = p
            if nk == 0:
                cells["nk0_d0"] = val
            elif key == "tg128":
                cells["d0"] = val
            elif key == "tg128 @ d4096":
                cells["d4096"] = val
            elif key == "tg128 @ d16384":
                cells["d16384"] = val
    return text, cells


def verify_pins(cells):
    """Fail closed on a missing cell or a value outside its pin band."""
    errs = []
    for k, want in PIN.items():
        if k not in cells:
            errs.append(f"missing cell {k}")
            continue
        got = cells[k]
        if abs(got - want) > want * PIN_TOL_PCT / 100.0:
            errs.append(f"{k} {got} vs pin {want} (+-{PIN_TOL_PCT}%)")
    return errs


def verdicts(cells):
    """Compute the five PROCEED/CLOSE verdicts from the (verified) cells."""
    t0 = 1000.0 / cells["d0"]
    t4k = 1000.0 / cells["d4096"]
    t16k = 1000.0 / cells["d16384"]
    t_nk0 = 1000.0 / cells["nk0_d0"]

    delta16 = t16k - t0
    band16 = BAND_PCT / 100.0 * t16k
    order_share = ORDERING_MS / ORDERING_TOKEN_MS * 100.0
    host_share = HOST_RESIDUAL_MS / t0 * 100.0
    regime_pen = (t_nk0 - t0) / t0 * 100.0  # nkvo0 slower than nkvo1, d0

    rows = []

    # A -- ordering: material (20.1 % > band) but floored (no coherent route).
    a_mat = order_share > BAND_PCT
    rows.append((
        "A",
        "CLOSE",
        f"CLOSE ordering-shrink: {ORDERING_MS:.2f} ms = {order_share:.1f}% of the "
        f"{ORDERING_TOKEN_MS:.2f} ms token, floored (S26 6.2x prefill, NOORDER "
        f"incoherent)",
        a_mat,
    ))

    # B -- GEMV body: standing rule, the body lane is closed.
    rows.append((
        "B",
        "CLOSE",
        "CLOSE gemv-body: the decode GEMV body lane is CLOSED (standing rule; "
        "a body swap cannot be the depth term -- the body is depth-flat)",
        False,
    ))

    # C -- host: L10 leaves a 10.6 ms residual; no named sub-band lever left.
    rows.append((
        "C",
        "CLOSE",
        f"CLOSE host-shrink: L10 residual {HOST_RESIDUAL_MS:.1f} ms "
        f"({host_share:.1f}% of the d0 token), 4.75 is CS submit; no named "
        f">{BAND_PCT:.0f}% lever left",
        host_share > BAND_PCT,
    ))

    # D -- depth non-body: PROCEED iff the measured depth delta > band.
    d_v = "PROCEED" if delta16 > band16 else "CLOSE"
    rows.append((
        "D",
        d_v,
        f"{d_v} depth-nonbody: delta d0->d16384 = {delta16:.1f} ms "
        f"({delta16 / t16k * 100.0:.1f}% of T16k {t16k:.1f} ms) vs band "
        f"{band16:.1f} ms; GEMV is depth-flat -> the delta is non-body",
        delta16 > band16,
    ))

    # E -- KV regime: PROCEED iff the d0 regime penalty is material (the
    # depth-resolved nk0 ladder is unmeasured; naming that probe licenses it).
    e_v = "PROCEED" if regime_pen > BAND_PCT else "CLOSE"
    rows.append((
        "E",
        e_v,
        f"{e_v} kv-regime-by-depth: nkvo0 is {regime_pen:.1f}% slower at d0 "
        f"(T {t_nk0:.1f} vs {t0:.1f} ms); depth-resolved nk0 absent -> probe = "
        f"the 1B -nkvo 0/1 -d ladder (h1169)",
        regime_pen > BAND_PCT,
    ))
    return rows, dict(t0=t0, t4k=t4k, t16k=t16k, t_nk0=t_nk0,
                      delta16=delta16, band16=band16, order_share=order_share,
                      host_share=host_share, regime_pen=regime_pen)


QUEUE = [
    # (campaign, verdict, why)
    ("h1160", "PROCEED", "D: decode decomposition -- the depth delta is 75.7% of T16k"),
    ("h1161", "PROCEED", "D: decode depth term -- the same measured depth budget"),
    ("h1169", "PROCEED", "E: KV regime x depth -- nkvo penalty is 39% at d0, depth-unresolved"),
    ("h1162", "SKIP", "product lane (multi-slot scaling); not a decode-term hypothesis"),
]


def main(argv):
    ap = argparse.ArgumentParser(description="the card-free pre-card decode gate (h1167)")
    ap.add_argument("--log", default=DEFAULT_LOG, help="the h1156 tip log to read")
    ap.add_argument("--ladder", help="override: d0,d4096,d16384 tps (bypasses the log)")
    ap.add_argument("--nk0", type=float, help="override: nkvo-0 d0 tps")
    ap.add_argument("--no-pin", action="store_true", help="skip the value pin band")
    args = ap.parse_args(argv)

    if args.ladder:
        try:
            d0, d4k, d16k = (float(x) for x in args.ladder.split(","))
        except ValueError:
            print("decode_gate: --ladder wants d0,d4096,d16384", file=sys.stderr)
            return 2
        cells = {"d0": d0, "d4096": d4k, "d16384": d16k}
        cells["nk0_d0"] = args.nk0 if args.nk0 is not None else d0
        text = None
    else:
        if not os.path.isfile(args.log):
            print(f"decode_gate: MISSING input log: {args.log}", file=sys.stderr)
            return 2
        text, cells = parse_log(args.log)
        if cells is None:
            print(f"decode_gate: cannot read {args.log}", file=sys.stderr)
            return 2
        if args.nk0 is not None:
            cells["nk0_d0"] = args.nk0
        if PIN_REV not in (text or ""):
            print(f"decode_gate: log carries no rev={PIN_REV} marker "
                  f"(stale/unattested -- fail closed)", file=sys.stderr)
            return 2
        if not args.no_pin:
            errs = verify_pins(cells)
            if errs:
                for e in errs:
                    print(f"decode_gate: input drift: {e}", file=sys.stderr)
                print("decode_gate: fail closed (re-pin the log, do not edit the values)",
                      file=sys.stderr)
                return 2

    missing = [k for k in PIN if k not in cells]
    if missing:
        print(f"decode_gate: missing cells: {', '.join(missing)}", file=sys.stderr)
        return 2

    rows, m = verdicts(cells)
    print("== decode gate (h1167, card-free; no model, no card, no build) ==")
    print(f"  inputs: ladder {cells['d0']}/{cells['d4096']}/{cells['d16384']} tps -> "
          f"T {m['t0']:.2f}/{m['t4k']:.2f}/{m['t16k']:.2f} ms; "
          f"nk0 d0 {cells['nk0_d0']} tps ({m['t_nk0']:.2f} ms)")
    for r in rows:
        print(f"  VERDICT {r[0]} {r[1]}  {r[2]}")
    for camp, v, why in QUEUE:
        print(f"  QUEUE {camp} {v}  {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
