#!/usr/bin/env python3
"""launch_wall_token.py -- is a per-launch wall a share of the decode token?

h1279 item 2, the pre-gate for every future probe. A wall measured at a
geometry the token never reaches is NOT the class cost. The class share is
    launches/token  x  wall/launch  x  recovery
and the rule MULTIPLIES; it never compares a single launch with a token.

The tool joins the token's launched-GEMV census (a launch trace, parsed with
the same rule as docker-gaudi/tools/h1251_token_account.py: a pure-decode
segment has n_tok == 1 and closes at result_output) to a table of measured
walls, and prints one row per wall:

  launches/token, wall/launch, wall ms, share, recovery, ceiling,
  matched | upper | incomparable, verdict vs bar

plus a `no matching-geometry wall` line for every trace geometry no wall
covers. It refuses to multiply a wall whose (K, N, items/chunk) is absent from
the trace, and it never prints a wall/token ratio that skips launches/token.

geometry match = (K, N, items/chunk) equal on both sides (decode-optimizations
                 §5 trap: the match is not (K, N) alone)
fan-out class  = the wall's TPCs vs the class's token fan-out (`token_tpcs` in
                 the CSV, default 12 -- the documented decode ceiling, §2.3):
                   tpcs == token_tpcs -> matched        (clear 1 x bar)
                   tpcs  > token_tpcs -> upper bound    (clear 2 x bar)
                   tpcs  < token_tpcs -> incomparable
The parse mirrors h1251_token_account.load_trace (same regexes, same
pure-decode rule) and additionally accepts ggml_gemv_q8_0_* bodies.

Usage:
  python -I launch_wall_token.py --trace <trace.log> --walls <walls.csv|-> \
        --token-ms <float> [--bar-percent 1.50]
  python -I launch_wall_token.py --selftest

walls.csv header:  body,K,N,items,tpcs,us,recovery[,token_tpcs]
  us        per-launch median, microseconds
  recovery  measured body improvement at THIS geometry, percent
  token_tpcs optional; the class's token fan-out (default 12)
`--walls -` reads the CSV from stdin.

Exit: 0 ok; 3 a wall with no matching trace geometry or an incomparable
      fan-out (the pre-gate must not be applied); 2 missing/unreadable input
      or a trace with no pure-decode segment.
"""
import argparse
import csv
import os
import re
import sys
import tempfile

TOKEN_TPCS_CEIL = 12  # decode-optimizations.md §2.3: decode fan-out <= 12 TPCs

OP = re.compile(r"\[gaudi-op\] MUL_MAT (\S+) dst \S+ va \S+ ne (\d+) (\d+)")
SHAPE = re.compile(r"q[48] trace: K (\d+) N (\d+) ")
DESC = re.compile(r"launching gemv \(items (\d+), kernel (\S+)\)")
ENTRY = re.compile(r"launch trace: (\S+) entry")
GEMV = ("ggml_gemv_q4_0_", "ggml_gemv_q6_k", "ggml_gemv_q8_0_")

# Cosmetic geometry labels (27B all-decode trace); the match is geometric.
GEOM_LABELS = {
    (5120, 17408, 34): "gate/up",
    (17408, 5120, 10): "ffn_out fused",
    (5120, 12288, 24): "Qcur_full",
    (6144, 5120, 10): "attn/linear_out fused",
    (5120, 10240, 20): "delta in_proj",
    (5120, 6144, 12): "z",
    (5120, 1024, 2): "K/V",
    (5120, 48, 1): "bias_splp+zp N=48",
    (5120, 248320, 970): "LM head q6_K",
}


class InputError(Exception):
    pass


def geom_label(key):
    return GEOM_LABELS.get(key, "K=%d N=%d items=%d" % key)


def parse_trace(path):
    """Mirror h1251_token_account.load_trace; return pure-decode GEMV geoms."""
    last_op = ntok = shape = pending = None
    seg, segs = [], []
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError as e:
        raise InputError("%s: %s" % (path, e.strerror or e))
    with fh:
        for line in fh:
            m = OP.search(line)
            if m:
                last_op, ntok = m.group(1), int(m.group(3))
                continue
            m = SHAPE.search(line)
            if m:
                shape = (int(m.group(1)), int(m.group(2)))
                continue
            m = DESC.search(line)
            if m:
                pending = (int(m.group(1)), m.group(2))
                continue
            m = ENTRY.search(line)
            if not m:
                continue
            k = m.group(1)
            if not k.startswith(GEMV):
                continue
            if shape is None or pending is None:
                continue
            seg.append((last_op, shape[0], shape[1], ntok, pending[0], k))
            pending = None
            if last_op == "result_output":
                segs.append(seg)
                seg = []
    if seg:
        segs.append(seg)
    pure = [s for s in segs if s and all(r[3] == 1 for r in s)]
    if not pure:
        raise InputError("%s: no pure-decode (n_tok=1) segment" % path)
    counts = {}
    for s in pure:
        for r in s:
            key = (r[1], r[2], r[4])
            counts[key] = counts.get(key, 0) + 1
    n = len(pure)
    return {
        "n": n,
        "geoms": {k: v / n for k, v in counts.items()},
        "total": sum(counts.values()) / n,
    }


def load_walls(path):
    try:
        if path == "-":
            fh = sys.stdin
            close = False
        else:
            fh = open(path, newline="", encoding="utf-8", errors="replace")
            close = True
    except OSError as e:
        raise InputError("%s: %s" % (path, e.strerror or e))
    try:
        reader = csv.DictReader(fh)
        raw = list(reader)
    finally:
        if close:
            fh.close()
    if not raw:
        raise InputError("%s: no wall rows" % path)
    out = []
    for i, r in enumerate(raw, 2):
        try:
            tt = (r.get("token_tpcs") or "").strip()
            rec = (r.get("recovery") or "").strip()
            out.append({
                "body": (r.get("body") or "").strip(),
                "K": int(r["K"]), "N": int(r["N"]), "items": int(r["items"]),
                "tpcs": int(r["tpcs"]), "us": float(r["us"]),
                # blank / na / - means the recovery is NOT measured (never 0)
                "recovery": None if rec in ("", "na", "NA", "n/a", "-")
                            else float(rec),
                "token_tpcs": int(tt) if tt else TOKEN_TPCS_CEIL,
            })
        except (KeyError, ValueError, TypeError) as e:
            raise InputError("%s:%d: bad wall row (%s)" % (path, i, e))
    return out


def evaluate(trace, walls, token_ms, bar):
    """Return (wall rows, trace geometries no wall covers)."""
    geoms = trace["geoms"]
    rows = []
    for w in walls:
        key = (w["K"], w["N"], w["items"])
        if key not in geoms:
            rows.append({
                "body": w["body"] or geom_label(key), "key": key,
                "state": "incomparable",
                "reason": "no matching-geometry wall (K,N,items not in the trace)",
            })
            continue
        launches = geoms[key]
        tt = w["token_tpcs"]
        if w["tpcs"] < tt:
            rows.append({
                "body": w["body"], "key": key, "launches": launches,
                "us": w["us"], "state": "incomparable",
                "reason": "fan-out %d < token %d TPCs: INCOMPARABLE"
                          % (w["tpcs"], tt),
            })
            continue
        wall_ms = w["us"] * launches / 1000.0
        share = wall_ms / token_ms * 100.0
        ceiling = None if w["recovery"] is None else share * w["recovery"] / 100.0
        if w["tpcs"] > tt:
            state, gate = "upper", 2.0 * bar
        else:
            state, gate = "matched", bar
        rows.append({
            "body": w["body"], "key": key, "launches": launches,
            "us": w["us"], "wall_ms": wall_ms, "share": share,
            "recovery": w["recovery"], "ceiling": ceiling,
            "state": state, "gate": gate,
            "ok": None if ceiling is None else ceiling >= gate,
        })
    covered = {(w["K"], w["N"], w["items"]) for w in walls}
    uncovered = [
        {"body": geom_label(k), "key": k, "launches": geoms[k]}
        for k in sorted(geoms) if k not in covered
    ]
    return rows, uncovered


def status(rows):
    """3 when any wall cannot be applied; 0 otherwise."""
    return 3 if any(r["state"] == "incomparable" for r in rows) else 0


def render(trace_path, trace, rows, uncovered, token_ms, bar, out):
    out.write("== launch wall vs token  trace=%s\n" % trace_path)
    out.write("== token wall %.3f ms  bar %.2f %%  pure-decode tokens %d  "
              "GEMV launches/token %.1f\n"
              % (token_ms, bar, trace["n"], trace["total"]))
    out.write("\n")
    out.write("%-26s%11s%13s%9s%8s%10s%9s%13s  %s\n"
              % ("body", "launch/tok", "wall/launch", "wall ms", "share",
                 "recovery", "ceiling", "class", "verdict vs bar"))
    out.write("-" * 118 + "\n")
    for r in rows:
        if r["state"] == "incomparable":
            out.write("%-26s%11s%13s%9s%8s%10s%9s%13s  REFUSE  %s\n"
                      % (r["body"], "", "", "", "", "", "", "incomparable",
                         r["reason"]))
            continue
        mark = "*" if r["state"] == "upper" else " "
        if r["recovery"] is None:
            rec, ceil, verdict = "   n/a", "    n/a", "HOLD (recovery not measured)"
            out.write("%-26s%11.1f%10.2fus%9.3f%7.2f%s%9s%8s%s%13s  %s\n"
                      % (r["body"], r["launches"], r["us"], r["wall_ms"],
                         r["share"], mark, rec, ceil, mark, r["state"], verdict))
            continue
        out.write("%-26s%11.1f%10.2fus%9.3f%7.2f%s%9.3f%%%8.2f%s%13s  %s vs %.2f %%\n"
                  % (r["body"], r["launches"], r["us"], r["wall_ms"],
                     r["share"], mark, r["recovery"], r["ceiling"], mark,
                     r["state"], "PASS" if r["ok"] else "FAIL", r["gate"]))
    for u in uncovered:
        out.write("%-26s%11.1f    %s\n"
                  % (u["body"], u["launches"], "no matching-geometry wall"))
    out.write("-" * 118 + "\n")
    out.write("share = launches/token x wall/launch / token; ceiling = share x recovery.\n")
    if any(r["state"] == "upper" for r in rows):
        out.write("* upper bound: the wall was measured above the token's fan-out; "
                  "the recovery is not measured at the token's TPCs, so the "
                  "ceiling is <= the figure and must clear 2 x bar.\n")
    return status(rows)


def run(trace_path, walls_path, token_ms, bar, out):
    trace = parse_trace(trace_path)
    walls = load_walls(walls_path)
    rows, uncovered = evaluate(trace, walls, token_ms, bar)
    return render(trace_path, trace, rows, uncovered, token_ms, bar, out)


# ---------------------------------------------------------------- selftest ---

def _hit(base, K, N, items, kernel, ntok=1):
    return ("[gaudi-op] MUL_MAT %s dst 0x0 va 0x0 ne %d %d\n"
            "q8 trace: K %d N %d N_pad %d, w_q 0x0 w_d 0x0\n"
            "q8 trace: launching gemv (items %d, kernel %s)\n"
            "launch trace: %s entry\n"
            % (base, N, ntok, K, N, N, items, kernel, kernel))


def _wall(body, K, N, items, tpcs, us, recovery, token_tpcs=None):
    w = {"body": body, "K": K, "N": N, "items": items, "tpcs": tpcs,
         "us": us, "recovery": recovery}
    w["token_tpcs"] = TOKEN_TPCS_CEIL if token_tpcs is None else token_tpcs
    return w


def selftest(out):
    tmp = tempfile.mkdtemp(prefix="lwt_selftest_")
    fails = 0

    def check(name, cond, detail=""):
        nonlocal fails
        out.write("[%s] %s%s\n" % ("PASS" if cond else "FAIL", name,
                                   (" -- " + detail) if detail else ""))
        if not cond:
            fails += 1

    # fixture traces
    lm_path = os.path.join(tmp, "lm.trace.log")
    with open(lm_path, "w", encoding="utf-8") as f:
        f.write(_hit("result_output", 5120, 248320, 970, "ggml_gemv_q6_k_lanes"))
    q8_path = os.path.join(tmp, "q8.trace.log")
    with open(q8_path, "w", encoding="utf-8") as f:
        for _ in range(32):
            f.write(_hit("blk0", 2048, 8192, 16, "ggml_gemv_q8_0_lanes"))

    lm = parse_trace(lm_path)
    q8 = parse_trace(q8_path)
    check("trace parse: 27B fixture -> 1 LM-head launch",
          lm["n"] == 1 and abs(lm["geoms"][(5120, 248320, 970)] - 1.0) < 1e-9)
    check("trace parse: q8 fixture -> 32 gate/up launches",
          q8["n"] == 1 and abs(q8["geoms"][(2048, 8192, 16)] - 32.0) < 1e-9)

    # (1) reproduce h1263: 1.96 %, upper, FAIL vs 2 x 1.50
    w = [_wall("LM head q6_K", 5120, 248320, 970, 24, 1884.95, 58.293)]
    rows, unc = evaluate(lm, w, 56.15, 1.50)
    r = rows[0]
    check("h1263 anchor: upper", r["state"] == "upper")
    check("h1263 anchor: launches/token == 1", abs(r["launches"] - 1.0) < 1e-9)
    check("h1263 anchor: share 3.36 %", abs(r["share"] - 3.36) < 0.01,
          "%.4f %%" % r["share"])
    check("h1263 anchor: ceiling 1.96 %", abs(r["ceiling"] - 1.96) < 0.02,
          "%.4f %%" % r["ceiling"])
    check("h1263 anchor: FAIL vs 2 x 1.50 (3.00) %", r["ok"] is False)

    # (2) reproduce h1264: 35.9 % share, 10.7 % ceiling, upper, PASS
    w = [_wall("q8_0 gate/up", 2048, 8192, 16, 16, 82.0, 29.878)]
    rows, unc = evaluate(q8, w, 7.307, 1.50)
    r = rows[0]
    check("h1264 anchor: upper", r["state"] == "upper")
    check("h1264 anchor: launches/token == 32", abs(r["launches"] - 32.0) < 1e-9)
    check("h1264 anchor: share 35.9 %", abs(r["share"] - 35.9) < 0.1,
          "%.4f %%" % r["share"])
    check("h1264 anchor: ceiling 10.7 %", abs(r["ceiling"] - 10.73) < 0.1,
          "%.4f %%" % r["ceiling"])
    check("h1264 anchor: PASS vs 2 x 1.50 (3.00) %", r["ok"] is True)

    # (3) no-wall geometry: a trace class with no wall is refused, not priced
    rows, unc = evaluate(lm, [], 56.15, 1.50)
    check("no-wall geometry: no rows priced", rows == [])
    check("no-wall geometry: LM head listed with launches/token",
          len(unc) == 1 and abs(unc[0]["launches"] - 1.0) < 1e-9)

    # (4) K/N mismatch plant: differ ONLY in N -> INCOMPARABLE, exit 3
    w_bad = [_wall("LM head q6_K", 5120, 248321, 970, 24, 1884.95, 58.293)]
    rows, unc = evaluate(lm, w_bad, 56.15, 1.50)
    check("K/N plant: mismatched N -> incomparable",
          rows[0]["state"] == "incomparable" and
          "no matching-geometry wall" in rows[0]["reason"])
    check("K/N plant: exit code 3", status(rows) == 3)
    check("K/N plant: moves only the pinned dimension",
          (rows[0]["key"][0], rows[0]["key"][2]) == (5120, 970))

    # (5) a single launch compared with a token -> refused, never us/token
    w_one = [_wall("q8_0 gate/up", 2048, 8192, 16, 16, 7000.0, 100.0)]
    rows, unc = evaluate(lm, w_one, 56.15, 1.50)
    check("single-launch plant: absent geometry refused",
          rows[0]["state"] == "incomparable")
    check("single-launch plant: no share/ceiling emitted",
          "share" not in rows[0] and "ceiling" not in rows[0])
    check("single-launch plant: exit code 3", status(rows) == 3)

    # (6) missing trace -> InputError (the CLI maps this to exit 2)
    try:
        parse_trace(os.path.join(tmp, "does-not-exist.log"))
        missing = False
    except InputError:
        missing = True
    check("missing trace: raises InputError -> exit 2", missing)

    # (7) matched fan-out clears 1 x bar with the same ceiling h1263 failed
    w_m = [_wall("LM head q6_K", 5120, 248320, 970, 12, 1884.95, 58.293,
                 token_tpcs=12)]
    rows, _ = evaluate(lm, w_m, 56.15, 1.50)
    r = rows[0]
    check("matched fan-out: state matched",
          r["state"] == "matched" and r["gate"] == 1.50)
    check("matched fan-out: 1.96 % clears 1 x 1.50", r["ok"] is True)

    # (8) a blank recovery is NOT MEASURED, never a pass
    w_h = [_wall("gate/up", 5120, 248320, 970, 12, 1884.95, None,
                 token_tpcs=12)]
    rows, _ = evaluate(lm, w_h, 56.15, 1.50)
    r = rows[0]
    check("recovery not measured: ceiling None, ok None",
          r["ceiling"] is None and r["ok"] is None)
    check("recovery not measured: share still computed",
          abs(r["share"] - 3.36) < 0.01)

    out.write("\nSELFTEST %s\n" % ("PASS" if fails == 0 else "FAIL (%d)" % fails))
    return 0 if fails == 0 else 1


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace")
    ap.add_argument("--walls")
    ap.add_argument("--token-ms", type=float)
    ap.add_argument("--bar-percent", type=float, default=1.5)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(sys.stdout)
    if not (a.trace and a.walls and a.token_ms):
        ap.error("--trace, --walls and --token-ms are required (or --selftest)")
    try:
        return run(a.trace, a.walls, a.token_ms, a.bar_percent, sys.stdout)
    except InputError as e:
        sys.stderr.write("launch_wall_token: %s\n" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
