#!/usr/bin/env python3
"""ship_gate_eval.py -- h1243: ONE ship verdict for a ggml-gaudi lane, from logs
that EXIST.

WHY
  Every ship lane so far hand-rolled its own verdict (h1234, h1237, h1239). This
  tool encodes the project's ship rules so the next lane cannot skip one. It
  reads only logs -- llama-bench logs (the token A/B in BOTH orders), the two
  test-backend-ops battery logs and the two greedy llama-cli logs -- and runs
  nothing: no card, no build, no model.

RULES (the h1243 plan, item 0)
  battery    `N/N tests passed` on BOTH arms (all-pass), candidate_passed >=
             baseline_passed, baseline_passed >= --min-tests (1237 = the dev
             tip's count). A candidate that ran MORE tests is OK -- claiming an
             op adds its op-test cases (h1240sp: 1254 vs 1237, +17) -- and the
             row says so. A missing or unparseable battery log is NOT MEASURED:
             FAIL for a flip, noted for EQUAL / NO-SHIP (nothing ships in those
             two). A battery that FAILED (passed < total) is FAIL whatever tg
             says. A candidate that ran FEWER tests than the baseline (coverage
             lost) or a baseline below the tip's count (the 610/610 hand-built
             h1234 pass) is SHORT: it fails a flip the way a missing log does.
  tg         per container: delta = candidate / baseline - 1 (t/s, positive =
             faster); per order: the mean of its containers. The pre-registered
             band = max(2 x pooled sd, --bar-percent), pooled sd = the mean over
             containers of hypot(baseline sd %, candidate sd %). A win > band in
             BOTH orders with non-overlapping 2-sd bands (cand - 2 sd > base +
             2 sd per container) -> SHIP; every |delta| <= band -> EQUAL; a
             loss < -band in EITHER order -> NO-SHIP; anything else (a win in
             one order only, overlapping 2-sd bands) -> NO-SHIP, unproven.
             The same-arm cross-container spread (max/min - 1 over the
             containers of one arm) is REPORTED, never folded into the band: a
             band widened by the data it judges hides a contradiction (a
             swapped container reads -9.6 % / +10.2 % and a 10 % spread). It
             is a SHIP precondition instead: spread > band -> NO-SHIP, the
             session does not reproduce at this bar.
  pp         pp512 >= -pp-guard (-1 %) in both orders (per-order mean). The
             guard blocks a SHIP (below it -> FAIL); on an EQUAL / NO-SHIP it is
             reported, not failed (h1238's blanket: order 2 at -1.23 %, the
             plan's gate table still reads NO-SHIP).
  text       strip `\\[gaudi-[^\\]]*\\][^\\n]*\\n?` and ANSI / control bytes from
             BOTH logs, then docker-gaudi/tools/cli_text_diff.py on the
             FILTERED files. Unfiltered logs can read DIFFERENT (the chatter
             interleaves mid-token); the gate strips itself. Different -> FAIL.
  provenance every bench / cli / battery log must carry the hlthunk card
             attestation, no MOCK line and no FAULT line; the CANDIDATE's
             content rev must equal --rev. Otherwise FAIL (a misattributed or
             mock log is not a measurement). A baseline log at another rev is
             reported (a two-build A/B, or a stored text reference).
  A rule with no parseable line names the missing input and the verdict is FAIL.

EXIT   0 SHIP   3 EQUAL   1 NO-SHIP   2 FAIL (battery / text / prefill / input)
  Read the code from ${PIPESTATUS[0]} after a pipe, never from $? of a tail.
  ship_gate.sh exec's this file, so the wrapper's code is this code.

USAGE (dry run over existing logs; the filenames follow the round drivers:
       <prefix>_bench_<CONTAINER>_<arm>.<rev>.log,
       <prefix>_battery_<arm>.<rev>.log, <prefix>_cli_<arm>.<rev>.log)
  ship_gate_eval.py --logs DIR --prefix STEM --baseline TAG --candidate TAG --rev REV
      [--orders A:B]            containers per order: order 1 ran baseline->candidate,
                                order 2 candidate->baseline (h1238d: A,A2:B,B2)
      [--battery-prefix STEM]   default <prefix>_battery
      [--cli-prefix STEM]       default <prefix>_cli
      [--cli-baseline LOG] [--cli-candidate LOG]     explicit paths (override;
                                a stored flagless-default text is a legitimate
                                --cli-baseline when only the candidate ran)
      [--battery-baseline LOG] [--battery-candidate LOG]
      [--bench-file CONTAINER=BASE.log,CAND.log]     repeatable, override
      [--bar-percent 1.2] [--pp-guard 1.0] [--min-tests 1237]
      [--decode-test tg64] [--prefill-test pp512] [--prompt TEXT]
      [--mode ship|equal]       the pre-registration: ship = a DEFAULT FLIP
                                (SHIP expected); equal = a NEUTRAL change. The
                                exit code is the verdict's either way.
      [--text-diff-tool PATH]   default cli_text_diff.py beside this file
  ship_gate_eval.py --selftest [--logs DIR] [--keep-plants DIR]
      the plants, each on a COPY under a temp dir: a swapped tg pair, a tg
      regression, one changed text character, pp lowered 2 %, a deleted battery
      log, the 610/610 battery, a MOCK bench / battery / cli log, a
      misattributed content rev, a NO-SHIP without a battery, the h1240sp pair
      with its text made exact (battery +17) -- each must move ONLY its pinned
      dimension (the dims dict is checked exactly) AND name its reason, and
      flip the verdict as the plan's gate table says; then the real cases read
      in place (h1234, h1238, h1238d, h1237, the 457d85ca84 pair, h1240sp).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

EXIT = {"SHIP": 0, "EQUAL": 3, "NO-SHIP": 1, "FAIL": 2}
ORDER_NAME = {0: "order 1", 1: "order 2", 2: "order 3", 3: "order 4"}

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# The plan's item-0 (4) strip: the [gaudi-...] tag, the rest of its line and the
# newline. The newline is load-bearing: the chatter splits a text line mid-token
# ("We[gaudi-...] ...\n need[gaudi-...] ...\n answer ...") -- dropping it too
# re-joins the line; keeping it would leave a spurious line break in the text.
CHATTER = re.compile(r"\[gaudi-[^\]]*\][^\n]*\n?")
ATTEST = "[gaudi-device] hlthunk launcher: card"
MOCK = "[gaudi-device] MOCK launcher"
# The house fault list (docker-gaudi/h1238d_ab.sh): a log carrying one is void.
FAULT_RE = re.compile(r"repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err"
                      r"|CS [0-9]+ not completed|no pass snapshot|submit_at: ioctl failed"
                      r"|staging_upload submit rejected|completion STALLED|Device or resource busy"
                      r"|hlthunk_device_memory_alloc failed")
VALUE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:Â)?±\s*([0-9]+(?:\.[0-9]+)?)")
BENCH_REV = re.compile(r"^build:\s*([0-9a-f]{7,40})", re.M)
CLI_REV = re.compile(r"^build\s*:\s*(?:b\d+-)?([0-9a-f]{7,40})", re.M)
PASSED = re.compile(r"^\s*(\d+)/(\d+) tests passed\s*$", re.M)


# ---------------------------------------------------------------- readers ---

def read_text(path):
    with open(path, "rb") as f:
        return f.read().decode("utf-8", errors="replace")


def file_rev(path):
    """The rev in the session's `<name>.<rev>.log` naming, else '?'."""
    stem = os.path.basename(path)
    if stem.endswith(".log"):
        stem = stem[:-4]
    return stem.rsplit(".", 1)[-1] if "." in stem else "?"


def parse_bench(path, tests):
    """-> ({test: [(mean, sd, model), ...]}, content rev or None)."""
    txt = ANSI.sub("", read_text(path))
    rows = {}
    for line in txt.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        f = [x.strip() for x in line.split("|")]
        for t in tests:
            if t in f:
                after = [x for x in f[f.index(t) + 1:] if x]
                m = VALUE.search(after[0]) if after else None
                if m:
                    rows.setdefault(t, []).append((float(m.group(1)), float(m.group(2)), f[1]))
    m = BENCH_REV.search(txt)
    return rows, (m.group(1) if m else None)


def parse_battery(path):
    """-> [(passed, total), ...] for every `N/N tests passed` line, in order."""
    return [(int(a), int(b)) for a, b in PASSED.findall(read_text(path))]


def provenance(path):
    """-> ([problems], text). A missing file is one problem: the named input."""
    if not os.path.isfile(path):
        return [f"missing input: {path}"], None
    txt = read_text(path)
    probs = []
    if ATTEST not in txt:
        probs.append(f"{path}: no hlthunk card attestation")
    if MOCK in txt:
        probs.append(f"{path}: MOCK launcher")
    m = FAULT_RE.search(txt)
    if m:
        probs.append(f"{path}: FAULT '{m.group(0)}'")
    return probs, txt


def strip_cli(path):
    s = ANSI.sub("", read_text(path))
    s = CHATTER.sub("", s)
    return CTRL.sub("", s)


def text_gate(cli_b, cli_c, tool, prompt, tmpdir):
    """Filter BOTH logs, then cli_text_diff.py on the filtered files.
    -> (status, [(sha, chars), (sha, chars)], detail)."""
    fb = os.path.join(tmpdir, "baseline.filtered.log")
    fc = os.path.join(tmpdir, "candidate.filtered.log")
    for src, dst in ((cli_b, fb), (cli_c, fc)):
        with open(dst, "w", encoding="utf-8", newline="") as f:
            f.write(strip_cli(src))
    r = subprocess.run([sys.executable, "-I", tool, fb, fc, "--prompt", prompt],
                       capture_output=True, encoding="utf-8", errors="replace")
    shas = re.findall(r"^([0-9a-f]{64})\s+(\d+) chars", r.stdout, re.M)
    if r.returncode in (0, 1) and len(shas) == 2:
        return ("IDENTICAL" if r.returncode == 0 else "DIFFERENT"), shas, ""
    detail = (r.stderr.strip() or r.stdout.strip()).splitlines()
    return "UNPARSEABLE", shas, detail[-1] if detail else f"cli_text_diff rc={r.returncode}"


def fmt_stat(mean, sd):
    return f"{mean:.2f} +- {sd:.2f}"


# ---------------------------------------------------------------- verdict ---

def evaluate(ns):
    """-> dict(verdict, tg, tg_why, dims{dim: status}, hard[], soft[], lines[])."""
    orders = [[c.strip() for c in o.split(",") if c.strip()] for o in ns.orders.split(":") if o.strip()]
    conts = [c for o in orders for c in o]
    if len(orders) < 2:
        return _finish("FAIL", None, "--orders needs two orders (A:B = baseline->candidate : "
                       "candidate->baseline)", {"input": "ONE ORDER"},
                       ["--orders needs two orders (A:B)"], [], [], ns.mode)
    tests = (ns.decode_test, ns.prefill_test)
    hard, soft, lines, dims = [], [], [], {}
    mode_txt = ("DEFAULT FLIP (mode ship): SHIP needs a %s win > band in BOTH orders with "
                "non-overlapping 2-sd bands" % ns.decode_test if ns.mode == "ship" else
                "NEUTRAL change (mode equal): nothing flips; EQUAL is the expected verdict")

    # ---- inputs ------------------------------------------------------------
    bat_prefix = ns.battery_prefix or f"{ns.prefix}_battery"
    cli_prefix = ns.cli_prefix or f"{ns.prefix}_cli"
    bench = {}   # container -> (base path, cand path)
    for c in conts:
        bench[c] = ns.bench_file.get(c) or (
            os.path.join(ns.logs, f"{ns.prefix}_bench_{c}_{ns.baseline}.{ns.rev}.log"),
            os.path.join(ns.logs, f"{ns.prefix}_bench_{c}_{ns.candidate}.{ns.rev}.log"))
    bat = {"baseline": ns.battery_baseline or os.path.join(
        ns.logs, f"{bat_prefix}_{ns.baseline}.{ns.rev}.log"),
        "candidate": ns.battery_candidate or os.path.join(
            ns.logs, f"{bat_prefix}_{ns.candidate}.{ns.rev}.log")}
    cli = {"baseline": ns.cli_baseline or os.path.join(
        ns.logs, f"{cli_prefix}_{ns.baseline}.{ns.rev}.log"),
        "candidate": ns.cli_candidate or os.path.join(
        ns.logs, f"{cli_prefix}_{ns.candidate}.{ns.rev}.log")}

    lines.append(f"ship_gate: {ns.prefix}  baseline={ns.baseline}  candidate={ns.candidate}  "
                 f"rev={ns.rev}  logs={ns.logs}")
    lines.append(f"pre-registered: {mode_txt}")
    lines.append("orders: " + " | ".join(",".join(o) for o in orders)
                 + "  (order 1 ran baseline->candidate, order 2 candidate->baseline)")

    # ---- bench: provenance, parse --------------------------------------------
    rows = {}     # (container, arm) -> {test: [(mean, sd, model), ...]}
    input_probs = []
    models = set()
    for c in conts:
        for arm, path in zip(("base", "cand"), bench[c]):
            probs, _ = provenance(path)
            if probs:
                input_probs += probs
                continue
            r, crev = parse_bench(path, tests)
            if arm == "cand" and crev and crev != ns.rev:
                input_probs.append(f"{path}: content rev {crev} != --rev {ns.rev} (misattributed)")
            for t in tests:
                if t not in r:
                    input_probs.append(f"missing input: no '| {t} |' row in {path}")
                    continue
                if len(r[t]) > 1:
                    soft.append(f"{os.path.basename(path)}: {len(r[t])} '{t}' rows, the LAST is used")
                models.add(r[t][0][2])
            rows[(c, arm)] = r
    if len(models) > 1:
        input_probs.append(f"model mismatch across bench logs: {sorted(models)}")
    if input_probs:
        for p in input_probs:
            hard.append(p)
        dims["input"] = "MISSING"
        lines.append("bench: " + "; ".join(input_probs))
        return _finish(None, None, "bench inputs missing", dims, hard, soft, lines, ns.mode)

    # the mtime order cross-check (reported, never fatal: mtimes are transport)
    mt = []
    for i, o in enumerate(orders):
        for c in o:
            tb, tc = (os.path.getmtime(p) for p in bench[c])
            ran = "base->cand" if tb < tc else "cand->base"
            want = "base->cand" if i == 0 else "cand->base"
            mt.append(f"{c} {ran}" + ("" if ran == want else f" (!! expected {want})"))
    lines.append("order by mtime: " + ", ".join(mt))

    # ---- tg / pp numbers ------------------------------------------------------
    per = {}      # container -> the stats below
    for c in conts:
        b = rows[(c, "base")][ns.decode_test][-1]
        cd = rows[(c, "cand")][ns.decode_test][-1]
        pb = rows[(c, "base")][ns.prefill_test][-1]
        pc = rows[(c, "cand")][ns.prefill_test][-1]
        rb, rc = b[1] / b[0] * 100.0, cd[1] / cd[0] * 100.0
        per[c] = dict(db=b[0], sb=b[1], dc=cd[0], sc=cd[1], d=(cd[0] / b[0] - 1.0) * 100.0,
                      pooled=(rb ** 2 + rc ** 2) ** 0.5,
                      nonoverlap=(cd[0] - 2 * cd[1]) > (b[0] + 2 * b[1]),
                      ppb=pb[0], ppc=pc[0], dpp=(pc[0] / pb[0] - 1.0) * 100.0)
    d_orders = [sum(per[c]["d"] for c in o) / len(o) for o in orders]
    pp_orders = [sum(per[c]["dpp"] for c in o) / len(o) for o in orders]
    band_sd = 2.0 * sum(p["pooled"] for p in per.values()) / len(per)
    spread = {}
    for arm in ("b", "c"):
        vals = [p["d" + arm] for p in per.values()]
        spread[arm] = (max(vals) / min(vals) - 1.0) * 100.0
    band_spread = max(spread.values())
    band = max(band_sd, ns.bar_percent)

    lines.append(f"{ns.decode_test} A/B (t/s; per container delta = (candidate/baseline - 1)*100; "
                 f"per order = the mean of its containers):")
    for i, o in enumerate(orders):
        for c in o:
            p = per[c]
            lines.append(f"  {ORDER_NAME.get(i, 'order %d' % (i + 1))}  {c:4s}  "
                         f"{fmt_stat(p['db'], p['sb'])} -> {fmt_stat(p['dc'], p['sc'])}   "
                         f"({p['dc']:.2f}/{p['db']:.2f}-1)*100 = {p['d']:+.2f} %   "
                         f"2-sd [{p['db'] - 2 * p['sb']:.2f},{p['db'] + 2 * p['sb']:.2f}] vs "
                         f"[{p['dc'] - 2 * p['sc']:.2f},{p['dc'] + 2 * p['sc']:.2f}] "
                         f"{'non-overlap' if p['nonoverlap'] else 'OVERLAP'}")
    lines.append("  order means  " + " | ".join(f"{d:+.2f} %" for d in d_orders))
    lines.append(f"  band = max(2 x pooled sd {band_sd:.2f} %, bar {ns.bar_percent:.2f} %) = {band:.2f} %"
                 f"   margin {min(abs(d) for d in d_orders) - band:+.2f} %"
                 f"   [same-arm cross-container spread {band_spread:.2f} %: base {spread['b']:.2f}, "
                 f"cand {spread['c']:.2f} -- reported, a SHIP needs it <= band]")

    wins = [d > band for d in d_orders]
    losses = [d < -band for d in d_orders]
    nonoverlap_all = all(p["nonoverlap"] for p in per.values())
    if any(losses):
        tg = "NO-SHIP"
        tg_why = ("loss outside the band in " + ", ".join(ORDER_NAME[i] for i, l in enumerate(losses) if l)
                  + " (" + ", ".join(f"{d_orders[i]:+.2f} %" for i, l in enumerate(losses) if l) + ")")
    elif all(wins) and nonoverlap_all and band_spread <= band:
        tg = "SHIP"
        tg_why = f"both orders win outside the band {band:.2f} % with non-overlapping 2-sd bands"
    elif not any(wins):
        tg = "EQUAL"
        tg_why = (f"every |delta| <= band {band:.2f} % and <= the same-arm spread {band_spread:.2f} %"
                  if max(abs(d) for d in d_orders) <= band_spread else
                  f"every |delta| <= band {band:.2f} % (but above the same-arm spread {band_spread:.2f} %: "
                  f"a sub-bar effect, not a noise-free zero)")
    else:
        tg = "NO-SHIP"
        inside = [ORDER_NAME[i] for i, w in enumerate(wins) if not w]
        if not all(wins):
            tg_why = "unproven: not a win in both orders (inside the band: " + ", ".join(inside) + ")"
        elif not nonoverlap_all:
            tg_why = "unproven: the 2-sd bands overlap in at least one container"
        else:
            tg_why = (f"unproven: the same-arm spread {band_spread:.2f} % exceeds the band {band:.2f} % "
                      f"-- the session does not reproduce at this bar")
    dims["tg"] = tg
    lines.append(f"  tg verdict: {tg} -- {tg_why}")

    # ---- pp guard: blocks a SHIP; reported on an EQUAL / NO-SHIP --------------------
    pp_ok = all(d >= -ns.pp_guard for d in pp_orders)
    pp_min = min(p["dpp"] for p in per.values())
    dims["pp"] = "OK" if pp_ok else "BELOW GUARD"
    if not pp_ok:
        soft.append(f"prefill guard: {ns.prefill_test} below -{ns.pp_guard:.2f} % in "
                    + ", ".join(f"{ORDER_NAME[i]} {d:+.2f} %" for i, d in enumerate(pp_orders)
                                if d < -ns.pp_guard))
    lines.append(f"{ns.prefill_test} guard (>= -{ns.pp_guard:.2f} % both orders): "
                 + "  ".join(f"{ORDER_NAME[i]} {d:+.2f} %" for i, d in enumerate(pp_orders))
                 + f"  [min container {pp_min:+.2f} %]  -> "
                 + ("OK (report only)" if pp_ok else "BELOW GUARD (fails a SHIP; reported otherwise)"))

    # ---- battery -----------------------------------------------------------------
    bat_lines, bat_failed, bat_unmeasured, bat_unattributed, bat_note, counts = [], False, False, False, "", {}
    for arm in ("baseline", "candidate"):
        path = bat[arm]
        probs, _ = provenance(path)
        if probs:
            counts[arm] = None
            bat_lines.append(f"{arm} {probs[0]}")
            if probs[0].startswith("missing input"):
                bat_unmeasured = True
            else:                      # unattested / MOCK / FAULT: a hard provenance failure
                bat_unattributed = True
                hard += probs
            continue
        got = parse_battery(path)
        if not got:
            counts[arm] = None
            bat_lines.append(f"{arm} {os.path.basename(path)}: no 'N/N tests passed' line")
            bat_unmeasured = True
            continue
        counts[arm] = max(got, key=lambda x: x[1])
        bad = [f"{a}/{b}" for a, b in got if a != b]
        if bad:
            bat_failed = True
            bat_lines.append(f"{arm} {counts[arm][0]}/{counts[arm][1]} tests passed, FAILED rows {bad}")
        else:
            bat_lines.append(f"{arm} {counts[arm][0]}/{counts[arm][1]} tests passed (rev {file_rev(path)})")
    if bat_failed:
        dims["battery"] = "FAILED"
        hard.append("battery FAILED: " + "; ".join(bat_lines))
    elif bat_unattributed:
        dims["battery"] = "UNATTRIBUTED"
    elif bat_unmeasured:
        dims["battery"] = "NOT MEASURED"
        soft.append("battery NOT MEASURED: " + "; ".join(bat_lines))
    else:
        nb, nc = counts["baseline"], counts["candidate"]
        if nb[1] < ns.min_tests:
            dims["battery"] = "SHORT"
            soft.append(f"battery SHORT: baseline {nb[0]}/{nb[1]} below --min-tests {ns.min_tests} "
                        f"-- a battery below the tip's count does not satisfy the gate")
        elif nc[1] < nb[1]:
            dims["battery"] = "SHORT"
            soft.append(f"battery SHORT: candidate {nc[0]}/{nc[1]} ran FEWER tests than baseline "
                        f"{nb[0]}/{nb[1]} (op coverage lost)")
        else:
            dims["battery"] = "OK"
            # claimed ops add their op-test cases: more tests on the candidate
            # is coverage gained, never a count mismatch (h1240sp: +17)
            if nc[1] > nb[1]:
                bat_note = f" (candidate supports +{nc[1] - nb[1]} tests: {nc[1]} vs {nb[1]})"
    lines.append(f"battery (N/N on both arms, candidate >= baseline >= {ns.min_tests}): "
                 + "; ".join(bat_lines) + f"  -> {dims['battery']}{bat_note}")

    # ---- text --------------------------------------------------------------------
    probs = {arm: provenance(cli[arm])[0] for arm in ("baseline", "candidate")}
    missing = [x for arm in ("baseline", "candidate") for x in probs[arm] if x.startswith("missing input")]
    other = [x for arm in ("baseline", "candidate") for x in probs[arm] if not x.startswith("missing input")]
    hard += other                      # an unattested / MOCK / FAULT cli log is a hard failure
    if missing:
        dims["text"] = "NOT MEASURED"
        soft.append("text NOT MEASURED: " + "; ".join(missing))
        lines.append("text: " + "; ".join(missing))
    elif other:
        dims["text"] = "UNATTRIBUTED"
    else:
        tmpdir = tempfile.mkdtemp(prefix="ship_gate_text.")
        try:
            st, shas, detail = text_gate(cli["baseline"], cli["candidate"],
                                         ns.text_diff_tool, ns.prompt, tmpdir)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        dims["text"] = st
        shown = " / ".join(f"{s[:8]}... {n} chars" for s, n in shas) if shas else detail
        lines.append(f"text (filtered: [gaudi-...] chatter + ANSI stripped from BOTH logs, then "
                     f"cli_text_diff.py): {shown}  -> {st}")
        if st != "IDENTICAL":
            hard.append(f"text {st}: {shown}")
        _, ctxt = provenance(cli["candidate"])
        crev = CLI_REV.search(ctxt or "")
        if crev and crev.group(1) != ns.rev:
            hard.append(f"{cli['candidate']}: content rev {crev.group(1)} != --rev {ns.rev} (misattributed)")
            dims["text"] = "UNATTRIBUTED"
        if file_rev(cli["baseline"]) != ns.rev:
            soft.append(f"text baseline is a stored log at rev {file_rev(cli['baseline'])} "
                        f"(--rev {ns.rev}): {os.path.basename(cli['baseline'])}")

    return _finish(None, tg, tg_why, dims, hard, soft, lines, ns.mode)


def _finish(verdict, tg, tg_why, dims, hard, soft, lines, mode):
    if verdict is None:
        if hard:
            verdict = "FAIL"
        elif tg == "SHIP" and soft:
            verdict = "FAIL"
        else:
            verdict = tg
    if verdict != "FAIL":
        for s in soft:   # a FAIL carries them in its VERDICT reason instead
            lines.append("  note: " + s)
    if verdict == "SHIP" and mode == "equal":
        lines.append("  note: a win outside the band where EQUAL was pre-registered -- "
                     "re-register the band before any flip")
    if verdict == "FAIL":
        reason = "; ".join(hard + soft) or "see the rows above"
    elif verdict == "SHIP":
        reason = (f"tg {tg}; pp {dims.get('pp')}; battery {dims.get('battery')}; text {dims.get('text')}"
                  f" -- {tg_why}")
    else:
        reason = f"tg {tg} -- {tg_why}"
    lines.append(f"VERDICT: {verdict}  (exit {EXIT[verdict]})  -- {reason}")
    return {"verdict": verdict, "tg": tg, "tg_why": tg_why, "dims": dims,
            "hard": hard, "soft": soft, "lines": lines}


# ------------------------------------------------------------------ selftest ---

FIXTURE = dict(prefix="h1234_g3", baseline="off", candidate="on", rev="102644a76b",
               battery_prefix="h1234b_g1_full",
               files=["h1234_g3_bench_A_off.{rev}.log", "h1234_g3_bench_A_on.{rev}.log",
                      "h1234_g3_bench_B_off.{rev}.log", "h1234_g3_bench_B_on.{rev}.log",
                      "h1234b_g1_full_off.{rev}.log", "h1234b_g1_full_on.{rev}.log",
                      "h1234_g3_cli_off.{rev}.log", "h1234_g3_cli_on.{rev}.log"])
OK_DIMS = {"tg": "SHIP", "pp": "OK", "battery": "OK", "text": "IDENTICAL"}
_STATS = {"ok": 0, "fail": 0, "real": 0}   # rows the selftest checked


def _ns(logs, **kw):
    """A Namespace for evaluate(): the h1234 fixture's identity by default, so a
    plant needs only the directory. Prefixes derive (<prefix>_battery/_cli)
    unless a case names them -- exactly what main() hands evaluate()."""
    d = dict(logs=logs, prefix=FIXTURE["prefix"], baseline="off", candidate="on", rev=FIXTURE["rev"],
             orders="A:B", battery_prefix=FIXTURE["battery_prefix"], cli_prefix=None,
             cli_baseline=None, cli_candidate=None, battery_baseline=None, battery_candidate=None,
             bench_file={}, bar_percent=1.2, pp_guard=1.0, min_tests=1237, decode_test="tg64",
             prefill_test="pp512", prompt="The capital of France is", mode="ship",
             text_diff_tool=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli_text_diff.py"))
    d.update(kw)
    return argparse.Namespace(**d)


def _plant_bench_value(path, test, new_mean):
    """Rewrite the `mean` of the `mean ± sd` of the LAST `| test |` row, in place
    (the caller works on a copy)."""
    txt = ANSI.sub("", read_text(path))
    out, hit = [], None
    for line in txt.splitlines(keepends=True):
        if test in [x.strip() for x in line.split("|")]:
            hit = len(out)
        out.append(line)
    if hit is None:
        raise SystemExit(f"selftest: no '{test}' row in {path}")
    line = out[hit]
    k = line.rindex(test)
    new = re.sub(r"[0-9]+(?:\.[0-9]+)?(\s*(?:Â)?±)", lambda m: f"{new_mean:.2f}" + m.group(1),
                 line[k:], count=1)
    out[hit] = line[:k] + new
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("".join(out))


def _fixture_dir(logs, root):
    d = os.path.join(root, "fixture")
    os.makedirs(d)
    missing = []
    for f in FIXTURE["files"]:
        src = os.path.join(logs, f.format(rev=FIXTURE["rev"]))
        if not os.path.isfile(src):
            missing.append(src)
            continue
        shutil.copy2(src, d)
    return d, missing


def _case(label, exp_verdict, exp_dims, res, fails, pinned, expect=None):
    """A plant passes when the verdict is the expected one, the dims dict is
    EXACTLY the expected one (the plant moved only its pinned dimension) AND the
    VERDICT line names the expected reason (`expect`) -- a FAIL for the wrong
    reason (an empty log, a missing row) is not the plant."""
    verdict_line = res["lines"][-1]
    blob = "\n".join(res["lines"][-1:] + [l for l in res["lines"]
                                          if l.strip().startswith("note:") or l.startswith("battery (")])
    ok = res["verdict"] == exp_verdict and res["dims"] == exp_dims \
        and (expect is None or expect in blob)
    if not ok:
        fails.append(label)
    _STATS["ok" if ok else "fail"] += 1
    print(f"  {'OK  ' if ok else 'FAIL'} {label:36s} pinned {pinned:8s} verdict {res['verdict']:7s} "
          f"(exit {EXIT[res['verdict']]})  expected {exp_verdict:7s} dims {res['dims']}")
    if expect is not None:
        print(f"       reason: {'named' if expect in blob else 'NOT named: ' + repr(expect)} "
              f"-- {verdict_line[:140]}")
    if not ok:
        for l in res["lines"]:
            print("       | " + l)
    return ok


def selftest(logs, keep=None):
    print(f"=== ship_gate_eval.py --selftest (fixture {FIXTURE['prefix']} at {logs}) ===")
    root = keep or tempfile.mkdtemp(prefix="ship_gate_selftest.")
    fails = []
    try:
        fx, missing = _fixture_dir(logs, root)
        if missing:
            print("selftest: fixture missing (the plants are built on the real h1234 SHIP set):")
            for m in missing:
                print("  " + m)
            return 2
        print("-- control (the real h1234 SHIP set, copied)")
        _case("h1234 flip pair (control)", "SHIP", OK_DIMS, evaluate(_ns(fx)), fails, "none",
              expect="both orders win outside the band")

        print("-- plants (each on its own copy; each must move ONLY its pinned dimension)")
        # (a) swap the two tg64 numbers of container A -> a loss outside the band
        d = os.path.join(root, "p_a_swap")
        shutil.copytree(fx, d)
        a_off = os.path.join(d, "h1234_g3_bench_A_off.102644a76b.log")
        a_on = os.path.join(d, "h1234_g3_bench_A_on.102644a76b.log")
        v_off = parse_bench(a_off, ("tg64",))[0]["tg64"][-1][0]
        v_on = parse_bench(a_on, ("tg64",))[0]["tg64"][-1][0]
        _plant_bench_value(a_off, "tg64", v_on)
        _plant_bench_value(a_on, "tg64", v_off)
        _case("(a) tg64 swapped in container A", "NO-SHIP", dict(OK_DIMS, tg="NO-SHIP"),
              evaluate(_ns(d)), fails, "tg", expect="loss outside the band in order 1 (-9.60 %)")
        # (a2) a tg regression in BOTH orders, everything else intact
        d = os.path.join(root, "p_a2_regress")
        shutil.copytree(fx, d)
        for c in ("A", "B"):
            _plant_bench_value(os.path.join(d, f"h1234_g3_bench_{c}_on.102644a76b.log"), "tg64", 14.30)
        res = evaluate(_ns(d))
        _case("(a2) tg64 regression both orders", "NO-SHIP", dict(OK_DIMS, tg="NO-SHIP"), res, fails, "tg",
              expect="loss outside the band in order 1, order 2")
        # (b) one character of the candidate's text
        d = os.path.join(root, "p_b_text")
        shutil.copytree(fx, d)
        p = os.path.join(d, "h1234_g3_cli_on.102644a76b.log")
        txt = read_text(p)
        j = txt.index("Paris.", txt.index("> The capital of France is"))
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(txt[:j] + "Parsi." + txt[j + 6:])
        _case("(b) one text character changed", "FAIL", dict(OK_DIMS, text="DIFFERENT"),
              evaluate(_ns(d)), fails, "text", expect="text DIFFERENT")
        # (c) pp lowered 2 % on the candidate
        d = os.path.join(root, "p_c_pp")
        shutil.copytree(fx, d)
        for c in ("A", "B"):
            p = os.path.join(d, f"h1234_g3_bench_{c}_on.102644a76b.log")
            _plant_bench_value(p, "pp512", parse_bench(p, ("pp512",))[0]["pp512"][-1][0] * 0.98)
        _case("(c) pp512 lowered 2 % both arms", "FAIL", dict(OK_DIMS, pp="BELOW GUARD"),
              evaluate(_ns(d)), fails, "pp", expect="prefill guard: pp512 below -1.00 %")
        # (d) the candidate's battery log deleted
        d = os.path.join(root, "p_d_battery")
        shutil.copytree(fx, d)
        os.remove(os.path.join(d, "h1234b_g1_full_on.102644a76b.log"))
        _case("(d) candidate battery log deleted", "FAIL", dict(OK_DIMS, battery="NOT MEASURED"),
              evaluate(_ns(d)), fails, "battery", expect="battery NOT MEASURED")
        # (e) the 610/610 hand-built pair as the battery (real logs, another rev)
        b610 = [os.path.join(logs, f"h1234_g1_full_{a}.457d85ca84.log") for a in ("off", "on")]
        if all(os.path.isfile(x) for x in b610):
            _case("(e) battery 610/610 (below the tip)", "FAIL", dict(OK_DIMS, battery="SHORT"),
                  evaluate(_ns(fx, battery_baseline=b610[0], battery_candidate=b610[1])), fails, "battery",
                  expect="battery SHORT: baseline 610/610 below --min-tests 1237")
        else:
            print("  --    (e) skipped: the 610/610 logs are not in this tree")
        # (f) a MOCK bench log is not a measurement (read BEFORE reopening for
        #     write: an open(p, "w") truncates, and a read after it is empty --
        #     that plant would fail for "no attestation", not for MOCK)
        d = os.path.join(root, "p_f_mock")
        shutil.copytree(fx, d)
        p = os.path.join(d, "h1234_g3_bench_A_on.102644a76b.log")
        txt = read_text(p)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write("[gaudi-device] MOCK launcher\n" + txt)
        _case("(f) MOCK launcher line planted", "FAIL", {"input": "MISSING"}, evaluate(_ns(d)), fails,
              "input", expect="MOCK launcher")
        # (g) a NO-SHIP without a battery: NOTED, the verdict stands
        d = os.path.join(root, "p_g_noship_nobattery")
        shutil.copytree(os.path.join(root, "p_a2_regress"), d)
        os.remove(os.path.join(d, "h1234b_g1_full_on.102644a76b.log"))
        _case("(g) NO-SHIP + battery deleted", "NO-SHIP", dict(OK_DIMS, tg="NO-SHIP", battery="NOT MEASURED"),
              evaluate(_ns(d)), fails, "battery", expect="battery NOT MEASURED")
        # (h) a misattributed log: the content rev is not --rev
        d = os.path.join(root, "p_h_rev")
        shutil.copytree(fx, d)
        p = os.path.join(d, "h1234_g3_bench_A_on.102644a76b.log")
        txt = read_text(p)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(txt.replace("build: 102644a76b", "build: deadbee000"))
        _case("(h) content rev != --rev", "FAIL", {"input": "MISSING"}, evaluate(_ns(d)), fails,
              "input", expect="content rev deadbee000")
        # (i) a MOCK battery log: an unattributed battery is a hard failure, not
        #     "NOT MEASURED" (which only blocks a flip)
        d = os.path.join(root, "p_i_mock_battery")
        shutil.copytree(fx, d)
        p = os.path.join(d, "h1234b_g1_full_on.102644a76b.log")
        txt = read_text(p)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write("[gaudi-device] MOCK launcher\n" + txt)
        _case("(i) MOCK battery log", "FAIL", dict(OK_DIMS, battery="UNATTRIBUTED"), evaluate(_ns(d)),
              fails, "battery", expect="MOCK launcher")
        # (j) a MOCK cli log
        d = os.path.join(root, "p_j_mock_cli")
        shutil.copytree(fx, d)
        p = os.path.join(d, "h1234_g3_cli_on.102644a76b.log")
        txt = read_text(p)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write("[gaudi-device] MOCK launcher\n" + txt)
        _case("(j) MOCK cli log", "FAIL", dict(OK_DIMS, text="UNATTRIBUTED"), evaluate(_ns(d)),
              fails, "text", expect="MOCK launcher")

        print("-- real cases (the dry-run proof, read in place)")
        real = [
            ("h1234 flip 102644a76b", "SHIP", dict(prefix="h1234_g3", baseline="off", candidate="on",
                rev="102644a76b", battery_prefix="h1234b_g1_full"), OK_DIMS, "both orders win outside the band"),
            ("h1238 blanket p24", "NO-SHIP", dict(prefix="h1238_ab", baseline="def", candidate="p24",
                rev="c7fe10a43c", battery_prefix=None),
                dict(OK_DIMS, tg="NO-SHIP", pp="BELOW GUARD", battery="NOT MEASURED"),
                "loss outside the band in order 1, order 2 (-2.00 %, -1.89 %)"),
            ("h1238d gate/up 18 (2+2)", "EQUAL", dict(prefix="h1238d", baseline="def", candidate="p18",
                rev="9b8728e16d", orders="A,A2:B,B2", battery_prefix=None,
                cli_baseline=os.path.join(logs, "h1234_g3_cli_on.102644a76b.log")),
                dict(OK_DIMS, tg="EQUAL", battery="NOT MEASURED"), "tg EQUAL"),
            ("h1237 xr state (mode equal)", "EQUAL", dict(prefix="h1237_i4", baseline="def", candidate="xr",
                rev="ebcf9fa8d1", battery_prefix=None, mode="equal"), dict(OK_DIMS, tg="EQUAL"), "tg EQUAL"),
            ("h1234 pair at 457d85ca84 (610)", "FAIL", dict(prefix="h1234_g3", baseline="off", candidate="on",
                rev="457d85ca84", battery_prefix="h1234_g1_full"), dict(OK_DIMS, battery="SHORT"),
                "battery SHORT: baseline 610/610 below --min-tests 1237"),
            # the first SOFTPLUS-claim candidate (dev 739169707, reverted): text
            # differs (c010d9c1, 276 chars); tg wins; battery all-pass on both
            # arms with the candidate running 17 MORE op tests (claimed SOFTPLUS)
            # -> FAIL on TEXT ONLY, battery OK
            ("h1240sp SOFTPLUS claim 68a99fab73", "FAIL", dict(prefix="h1240sp", baseline="off", candidate="def",
                rev="68a99fab73", battery_prefix="h1240sp_battery", cli_prefix="h1240sp_cli"),
                dict(OK_DIMS, text="DIFFERENT"),
                "text DIFFERENT: d7a04dbe... 261 chars / c010d9c1... 276 chars"),
        ]
        for label, exp, kw, exp_dims, expect in real:
            try:
                res = evaluate(_ns(logs, **kw))
            except Exception as e:  # a real case that cannot even be read is named, not a crash
                fails.append(label)
                print(f"  FAIL {label:36s} pinned {'real':8s} raised {type(e).__name__}: {e}")
                continue
            _case(label, exp, exp_dims, res, fails, "real", expect=expect)
            _STATS["real"] += 1
            if label.startswith("h1240sp"):
                for l in res["lines"]:
                    if l.startswith("battery (") or "tg verdict" in l or l.startswith("text ("):
                        print("       | " + l[:150])

        # (k) that pair on a copy with the candidate's cli replaced by the
        #     baseline's: text identical -> SHIP. Proves the amended battery
        #     rule (+17 tests on the candidate) lets a text-exact win through.
        sp = [f"h1240sp_bench_{c}_{a}.68a99fab73.log" for c in ("A", "B") for a in ("off", "def")] + [
            "h1240sp_battery_off.68a99fab73.log", "h1240sp_battery_def.68a99fab73.log",
            "h1240sp_cli_off.68a99fab73.log", "h1240sp_cli_def.68a99fab73.log"]
        if all(os.path.isfile(os.path.join(logs, f)) for f in sp):
            d = os.path.join(root, "p_k_h1240sp_text_exact")
            os.makedirs(d)
            for f in sp:
                shutil.copy2(os.path.join(logs, f), d)
            shutil.copy2(os.path.join(d, "h1240sp_cli_off.68a99fab73.log"),
                         os.path.join(d, "h1240sp_cli_def.68a99fab73.log"))
            res = evaluate(_ns(d, prefix="h1240sp", baseline="off", candidate="def", rev="68a99fab73",
                               battery_prefix="h1240sp_battery", cli_prefix="h1240sp_cli"))
            _case("(k) h1240sp cli_def := cli_off (text exact)", "SHIP", OK_DIMS, res, fails, "text",
                  expect="candidate supports +17 tests: 1254 vs 1237")
            for l in res["lines"]:
                if l.startswith("battery (") or l.startswith("text ("):
                    print("       | " + l[:150])
            # (l) the same copy with the battery arms swapped: the candidate ran
            #     FEWER tests than the baseline (coverage lost) -> SHORT, fails a flip
            _case("(l) h1240sp battery arms swapped (fewer)", "FAIL", dict(OK_DIMS, battery="SHORT"),
                  evaluate(_ns(d, prefix="h1240sp", baseline="off", candidate="def", rev="68a99fab73",
                               battery_prefix="h1240sp_battery", cli_prefix="h1240sp_cli",
                               battery_baseline=os.path.join(d, "h1240sp_battery_def.68a99fab73.log"),
                               battery_candidate=os.path.join(d, "h1240sp_battery_off.68a99fab73.log"))),
                  fails, "battery", expect="ran FEWER tests than baseline")
        else:
            print("  --    (k) skipped: the h1240sp logs are not in this tree")
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
    if fails:
        print(f"selftest: FAIL ({len(fails)}): " + ", ".join(fails))
        return 1
    print(f"selftest: PASS ({_STATS['ok']} rows OK: {_STATS['real']} real cases read in place + "
          f"{_STATS['ok'] - _STATS['real']} plants on copies; every plant moved only its pinned "
          f"dimension and flipped the verdict)")
    return 0


#---------------------------------------------------------------------- main ---

def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(prog="ship_gate_eval.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default=os.path.join(here, "..", "..", "run_logs", "gaudi", "device"))
    ap.add_argument("--prefix")
    ap.add_argument("--baseline")
    ap.add_argument("--candidate")
    ap.add_argument("--rev")
    ap.add_argument("--orders", default="A:B")
    ap.add_argument("--battery-prefix")
    ap.add_argument("--cli-prefix")
    ap.add_argument("--cli-baseline")
    ap.add_argument("--cli-candidate")
    ap.add_argument("--battery-baseline")
    ap.add_argument("--battery-candidate")
    ap.add_argument("--bench-file", action="append", default=[], metavar="CONTAINER=BASE,CAND")
    ap.add_argument("--bar-percent", type=float, default=1.2)
    ap.add_argument("--pp-guard", type=float, default=1.0)
    ap.add_argument("--min-tests", type=int, default=1237)
    ap.add_argument("--decode-test", default="tg64")
    ap.add_argument("--prefill-test", default="pp512")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--mode", choices=("ship", "equal"), default="ship")
    ap.add_argument("--text-diff-tool", default=os.path.join(here, "cli_text_diff.py"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--keep-plants", metavar="DIR",
                    help="with --selftest: build the plants under DIR and keep them (the shell "
                         "wrapper pipes the real CLI through tail on them for the pipe-trap rows)")
    ns = ap.parse_args(argv[1:])
    if ns.selftest:
        return selftest(os.path.abspath(ns.logs), os.path.abspath(ns.keep_plants) if ns.keep_plants else None)
    missing = [k for k in ("prefix", "baseline", "candidate", "rev") if not getattr(ns, k)]
    if missing:
        ap.error("missing required arguments: " + ", ".join("--" + k.replace("_", "-") for k in missing))
    bench_file = {}
    for spec in ns.bench_file:
        c, _, rest = spec.partition("=")
        b, _, cd = rest.partition(",")
        if not (c and b and cd):
            ap.error(f"--bench-file {spec!r}: want CONTAINER=BASE.log,CAND.log")
        bench_file[c] = (b, cd)
    ns.bench_file = bench_file
    ns.logs = os.path.abspath(ns.logs)
    res = evaluate(ns)
    print("\n".join(res["lines"]))
    return EXIT[res["verdict"]]


if __name__ == "__main__":
    sys.exit(main(sys.argv))
