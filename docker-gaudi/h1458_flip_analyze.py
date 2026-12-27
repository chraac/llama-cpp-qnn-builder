#!/usr/bin/env python3
"""Analyze the h1458 GGML_GAUDI_MOE_SLOT_QUANT flagless flip gate.

Inputs (default): run_logs/gaudi/device/
  - bash_._h1458_flip_arm.sh_<mode>_<arm>[_<round>].<rev>.log  (raw command logs)
  - h1458_slot_flip/launch.log (stage times, resets, rc, elapsed)
  - h1458_slot_flip/text_*.stdout.txt (text pair stdout)
Outputs the 16-round table, paired deltas, A/A split, per-run copy state,
text/determinism/guard rows, and each fixed gate clause PASS/FAIL.
"""
import argparse
import glob
import os
import re
import statistics as st

FAULT_PAT = (
    r"tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|"
    r"reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|"
    r"Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device"
)


def read(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def clean(text):
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).replace("\r", "")


def bench(text):
    out = {}
    t = clean(text)
    for line in t.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 8:
            continue
        for idx in range(len(cells) - 2, 0, -1):
            if cells[idx] in ("pp512", "pp32", "tg128", "tg256", "tg16"):
                try:
                    out[cells[idx]] = float(cells[-1].split()[0])
                except (ValueError, IndexError):
                    pass
                break
    return out


def knob(text, name):
    m = re.search(r"^\[gaudi-knobs\].*$", text, re.M)
    if not m:
        return "(missing)"
    m2 = re.search(re.escape(name) + r"=([^ ]+)", m.group(0))
    return m2.group(1) if m2 else "(missing)"


def census(text):
    m = re.search(
        r"L10 census: (\d+) graphs, submitted (\d+) chunks, (\d+) ops over (\d+) flushes, (\d+) host fills",
        text,
    )
    if not m:
        return {}
    return dict(
        graphs=int(m.group(1)),
        chunks=int(m.group(2)),
        ops=int(m.group(3)),
        flushes=int(m.group(4)),
        fills=int(m.group(5)),
    )


def moe_ids(text):
    """(prefill, total, decode): first L10 pass cache v2 line vs final census."""
    v2s = re.findall(
        r"L10 pass cache v2: \d+ graphs, submitted \d+ chunks, \d+ ops over \d+ flushes; refused: .*? (\d+) moe-ids",
        text,
    )
    cen = re.search(
        r"L10 census: \d+ graphs, submitted \d+ chunks, \d+ ops over \d+ flushes, \d+ host fills; refused: .*? (\d+) moe-ids",
        text,
    )
    pre = int(v2s[0]) if v2s else -1
    tot = int(cen.group(1)) if cen else (int(v2s[-1]) if v2s else -1)
    dec = (tot - pre) if pre >= 0 and tot >= 0 else -1
    return pre, tot, dec


def l10_final(text):
    m = re.search(r"L10 pass cache FINAL: (\d+) hits, (\d+) misses \(([0-9.]+) % hit\)", text)
    return (int(m.group(1)), int(m.group(2)), float(m.group(3))) if m else (-1, -1, -1.0)


def timing_state(text):
    d = {}
    m = re.search(r"copy bytes: d2h (\d+) in (\d+) copies, h2d (\d+) in (\d+) copies", text)
    if m:
        d["d2h_bytes"] = int(m.group(1))
        d["d2h_copies"] = int(m.group(2))
        d["h2d_bytes"] = int(m.group(3))
        d["h2d_copies"] = int(m.group(4))
    m = re.search(r"copy sites:.*?stage (\d+) B/(\d+)", text)
    if m:
        d["stage_bytes"] = int(m.group(1))
        d["stage_copies"] = int(m.group(2))
    return d


def parse(text):
    b = bench(text)
    pre, tot, dec = moe_ids(text)
    hits, misses, hitpct = l10_final(text)
    t = clean(text)
    return dict(
        bench=b,
        knob=knob(text, "GGML_GAUDI_MOE_SLOT_QUANT"),
        pc=knob(text, "GGML_GAUDI_PASS_CACHE"),
        lt=knob(text, "GGML_GAUDI_LAUNCH_TIMING"),
        traces=dict(
            claim=knob(text, "GGML_GAUDI_CLAIM_TRACE"),
            op=knob(text, "GGML_GAUDI_OP_TRACE"),
            batch=knob(text, "GGML_GAUDI_BATCH_TRACE"),
            scal=knob(text, "GGML_GAUDI_SCAL_PASS_TRACE"),
            q8=knob(text, "GGML_GAUDI_Q8_TRACE"),
        ),
        fills=t.count("Q4_0 slot arena"),
        kernel_loads=len(re.findall(r"ggml-gaudi: kernel ggml_moe_q4_0_slot_gemv_kc:", t)),
        census=census(text),
        moe_ids=(pre, tot, dec),
        l10=(hits, misses, hitpct),
        faults=len(re.findall(FAULT_PAT, t)),
        attest="hlthunk launcher: card" in t,
        timing=timing_state(text),
        ids=re.findall(r"next_token_ids: n=(\d+) sha=([0-9a-f-]+)", t),
        resp=re.findall(r"stdout_response: bytes=(\d+) sha=([0-9a-f-]+)", t),
        rc_end=re.search(r"--- END \S+ rc=(\d+) ---", text),
    )


def fnum(v):
    return float("nan") if v is None else v


def delta_pct(new, old):
    if old == 0:
        return float("nan")
    return (new / old - 1.0) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="run_logs/gaudi/device")
    ap.add_argument("--rev", default="1c23f02598")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    D = args.dir
    REV = args.rev
    OUT = os.path.join(D, "h1458_slot_flip")
    lines = []

    def p(s=""):
        print(s)
        lines.append(s)

    def raw(mode, arm, rnd=None):
        if rnd is None:
            pat = os.path.join(D, "bash_._h1458_flip_arm.sh_%s_%s.%s.log" % (mode, arm, REV))
        else:
            pat = os.path.join(D, "bash_._h1458_flip_arm.sh_%s_%s_%s.%s.log" % (mode, arm, rnd, REV))
        fs = sorted(glob.glob(pat))
        return fs[0] if fs else ""

    def load(mode, arm, rnd=None):
        path = raw(mode, arm, rnd)
        if not path:
            return None, ""
        text = read(path)
        pr = parse(text)
        pr["path"] = path
        return pr, text

    # launch.log arm resets / rc / times
    launch = read(os.path.join(OUT, "launch.log"))
    arm_meta = {}
    for m in re.finditer(
        r"\[([^\]]+)\] ARM_END (\S+) rc=(\d+) elapsed_s=(\d+) resets=(\S+)->(\S+) fault=(\d+) raw=(\S+)",
        launch,
    ):
        arm_meta[m.group(2)] = dict(
            ts=m.group(1), rc=int(m.group(3)), elapsed=int(m.group(4)),
            r0=m.group(5), r1=m.group(6), fault=int(m.group(7)), raw=m.group(8),
        )
    stage_a_end = ""
    stage_b_start = ""
    for m in re.finditer(r"^\[([^\]]+)\] (.*)$", launch, re.M):
        if "STAGE_A_DONE" in m.group(2):
            stage_a_end = m.group(1)
        if m.group(2).startswith("START stage=B"):
            stage_b_start = m.group(1)

    # ---------------- 16-round timing table ----------------
    rounds = {}
    timing_missing = []
    for arm in ("new", "old"):
        for r in range(1, 17):
            pr, text = load("timing", arm, r)
            if pr is None:
                timing_missing.append((arm, r))
                continue
            rounds.setdefault(r, {})[arm] = (pr, text)

    p("== 16-round 35B Q4 timing table (-p 512 -n 256 -r 3, release tree) ==")
    p("round arm  tg256 t/s      pp512 t/s      knob   L10 hits  arena_fills  moe-ids pre/total/decode  faults  resets")
    tg = {"new": [], "old": []}
    pp = {"new": [], "old": []}
    for r in sorted(rounds):
        for arm in ("new", "old"):
            if arm not in rounds[r]:
                continue
            pr, _ = rounds[r][arm]
            t = pr["bench"].get("tg256", float("nan"))
            q = pr["bench"].get("pp512", float("nan"))
            tg[arm].append(t)
            pp[arm].append(q)
            meta = arm_meta.get("timing_%s_r%d" % (arm, r), {})
            rs = "%s->%s" % (meta.get("r0", "?"), meta.get("r1", "?"))
            p(
                "%5d %-4s %-14.4f %-14.4f %-6s %-8d %-12d %-24s %-7d %s"
                % (
                    r, arm, t, q, pr["knob"], pr["l10"][0], pr["fills"],
                    "%d/%d/%d" % pr["moe_ids"], pr["faults"], rs,
                )
            )
    if timing_missing:
        p("MISSING timing logs: %s" % timing_missing)

    # ---------------- stats / deltas / A/A ----------------
    p("\n== timing statistics ==")
    for arm in ("new", "old"):
        if tg[arm]:
            p(
                "tg256 %-3s n=%d mean=%.4f min=%.4f max=%.4f | pp512 mean=%.4f min=%.4f max=%.4f"
                % (
                    arm, len(tg[arm]), st.mean(tg[arm]), min(tg[arm]), max(tg[arm]),
                    st.mean(pp[arm]), min(pp[arm]), max(pp[arm]),
                )
            )
    tg_pct = pp_pct = float("nan")
    if tg["new"] and tg["old"]:
        tg_pct = delta_pct(st.mean(tg["new"]), st.mean(tg["old"]))
        pp_pct = delta_pct(st.mean(pp["new"]), st.mean(pp["old"]))
        p("tg256 new vs old mean=%+.2f%% | pp512 new vs old mean=%+.2f%%" % (tg_pct, pp_pct))
    p("\n== paired deltas (new vs old, same round) ==")
    paired = []
    for r in sorted(rounds):
        if "new" in rounds[r] and "old" in rounds[r]:
            a = rounds[r]["old"][0]["bench"].get("tg256", float("nan"))
            b = rounds[r]["new"][0]["bench"].get("tg256", float("nan"))
            d = delta_pct(b, a)
            paired.append(d)
            p("round %2d: old=%.4f new=%.4f delta=%+.2f%%" % (r, a, b, d))
    if paired:
        p("paired deltas: mean=%+.2f%% min=%+.2f%% max=%+.2f%%" % (st.mean(paired), min(paired), max(paired)))

    p("\n== A/A split (old arm only) ==")
    odd = [rounds[r]["old"][0]["bench"]["tg256"] for r in rounds if r % 2 == 1 and "old" in rounds[r]]
    even = [rounds[r]["old"][0]["bench"]["tg256"] for r in rounds if r % 2 == 0 and "old" in rounds[r]]
    if odd and even:
        p(
            "old odd rounds (second) mean=%.4f n=%d | old even rounds (first) mean=%.4f n=%d | odd-even=%+.2f%% | old range=%.4f..%.4f (%.2f%%)"
            % (
                st.mean(odd), len(odd), st.mean(even), len(even),
                delta_pct(st.mean(odd), st.mean(even)),
                min(tg["old"]), max(tg["old"]),
                (max(tg["old"]) / min(tg["old"]) - 1.0) * 100.0 if min(tg["old"]) else float("nan"),
            )
        )
    new_odd = [rounds[r]["new"][0]["bench"]["tg256"] for r in rounds if r % 2 == 1 and "new" in rounds[r]]
    new_even = [rounds[r]["new"][0]["bench"]["tg256"] for r in rounds if r % 2 == 0 and "new" in rounds[r]]
    if new_odd and new_even:
        p(
            "new odd rounds (first)  mean=%.4f n=%d | new even rounds (second) mean=%.4f n=%d | odd-even=%+.2f%% | new range=%.4f..%.4f (%.2f%%)"
            % (
                st.mean(new_odd), len(new_odd), st.mean(new_even), len(new_even),
                delta_pct(st.mean(new_odd), st.mean(new_even)),
                min(tg["new"]), max(tg["new"]),
                (max(tg["new"]) / min(tg["new"]) - 1.0) * 100.0 if min(tg["new"]) else float("nan"),
            )
        )

    # ---------------- per-run copy state ----------------
    p("\n== per-run copy state (timing arms; [gaudi-timing] summary) ==")
    p("round arm  d2h_bytes/copies  h2d_bytes/copies  stage_img_bytes/copies")
    for r in sorted(rounds):
        for arm in ("new", "old"):
            if arm not in rounds[r]:
                continue
            tm = rounds[r][arm][0]["timing"]
            p(
                "%5d %-4s %s/%s  %s/%s  %s/%s"
                % (
                    r, arm,
                    tm.get("d2h_bytes", "?"), tm.get("d2h_copies", "?"),
                    tm.get("h2d_bytes", "?"), tm.get("h2d_copies", "?"),
                    tm.get("stage_bytes", "?"), tm.get("stage_copies", "?"),
                )
            )

    # ---------------- stage gap ----------------
    p("\n== stage split / card-sharing gap ==")
    p("stage A ended : %s" % (stage_a_end or "(missing)"))
    p("stage B began : %s" % (stage_b_start or "(missing)"))
    p("both arms paused after timing round 8 (each arm n=8 timing runs in stage A)")

    # ---------------- preflight sanity27 ----------------
    p("\n== preflight sanity27 (new arm, 27B Q4) ==")
    san, s_text = load("sanity27", "new")
    sanity_ok = False
    if san:
        t = san["bench"].get("tg256", float("nan"))
        q = san["bench"].get("pp512", float("nan"))
        meta = arm_meta.get("sanity27", {})
        sanity_ok = (
            21.0 <= t <= 23.5 and san["knob"] == "(unset)" and san["fills"] == 0
            and san["l10"][0] > 0 and san["pc"] == "1" and san["faults"] == 0
            and meta.get("r0") == meta.get("r1") and meta.get("rc") == 0
        )
        p(
            "tg256=%.4f pp512=%.4f knob=%s PASS_CACHE=%s L10_hits=%d arena_fills=%d faults=%d resets=%s->%s rc=%s -> %s"
            % (
                t, q, san["knob"], san["pc"], san["l10"][0], san["fills"], san["faults"],
                meta.get("r0", "?"), meta.get("r1", "?"), meta.get("rc", "?"),
                "PASS" if sanity_ok else "FAIL",
            )
        )
    else:
        p("missing sanity27 log -> FAIL")

    # ---------------- text pair ----------------
    p("\n== text pair (35B Q4 greedy 64 tokens) ==")
    text_pr = {}
    for arm in ("new", "old"):
        pr, text = load("text", arm)
        text_pr[arm] = pr
    text_ok = False
    if text_pr.get("new") and text_pr.get("old"):
        n, o = text_pr["new"], text_pr["old"]
        ids_new = n["ids"][-1] if n["ids"] else ("?", "?")
        ids_old = o["ids"][-1] if o["ids"] else ("?", "?")
        rsp_new = n["resp"][-1] if n["resp"] else ("?", "?")
        rsp_old = o["resp"][-1] if o["resp"] else ("?", "?")
        # independent local stdout files, if fetched
        sfiles = {}
        for arm in ("new", "old"):
            sp = os.path.join(OUT, "text_%s.stdout.txt" % arm)
            txt = clean(read(sp))
            i = txt.find("\n> ")
            j = txt.find("\n\n[ Prompt:")
            resp = txt[i + 3:j] if i >= 0 and j > i else ""
            import hashlib
            sfiles[arm] = (len(resp), hashlib.sha256(resp.encode()).hexdigest()[:16] if resp else "-")
        ids_ok = ids_new[0] == "64" and ids_old[0] == "64" and ids_new[1] == ids_old[1]
        resp_ok = rsp_new[0] != "0" and rsp_new[1] == rsp_old[1]
        file_ok = sfiles["new"][0] > 0 and sfiles["new"] == sfiles["old"]
        text_ok = ids_ok and resp_ok and file_ok
        p("new: ids n=%s sha=%s | resp bytes=%s sha=%s | stdout_file=%s" % (ids_new[0], ids_new[1], rsp_new[0], rsp_new[1], sfiles["new"]))
        p("old: ids n=%s sha=%s | resp bytes=%s sha=%s | stdout_file=%s" % (ids_old[0], ids_old[1], rsp_old[0], rsp_old[1], sfiles["old"]))
        p("ids_equal=%s resp_sha_equal=%s stdout_file_equal=%s -> %s" % (ids_ok, resp_ok, file_ok, "PASS" if text_ok else "FAIL"))
        for arm in ("new", "old"):
            pr = text_pr[arm]
            meta = arm_meta.get("text_%s" % arm, {})
            p(
                "  %s: knob=%s fills=%d L10_hits=%d faults=%d resets=%s->%s rc=%s"
                % (arm, pr["knob"], pr["fills"], pr["l10"][0], pr["faults"], meta.get("r0", "?"), meta.get("r1", "?"), meta.get("rc", "?"))
            )
    else:
        p("missing text log -> FAIL")

    # ---------------- determinism ----------------
    p("\n== determinism (new arm, 8 x 16-token greedy llama-cli) ==")
    det_pr, det_text = load("det", "new")
    det_ok = False
    if det_pr:
        ids_list = det_pr["ids"]
        resp_list = det_pr["resp"]
        ids_u = len(set(x[1] for x in ids_list))
        resp_u = len(set(x[1] for x in resp_list))
        n16 = all(x[0] == "16" for x in ids_list) and len(ids_list) == 8
        knob_lines = re.findall(r"^\[gaudi-knobs\].*$", det_text, re.M)
        knobs_ok = len(knob_lines) >= 8 and all(
            re.search(r"GGML_GAUDI_MOE_SLOT_QUANT=\(unset\)", kl) for kl in knob_lines
        )
        l10_hits = [int(x) for x in re.findall(r"L10 pass cache FINAL: (\d+) hits", det_text)]
        hits_ok = len(l10_hits) == 8 and all(h > 0 for h in l10_hits)
        fills_ok = det_pr["fills"] == 8 * 120
        meta = arm_meta.get("det_new", {})
        det_ok = (
            len(ids_list) == 8 and ids_u == 1 and resp_u == 1 and n16
            and knobs_ok and hits_ok and fills_ok and det_pr["faults"] == 0
            and meta.get("r0") == meta.get("r1") and meta.get("rc") == 0
        )
        p(
            "ids unique=%d resp unique=%d n16_all=%s knob_unset_all=%s l10_runs=%d hits_ok=%s arena_fills=%d (8x120) faults=%d resets=%s->%s -> %s"
            % (
                ids_u, resp_u, n16, knobs_ok, len(l10_hits), hits_ok, det_pr["fills"],
                det_pr["faults"], meta.get("r0", "?"), meta.get("r1", "?"),
                "PASS" if det_ok else "FAIL",
            )
        )
        p("ids shas: %s" % " ".join(x[1] for x in ids_list))
        p("resp shas: %s" % " ".join(x[1] for x in resp_list))
    else:
        p("missing det log -> FAIL")

    # ---------------- guards ----------------
    p("\n== guards (new vs old, 2 interleaved rounds each) ==")
    guard_specs = (
        ("guard27", "27B Q4", "tg256"),
        ("guardf8", "aligned F8", "tg128"),
        ("guardb1", "1B Q8_0", "tg16"),
    )
    guard_results = {}
    for kind, label, tgname in guard_specs:
        rows = {}
        for arm in ("new", "old"):
            for r in (1, 2):
                pr, _ = load(kind, arm, r)
                if pr is not None:
                    rows[(arm, r)] = pr
        if len(rows) < 4:
            p("%s: missing logs (%d/4) -> FAIL" % (label, len(rows)))
            guard_results[kind] = False
            continue
        vals = {"new": [], "old": []}
        ppv = {"new": [], "old": []}
        cens = []
        engage_bad = False
        fault_bad = False
        reset_bad = False
        knob_bad = False
        for (arm, r), pr in sorted(rows.items()):
            vals[arm].append(pr["bench"].get(tgname, float("nan")))
            ppk = "pp512" if kind != "guardb1" else "pp32"
            ppv[arm].append(pr["bench"].get(ppk, float("nan")))
            c = pr["census"]
            cens.append((c.get("graphs"), c.get("chunks"), c.get("ops"), c.get("flushes"), c.get("fills")))
            if pr["fills"] != 0 or pr["kernel_loads"] != 0:
                engage_bad = True
            if pr["faults"] != 0:
                fault_bad = True
            expect = "(unset)" if arm == "new" else "0"
            if pr["knob"] != expect:
                knob_bad = True
            meta = arm_meta.get("%s_%s_r%d" % (kind, arm, r), {})
            if meta.get("r0") != meta.get("r1") or meta.get("rc") != 0:
                reset_bad = True
        no_engage = (not engage_bad)
        cen_ok = len(set(cens)) == 1
        m_new = st.mean(vals["new"])
        m_old = st.mean(vals["old"])
        d = delta_pct(m_new, m_old)
        pp_d = delta_pct(st.mean(ppv["new"]), st.mean(ppv["old"]))
        rate_ok = abs(d) <= 1.0
        range_ok = True
        if kind == "guard27":
            range_ok = all(21.0 <= v <= 23.5 for arm in ("new", "old") for v in vals[arm])
        ok = no_engage and cen_ok and rate_ok and fault_bad is False and reset_bad is False and knob_bad is False and range_ok
        guard_results[kind] = ok
        p(
            "%-11s new %s=[%s] old=[%s] newer_vs_old=%+.2f%% (|<=1%%|: %s) pp_delta=%+.2f%%"
            % (
                label, tgname,
                ", ".join("%.4f" % v for v in vals["new"]),
                ", ".join("%.4f" % v for v in vals["old"]),
                d, rate_ok, pp_d,
            )
        )
        p(
            "  no_engage(fills=0,kernel_loads=0)=%s knob_ok=%s census_identical=%s census=%s faults=0:%s resets_ok=%s%s -> %s"
            % (
                no_engage, not knob_bad, cen_ok, cens[0] if cen_ok else cens,
                not fault_bad, not reset_bad,
                (" 27B_tg256_in_21.0_23.5=%s" % range_ok) if kind == "guard27" else "",
                "PASS" if ok else "FAIL",
            )
        )

    # ---------------- perplexity diagnostic (not a clause) ----------------
    p("\n== 35B Q4 llama-perplexity diagnostic (16 chunks, cache on; NOT a gate clause) ==")
    ppl_vals = {}
    for arm in ("new", "old"):
        pr, text = load("ppl", arm)
        if not pr:
            p("  %s: missing ppl log" % arm)
            continue
        t = clean(text)
        m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", t)
        cm = re.search(r"^chunks:\s*(.*)$", t, re.M)
        chunks = [(int(a), float(b)) for a, b in re.findall(r"\[(\d+)\]([0-9.eE+-]+)", cm.group(1))] if cm else []
        meta = arm_meta.get("ppl_%s" % arm, {})
        if m:
            ppl_vals[arm] = float(m.group(1))
        p(
            "  %s: PPL=%s +/- %s chunks=%d"
            % (
                arm,
                ("%.4f" % ppl_vals[arm]) if arm in ppl_vals else "(missing)",
                m.group(2) if m else "(missing)",
                len(chunks),
            )
        )
        if chunks:
            vals = [v for _, v in chunks]
            p(
                "    per-chunk: min=%.4f max=%.4f mean=%.4f range=%.4f | values=%s"
                % (
                    min(vals), max(vals), st.mean(vals), max(vals) - min(vals),
                    " ".join("%d:%.4f" % (i, v) for i, v in chunks),
                )
            )
        p(
            "    health: knob=%s PASS_CACHE=%s fills=%d faults=%d resets=%s->%s rc=%s"
            % (
                pr["knob"], pr["pc"], pr["fills"], pr["faults"],
                meta.get("r0", "?"), meta.get("r1", "?"), meta.get("rc", "?"),
            )
        )
    if "new" in ppl_vals and "old" in ppl_vals:
        p(
            "  new vs old PPL delta=%+.6f (%+.4f%%); diagnostic only, not a clause"
            % (
                ppl_vals["new"] - ppl_vals["old"],
                delta_pct(ppl_vals["new"], ppl_vals["old"]),
            )
        )

    # ---------------- timing arm integrity ----------------
    p("\n== timing arm integrity (knob, fills, hits, decode moe-ids) ==")
    knob_ok = fills_ok = hits_ok = decode_ok = traces_ok = pc_ok = True
    for arm in ("new", "old"):
        for r in range(1, 17):
            if arm not in rounds.get(r, {}):
                knob_ok = fills_ok = hits_ok = decode_ok = traces_ok = pc_ok = False
                continue
            pr, _ = rounds[r][arm]
            if arm == "new":
                if pr["knob"] != "(unset)":
                    knob_ok = False
                if pr["l10"][0] <= 0:
                    hits_ok = False
                if pr["fills"] != 120:
                    fills_ok = False
                if pr["moe_ids"][2] != 0:
                    decode_ok = False
            else:
                if pr["knob"] != "0":
                    knob_ok = False
                if pr["fills"] != 0:
                    fills_ok = False
            if pr["pc"] != "1":
                pc_ok = False
            if any(v not in ("(unset)", "(empty)") for v in pr["traces"].values()):
                traces_ok = False
    p("new knob=(unset) every timing run: %s" % knob_ok)
    p("new L10 hits>0 every timing run: %s" % hits_ok)
    p("new arena fills=120 every timing run: %s" % fills_ok)
    p("new decode moe-ids refusals=0 every timing run: %s" % decode_ok)
    p("old knob=0 + arena fills=0 every timing run: %s" % knob_ok)
    p("PASS_CACHE=1 every timing run: %s | trace knobs unset every timing run: %s" % (pc_ok, traces_ok))

    # ---------------- arm hygiene ----------------
    all_modes = ["timing_%s_r%d" % (a, r) for a in ("new", "old") for r in range(1, 17)]
    all_modes += ["sanity27", "text_new", "text_old", "det_new"]
    all_modes += ["%s_%s_r%d" % (k, a, r) for k in ("guard27", "guardf8", "guardb1") for a in ("new", "old") for r in (1, 2)]
    miss_meta = [m for m in all_modes if m not in arm_meta]
    rc_ok = all(arm_meta[m]["rc"] == 0 for m in all_modes if m in arm_meta)
    resets_ok = all(arm_meta[m]["r0"] == arm_meta[m]["r1"] for m in all_modes if m in arm_meta)
    fault_meta = [m for m in all_modes if m in arm_meta and arm_meta[m]["fault"] != 0]
    reset_pairs = sorted(set((arm_meta[m]["r0"], arm_meta[m]["r1"]) for m in all_modes if m in arm_meta))
    p("\n== arm hygiene ==")
    p("arms with metadata: %d/%d missing=%s" % (len(all_modes) - len(miss_meta), len(all_modes), miss_meta))
    p("rc=0 all arms: %s | reset unchanged all arms: %s pairs=%s | launcher fault flag=0: %s" % (rc_ok, resets_ok, reset_pairs, not fault_meta))
    attest_bad = []
    fault_raw = []
    for m in all_modes:
        meta = arm_meta.get(m)
        if meta and os.path.exists(meta["raw"]):
            txt = read(meta["raw"])
            if "hlthunk launcher: card" not in txt:
                attest_bad.append(m)
            if re.search(FAULT_PAT, clean(txt)):
                fault_raw.append(m)
        else:
            fault_raw.append(m + "(missing-raw)")
    p("attestation line present all arms: %s %s | 0 faults in all raw logs: %s %s" % (not attest_bad, attest_bad, not fault_raw, fault_raw))

    # ---------------- clauses ----------------
    p("\n== FIXED GATE CLAUSES ==")

    def clause(name, ok, detail):
        p("- [%s] %s: %s" % ("PASS" if ok else "FAIL", name, detail))

    c1 = bool(tg["new"] and tg["old"] and tg_pct >= 2.0 and min(tg["new"]) > max(tg["old"]))
    clause(
        "C1 tg256 mean(new) >= +2.0% over old AND min(new) > max(old)",
        c1,
        "mean_delta=%+.2f%% min_new=%.4f max_old=%.4f" % (tg_pct, min(tg["new"]) if tg["new"] else float("nan"), max(tg["old"]) if tg["old"] else float("nan")),
    )
    c2 = bool(pp["new"] and pp["old"] and abs(pp_pct) <= 1.0)
    clause("C2 pp512 within +-1%", c2, "pp512 mean new=%.4f old=%.4f delta=%+.2f%%" % (st.mean(pp["new"]) if pp["new"] else float("nan"), st.mean(pp["old"]) if pp["old"] else float("nan"), pp_pct))
    clause("C3 greedy 64-token text identical (ids and response sha)", text_ok, "see text pair above")
    c4 = knob_ok and fills_ok and hits_ok and decode_ok
    clause(
        "C4 every new run: knob unset, L10 hits>0, 120 arena fills, decode moe-ids=0; every old run: knob 0, no arena fill",
        c4,
        "knob=%s hits=%s fills=%s decode_moe_ids=%s" % (knob_ok, hits_ok, fills_ok, decode_ok),
    )
    clause("C5 determinism 8/8 on new", det_ok, "see determinism above")
    all_hygiene = (not miss_meta) and rc_ok and resets_ok and (not fault_meta) and (not attest_bad) and (not fault_raw)
    clause("C6 0 faults, rc=0, reset count unchanged every arm, attestation present", all_hygiene, "see arm hygiene above")
    g_ok = all(guard_results.get(k, False) for k, _, _ in guard_specs)
    clause("C7 guards 27B Q4 / aligned F8 / 1B: no engage, identical submitted-work census, within +-1%; 27B in 21.0-23.5", g_ok, "see guards above")
    clause("C8 preflight 27B sanity on flipped tree", sanity_ok, "see preflight above")
    overall = c1 and c2 and text_ok and c4 and det_ok and all_hygiene and g_ok and sanity_ok
    p("\nOVERALL GATE: %s" % ("PASS" if overall else "FAIL"))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        open(args.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
