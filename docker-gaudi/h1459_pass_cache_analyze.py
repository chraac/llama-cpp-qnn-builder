#!/usr/bin/env python3
"""Analyze the h1456 GGML_GAUDI_MOE_SLOT_WIDE gate logs.

Reads the fetched logs under run_logs/gaudi/device/h1459/ (or --dir) and
prints the gate table, the eight paired deltas, the A/A split, the timing
state summary, the guard rows, and the fixed gate clauses.
"""
import argparse
import glob
import math
import os
import re
import statistics
import sys


def read(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


def bench_rows(text):
    """Return {test: t/s} for every bench table row."""
    out = {}
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text).replace("\r", "")
    for line in clean.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 8:
            continue
        # cells: model, size, params, backend, ngl, lm, test, t/s (or with nkvo)
        test = cells[-3] if cells[-3] not in ("",) else cells[-2]
        # find the column whose header is test: last-2 or last-3
        for idx in range(len(cells) - 2, 0, -1):
            if cells[idx] in ("pp512", "pp32", "tg128", "tg256", "tg16"):
                try:
                    out[cells[idx]] = float(cells[-1].split()[0])
                except (ValueError, IndexError):
                    pass
                break
    return out


def kv_line(text):
    m = re.search(r"^\[gaudi-knobs\].*$", text, re.M)
    return m.group(0) if m else ""


def knob(text, name):
    line = kv_line(text)
    m = re.search(re.escape(name) + r"=([^ ]+)", line)
    return m.group(1) if m else "(missing)"


def census(text):
    m = re.search(
        r"L10 census: (\d+) graphs, submitted (\d+) chunks, (\d+) ops over (\d+) flushes, (\d+) host fills",
        text,
    )
    if not m:
        return {}
    return {
        "graphs": int(m.group(1)),
        "chunks": int(m.group(2)),
        "ops": int(m.group(3)),
        "flushes": int(m.group(4)),
        "fills": int(m.group(5)),
    }


def l10_hits(text):
    m = re.search(r"L10 pass cache FINAL: (\d+) hits", text)
    return int(m.group(1)) if m else -1


def kernels_loaded(text):
    return (
        text.count("ggml-gaudi: kernel ggml_moe_f8_slot_gemv_kc_wide:"),
        len(re.findall(r"ggml-gaudi: kernel ggml_moe_f8_slot_gemv_kc:", text)),
    )


def faults(text):
    pat = (
        r"tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|"
        r"agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|"
        r"tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|"
        r"kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort"
    )
    return len(re.findall(pat, text))


def attest(text):
    return "hlthunk launcher: card" in text


def timing_state(text):
    """Pull the [gaudi-timing] summary lines (the run-to-run state indicator)."""
    d = {}
    for key in ("build", "stage", "host_map", "unmap", "compute", "submit", "wait"):
        m = re.search(
            r"^\[gaudi-timing\] %-8s\s+([0-9.]+) us/launch \(%s+([0-9.]+) us/call, (\d+) calls\)"
            % (key, r"\s*"),
            text,
            re.M,
        )
        if m:
            d[key + "_us_launch"] = float(m.group(1))
            d[key + "_us_call"] = float(m.group(2))
            d[key + "_calls"] = int(m.group(3))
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


def parse_run(path):
    t = read(path)
    r = {
        "path": path,
        "bench": bench_rows(t),
        "knob": knob(t, "GGML_GAUDI_PASS_CACHE"),
        "pc": knob(t, "GGML_GAUDI_PASS_CACHE"),
        "census": census(t),
        "hits": l10_hits(t),
        "kl": kernels_loaded(t),
        "faults": faults(t),
        "attest": attest(t),
        "timing": timing_state(t),
        "gate_line": "gate: PASS" in t,
        "rc_ok": "rc=0" in t,
    }
    m = re.search(r"next_token_ids: n=(\d+) sha=([0-9a-f-]+)", t)
    if m:
        r["ids_n"] = int(m.group(1))
        r["ids_sha"] = m.group(2)
    m = re.search(r"stdout_response: bytes=(\d+) sha=([0-9a-f-]+)", t)
    if m:
        r["resp_bytes"] = int(m.group(1))
        r["resp_sha"] = m.group(2)
    m = re.search(r"per_token_flush_sd: ([0-9.]+)", t)
    if m:
        r["flush_sd"] = float(m.group(1))
    m = re.search(r"trace: full=(\d+) wide_entries=(\d+) base_entries=(\d+) eval_runs=(\d+)", t)
    if m:
        r["trace"] = {
            "full": int(m.group(1)),
            "wide": int(m.group(2)),
            "base": int(m.group(3)),
            "eval": int(m.group(4)),
        }
    m = re.search(r"sched_debug: blocks=(\d+) last_splits=(\d+) cpu=(\d+) gaudi=(\d+) seq_sha=([0-9a-f-]+)", t)
    if m:
        r["sched"] = {
            "blocks": int(m.group(1)),
            "splits": int(m.group(2)),
            "cpu": int(m.group(3)),
            "gaudi": int(m.group(4)),
            "sha": m.group(5),
        }
    m = re.search(r"eval_runs=(\d+)", t)
    if m:
        r["eval_runs"] = int(m.group(1))
    return r


def find(globpat):
    files = sorted(glob.glob(globpat))
    return files


def fmt(v, nd=2):
    return ("%%.%df" % nd) % v if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="run_logs/gaudi/device/h1459")
    args = ap.parse_args()
    D = args.dir

    print("== files ==")
    for p in sorted(glob.glob(os.path.join(D, "*.log"))):
        print(" ", os.path.basename(p))

    # ---------------- F8 8-round timing ----------------
    rounds = {}
    for arm in ("old", "new"):
        for r in range(1, 9):
            fs = glob.glob(os.path.join(D, "h1459_f8_%sr%d.*.log" % (arm, r)))
            if not fs:
                continue
            pr = parse_run(fs[0])
            rounds.setdefault(r, {})[arm] = pr
    print("\n== F8 timing table (tg128 t/s; pp512 t/s) ==")
    print("round arm   pp512      tg128      wide_load base_load L10_hits faults knob")
    off_tg, on_tg, off_pp, on_pp, deltas = [], [], [], [], []
    for r in sorted(rounds):
        for arm in ("old", "new"):
            if arm not in rounds[r]:
                continue
            pr = rounds[r][arm]
            pp = pr["bench"].get("pp512", float("nan"))
            tg = pr["bench"].get("tg128", float("nan"))
            (off_pp if arm == "old" else on_pp).append(pp)
            (off_tg if arm == "old" else on_tg).append(tg)
            print(
                "%5d %-4s %-10.4f %-10.4f %d/%-9d %d/%-8d %-8d %-6d %s"
                % (r, arm, pp, tg, pr["kl"][0], pr["kl"][1], 0, 0, pr["hits"], pr["faults"], pr["knob"])
            )
    if off_tg and on_tg:
        m_off = statistics.mean(off_tg)
        m_on = statistics.mean(on_tg)
        pct = (m_on / m_off - 1.0) * 100.0
        print(
            "tg128: old mean=%.4f min=%.4f max=%.4f | new mean=%.4f min=%.4f max=%.4f | delta=%+.2f%%"
            % (m_off, min(off_tg), max(off_tg), m_on, min(on_tg), max(on_tg), pct)
        )
        print(
            "pp512: old mean=%.4f min=%.4f max=%.4f | new mean=%.4f min=%.4f max=%.4f | delta=%+.2f%%"
            % (
                statistics.mean(off_pp),
                min(off_pp),
                max(off_pp),
                statistics.mean(on_pp),
                min(on_pp),
                max(on_pp),
                (statistics.mean(on_pp) / statistics.mean(off_pp) - 1.0) * 100.0,
            )
        )
        print("\n== paired deltas (on vs off in the same round) ==")
        for r in sorted(rounds):
            if "old" in rounds[r] and "new" in rounds[r]:
                a = rounds[r]["old"]["bench"].get("tg128")
                b = rounds[r]["new"]["bench"].get("tg128")
                if a and b:
                    d = (b / a - 1.0) * 100.0
                    deltas.append(d)
                    print("round %d: old=%.4f new=%.4f delta=%+.2f%%" % (r, a, b, d))
        if deltas:
            print(
                "paired deltas: mean=%+.2f%% min=%+.2f%% max=%+.2f%%"
                % (statistics.mean(deltas), min(deltas), max(deltas))
            )
        odd = [rounds[r]["old"]["bench"]["tg128"] for r in rounds if r % 2 == 1 and "old" in rounds[r]]
        even = [rounds[r]["old"]["bench"]["tg128"] for r in rounds if r % 2 == 0 and "old" in rounds[r]]
        if odd and even:
            print(
                "\n== A/A split (old arm only): odd rounds mean=%.4f (n=%d) even rounds mean=%.4f (n=%d) "
                "odd-even=%+.2f%% | old min=%.4f max=%.4f range=%.2f%%"
                % (
                    statistics.mean(odd),
                    len(odd),
                    statistics.mean(even),
                    len(even),
                    (statistics.mean(odd) / statistics.mean(even) - 1.0) * 100.0,
                    min(off_tg),
                    max(off_tg),
                    (max(off_tg) / min(off_tg) - 1.0) * 100.0,
                )
            )

        # timing state summary per run
        print("\n== timing state summary ([gaudi-timing] buckets per run) ==")
        for r in sorted(rounds):
            for arm in ("old", "new"):
                if arm not in rounds[r]:
                    continue
                tm = rounds[r][arm]["timing"]
                print(
                    "r%d %-3s build=%.2f stage=%.2f host_map=%.1f/call unmap=%.1f/call h2d=%d B/%d copies d2h=%d B/%d copies stageimg=%s B/%s"
                    % (
                        r,
                        arm,
                        tm.get("build_us_launch", float("nan")),
                        tm.get("stage_us_launch", float("nan")),
                        tm.get("host_map_us_call", float("nan")),
                        tm.get("unmap_us_call", float("nan")),
                        tm.get("h2d_bytes", -1),
                        tm.get("h2d_copies", -1),
                        tm.get("d2h_bytes", -1),
                        tm.get("d2h_copies", -1),
                        tm.get("stage_bytes", "?"),
                        tm.get("stage_copies", "?"),
                    )
                )

        # raw clauses
        print("\n== clauses ==")
        slow_on_above_fast_off = min(on_tg) > max(off_tg)
        rate_ok = pct >= 0.0 and slow_on_above_fast_off
        print(
            "C1 tg128 mean(new) >= mean(old) AND min(new) > max(old): mean=%+.2f%% min_new=%.4f max_old=%.4f -> %s"
            % (pct, min(on_tg), max(off_tg), "PASS" if rate_ok else "FAIL")
        )
        pp_pct = (statistics.mean(on_pp) / statistics.mean(off_pp) - 1.0) * 100.0
        print("C2 pp512 within +-1%%: %+.2f%% -> %s" % (pp_pct, "PASS" if abs(pp_pct) <= 1.0 else "FAIL"))

        ok_knobs = all(
            rounds[r]["new"]["knob"] in ("(empty)", "(unset)") and rounds[r]["old"]["knob"] == "0"
            for r in rounds
            if "old" in rounds[r] and "new" in rounds[r]
        )
        ok_kern = all(
            rounds[r]["old"]["kl"][0] >= 1 and rounds[r]["old"]["kl"][1] >= 1
            and rounds[r]["new"]["kl"][0] >= 1 and rounds[r]["new"]["kl"][1] >= 1
            for r in rounds
            if "old" in rounds[r] and "new" in rounds[r]
        )
        print("C3 knob line new=(empty)/(unset) old=0 + wide/base kernels load in both arms: %s" % ("PASS" if ok_knobs and ok_kern else "FAIL"))

        ok_hits = all(
            rounds[r]["new"]["hits"] > 0 and rounds[r]["old"]["hits"] <= 0
            for r in rounds
            if "old" in rounds[r] and "new" in rounds[r]
        )
        print("C4 new: L10 FINAL line with hits > 0; old: hits == 0 or no FINAL line: %s" % ("PASS" if ok_hits else "FAIL"))
        ok_faults = all(
            rounds[r][a]["faults"] == 0 for r in rounds for a in ("old", "new") if a in rounds[r]
        )
        print("C5 0 faults in the timing arms: %s" % ("PASS" if ok_faults else "FAIL"))
        ok_rc = all(
            rounds[r][a]["rc_ok"] and rounds[r][a]["gate_line"]
            for r in rounds
            for a in ("old", "new")
            if a in rounds[r]
        )
        print("C6 every timing arm gate PASS (per-run checks): %s" % ("PASS" if ok_rc else "FAIL"))

    # ---------------- text ----------------
    print("\n== textboth ==")
    on_t = glob.glob(os.path.join(D, "h1459_text_new.*.log"))
    off_t = glob.glob(os.path.join(D, "h1459_text_old.*.log"))
    if on_t and off_t:
        a, b = parse_run(on_t[0]), parse_run(off_t[0])
        ids_ok = a.get("ids_sha") == b.get("ids_sha") and a.get("ids_n") == 64 and b.get("ids_n") == 64
        resp_ok = (
            a.get("resp_sha") == b.get("resp_sha")
            and a.get("resp_bytes", 0) > 0
            and b.get("resp_bytes", 0) > 0
        )
        print(
            "ids: new n=%s sha=%s | old n=%s sha=%s -> %s"
            % (a.get("ids_n"), a.get("ids_sha"), b.get("ids_n"), b.get("ids_sha"), ids_ok)
        )
        print(
            "resp: new bytes=%s sha=%s | old bytes=%s sha=%s -> %s"
            % (
                a.get("resp_bytes"),
                a.get("resp_sha"),
                b.get("resp_bytes"),
                b.get("resp_sha"),
                resp_ok,
            )
        )
        ht_ok = a.get("hits", -1) > 0 and b.get("hits", -1) <= 0
        print("text hits: new=%s old=%s -> %s" % (a.get("hits"), b.get("hits"), ht_ok))
        print("C7 greedy 64-token text identical (ids and response sha) + new hits>0/old 0: %s" % ("PASS" if ids_ok and resp_ok and ht_ok else "FAIL"))
    else:
        print("C7 text logs missing -> FAIL")

    # ---------------- determinism ----------------
    det = [glob.glob(os.path.join(D, "h1459_det_newr%d.*.log" % r)) for r in range(1, 9)]
    if all(det):
        prs = [parse_run(f[0]) for f in det]
        ids_u = len(set(p.get("ids_sha") for p in prs))
        resp_u = len(set(p.get("resp_sha") for p in prs))
        n_ok = all(p.get("ids_n") == 16 for p in prs)
        h_ok = all(p.get("hits", -1) > 0 for p in prs)
        ok = ids_u == 1 and resp_u == 1 and n_ok and h_ok
        print("\n== determinism (new arm, 8 x 16 tokens) ==")
        print(
            "ids unique=%d resp unique=%d n16_all=%s new_hits>0=%s -> C8 determinism 8/8 on new: %s"
            % (ids_u, resp_u, n_ok, h_ok, "PASS" if ok else "FAIL")
        )
    else:
        print("\n== determinism ==\nC8 missing det logs -> FAIL")

    # ---------------- scheduler dump + steady passes ----------------
    print("\n== scheduler dump / passes per token ==")
    sd = {}
    for arm in ("old", "new"):
        for tag, globpat in (("4", "h1459_sd_%s.*.log" % arm), ("12", "h1459_sd12_%s.*.log" % arm)):
            fs = glob.glob(os.path.join(D, globpat))
            if fs:
                sd[(arm, tag)] = parse_run(fs[0])
    if all((a, t) in sd for a in ("old", "new") for t in ("4", "12")):
        print("arm ntok blocks splits cpu gaudi seq_sha eval_runs flushes warm_avg")
        for arm in ("old", "new"):
            for tag in ("4", "12"):
                p = sd[(arm, tag)]
                s = p.get("sched", {})
                ev = p.get("eval_runs") or 0
                fl = p["census"].get("flushes", 0)
                print(
                    "%-3s %-4s %-6s %-6s %-3s %-5s %-16s %-9s %-8s %s"
                    % (
                        arm,
                        tag,
                        s.get("blocks"),
                        s.get("splits"),
                        s.get("cpu"),
                        s.get("gaudi"),
                        s.get("sha"),
                        ev,
                        fl,
                        ("%.2f" % (fl / ev)) if ev else "NA",
                    )
                )
        sched_ok = True
        for arm in ("old", "new"):
            s = sd[(arm, "4")].get("sched", {})
            if not (s.get("splits") == 974 and s.get("cpu") == 487 and s.get("gaudi") == 487):
                sched_ok = False
        seq_ok = sd[("old", "4")].get("sched", {}).get("sha") == sd[("new", "4")].get("sched", {}).get("sha")
        steady = {}
        for arm in ("old", "new"):
            f4 = sd[(arm, "4")]["census"]["flushes"]
            e4 = sd[(arm, "4")].get("eval_runs", 0)
            f12 = sd[(arm, "12")]["census"]["flushes"]
            e12 = sd[(arm, "12")].get("eval_runs", 0)
            steady[arm] = (f12 - f4) / (e12 - e4) if e12 > e4 else float("nan")
        steady_ok = all(abs(v - 579.0) <= 0.5 for v in steady.values())
        print(
            "C9 sched dump 974=487/487: %s | seq_sha equal: %s | steady passes/token old=%.2f new=%.2f (579 predicted): %s"
            % (
                sched_ok,
                seq_ok,
                steady["old"],
                steady["new"],
                "MATCH" if steady_ok else "MISS",
            )
        )
        c9_hits = sd[("new", "4")]["hits"] > 0 and sd[("old", "4")]["hits"] <= 0
        c9_kern = all(sd[(a, "4")]["kl"][0] >= 1 and sd[(a, "4")]["kl"][1] >= 1 for a in ("old", "new"))
        print(
            "C9 hits new>0/old<=0: %s | wide+base kernels both arms: %s"
            % (c9_hits, c9_kern)
        )
        print(
            "C9 verdict: %s"
            % (
                "PASS"
                if sched_ok and seq_ok and steady_ok and c9_hits and c9_kern
                else "FAIL"
            )
        )
    else:
        print("C9 missing sd/sd12 logs -> FAIL")

    # ---------------- trace ----------------
    print("\n== launch trace ==")
    for tag, pat in (("tr", "h1459_tr_%s.*.log"), ("trfull", "h1459_trfull_%s.*.log")):
        for arm in ("old", "new"):
            fs = glob.glob(os.path.join(D, pat % arm))
            if fs:
                p = parse_run(fs[0])
                tr = p.get("trace", {})
                ev = tr.get("eval", 0)
                print(
                    "%s %-3s full=%s wide=%d base=%d eval=%d wide/token=%.1f base/token=%.1f"
                    % (
                        tag,
                        arm,
                        tr.get("full"),
                        tr.get("wide", 0),
                        tr.get("base", 0),
                        ev,
                        (tr.get("wide", 0) / ev) if ev else float("nan"),
                        (tr.get("base", 0) / ev) if ev else float("nan"),
                    )
                )

    # ---------------- guards ----------------
    print("\n== guards ==")
    guard_cases = (
        ("q4", "Qwen4-35B-A3B-q4", "tg256", 2),
        ("b27", "Qwen3.8-27B-q4", "tg256", 2),
        ("b1", "1B Q8_0", "tg16", 2),
    )
    for kind, label, tgname, nround in guard_cases:
        rows = {}
        for arm in ("old", "new"):
            for r in range(1, nround + 1):
                fs = glob.glob(os.path.join(D, "h1459_%s_%sr%d.*.log" % (kind, arm, r)))
                if fs:
                    rows[(arm, r)] = parse_run(fs[0])
        if not rows:
            print("%s: missing logs -> FAIL" % label)
            continue
        tg = {"old": [], "new": []}
        cen = {"old": [], "new": []}
        kls = {"old": [], "new": []}
        for (arm, r), p in rows.items():
            tg[arm].append(p["bench"].get(tgname, float("nan")))
            c = p["census"]
            cen[arm].append((c.get("graphs"), c.get("chunks"), c.get("ops"), c.get("flushes"), c.get("fills")))
            kls[arm].append(p["kl"])
        out = []
        for arm in ("old", "new"):
            print(
                "%-16s %-3s %s values=%s census=%s kernels(w,b)=%s"
                % (
                    label,
                    arm,
                    tgname,
                    ["%.4f" % v for v in tg[arm]],
                    cen[arm],
                    kls[arm],
                )
            )
            if tg[arm]:
                out.append(statistics.mean(tg[arm]))
        no_engage = all(k == (0, 0) for arm in ("old", "new") for k in kls[arm])
        # The submitted-work census (chunks / ops / flushes) must be identical;
        # graphs and host_fills are L10-cache bookkeeping that only the ON arm
        # tracks (the OFF arm prints 0 graphs / 0 fills, the h1452 A18 form).
        cen_work = {a: [c[1:4] for c in cen[a]] for a in ("old", "new")}
        cen_ok = len(set(cen_work["old"] + cen_work["new"])) == 1
        graphs = {a: [c[0] for c in cen[a]] for a in ("old", "new")}
        fills = {a: [c[4] for c in cen[a]] for a in ("old", "new")}
        hits_ok = all(rows[(a, r)].get("hits", -1) > 0 for (a, r) in rows if a == "new") and all(
            rows[(a, r)].get("hits", 0) <= 0 for (a, r) in rows if a == "old"
        )
        line = "  %s: no F8 slot kernels (both arms): %s | submitted-work census (chunks/ops/flushes) identical: %s | graphs old=%s new=%s | fills old=%s new=%s | hits new>0/old0: %s" % (
            label,
            no_engage,
            cen_ok,
            graphs["old"],
            graphs["new"],
            fills["old"],
            fills["new"],
            hits_ok,
        )
        if kind == "q4" and len(out) == 2:
            d = (out[1] / out[0] - 1.0) * 100.0
            line += " | tg256 new vs old=%+.2f%% (>= -1%%: %s)" % (d, d >= -1.0)
            print(line)
            print("  Q4 guard verdict: %s" % ("PASS" if no_engage and cen_ok and hits_ok and d >= -1.0 else "FAIL"))
        else:
            print(line)
            print("  %s guard verdict: %s" % (label, "PASS" if no_engage and cen_ok and hits_ok else "FAIL"))


if __name__ == "__main__":
    main()
