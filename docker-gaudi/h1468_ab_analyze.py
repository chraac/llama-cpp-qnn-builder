#!/usr/bin/env python3
"""h1468 wait-pause sweep analyzer (read-only; raw numbers only)."""
import re, sys, os, statistics as st

REV = "3023201544"
BASE = "run_logs/gaudi/device"
FAULT_RE = re.compile(r"\bERROR\b|\bE ggml|ggml-gaudi: .*failed|failed to|alloc failed|allocation failed|out of memory|OOM|SIGSEGV|Segmentation|not completed|tpc_hbw|reset device|exceeds LUT|no usable device|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE|ctx_init|scal_init")

def read(p):
    try:
        return open(p, "r", encoding="utf-8", errors="replace").read().replace("\r", "")
    except OSError:
        return ""

def rows(log):
    out = []
    for m in re.finditer(r"^\|.*?\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|", log, re.M):
        out.append((m.group(1), float(m.group(2)), float(m.group(3))))
    return out

def parse(path):
    log = read(path)
    i = {"path": path, "log": log, "present": bool(log), "rows": [], "bench": {}, "knob": None,
         "rc": None, "faults": [], "load_times": [], "att": 0, "l10_final": None, "cpu": None, "wait_line": None}
    if not log:
        return i
    i["rows"] = rows(log)
    i["bench"] = {r[0]: r[1] for r in i["rows"]}
    ki = log.find("[gaudi-knobs]")
    kw = log[ki:ki + 14000] if ki >= 0 else ""
    m = re.search(r"GGML_GAUDI_WAIT_PAUSE_N=([^ \n]+)", kw)
    i["knob"] = m.group(1) if m else None
    m = re.search(r"--- END \S+ rc=(-?\d+) ---", log)
    i["rc"] = m.group(1) if m else None
    i["load_times"] = re.findall(r"load time =\s*([0-9.]+) ms", log)
    i["att"] = len(re.findall(r"\[gaudi-device\] hlthunk launcher:", log))
    fl = re.findall(r"L10 pass cache FINAL: (\d+) hits, (\d+) misses \(([0-9.]+) % hit\), (\d+) stored, (\d+) keys", log)
    i["l10_final"] = fl[-1] if fl else None
    m = re.search(r"CPU_TIME user=([0-9.]+) sys=([0-9.]+) real=([0-9.]+)", log)
    i["cpu"] = (m.group(1), m.group(2), m.group(3)) if m else None
    m = re.search(r"batch: .* wait: (\d+) pauses per spin", log)
    i["wait_line"] = m.group(0) if m else None
    i["faults"] = [l.strip() for l in log.split("\n") if FAULT_RE.search(l)]
    return i

def show_rates():
    print("== STAGE 1 RATES (27B Q4) ==")
    order = {1: ["base", "n5", "n10", "n50"], 2: ["n5", "n10", "n50", "base"],
             3: ["n10", "n50", "base", "n5"], 4: ["n50", "base", "n5", "n10"]}
    data = {a: {"tg256": [], "pp512": []} for a in ("base", "n5", "n10", "n50")}
    base_aa = None
    for R in range(1, 5):
        for arm in order[R]:
            p = os.path.join(BASE, "bash_._h1468_ab_arm.sh_rate_%s_%d.%s.log" % (arm, R, REV))
            i = parse(p)
            print("r%d %-4s present=%s rows=%s load_times=%s knob=%s cpu=%s wait_line=%s L10FINAL=%s rc=%s faults=%d att=%d" % (
                R, arm, i["present"], i["rows"], i["load_times"], i["knob"], i["cpu"], (i["wait_line"] or "")[:80],
                i["l10_final"], i["rc"], len(i["faults"]), i["att"]))
            if i["faults"]:
                for f in i["faults"][:5]: print("  FAULT: " + f[:200])
            if i["present"]:
                if "tg256" in i["bench"]: data[arm]["tg256"].append(i["bench"]["tg256"])
                if "pp512" in i["bench"]: data[arm]["pp512"].append(i["bench"]["pp512"])
    p = os.path.join(BASE, "bash_._h1468_ab_arm.sh_rate_base_5.%s.log" % REV)
    base_aa = parse(p)
    print("AA base present=%s rows=%s load_times=%s knob=%s cpu=%s L10FINAL=%s rc=%s faults=%d" % (
        base_aa["present"], base_aa["rows"], base_aa["load_times"], base_aa["knob"], base_aa["cpu"],
        base_aa["l10_final"], base_aa["rc"], len(base_aa["faults"])))
    print("\n-- per-arm stats (n=4) --")
    for arm in ("base", "n5", "n10", "n50"):
        for t in ("tg256", "pp512"):
            v = data[arm][t]
            if v:
                print("%-4s %s: mean=%.4f median=%.4f min=%.4f max=%.4f values=%s" % (
                    arm, t, st.mean(v), st.median(v), min(v), max(v), ["%.2f" % x for x in v]))
    for t in ("tg256", "pp512"):
        b = data["base"][t]
        if b:
            for arm in ("n5", "n10", "n50"):
                v = data[arm][t]
                if v:
                    print("%s %s vs base: mean %.4f vs %.4f -> delta %+.3f%%; median %+.3f%%; smallest_base=%.2f largest_arm=%.2f smallest_base_above_largest_arm=%s" % (
                        arm, t, st.mean(v), st.mean(b), (st.mean(v)/st.mean(b)-1)*100,
                        (st.median(v)/st.median(b)-1)*100, min(b), max(v), min(b) > max(v)))
    if base_aa["present"] and "tg256" in base_aa["bench"]:
        b = data["base"]["tg256"]
        aa_tg = base_aa["bench"]["tg256"]
        aa_pp = base_aa["bench"].get("pp512")
        print("AA base tg256=%.2f (base min %.2f max %.2f mean %.4f; AA vs base mean %+.3f%%) pp512=%s (base pp mean %.4f)" % (
            aa_tg, min(b), max(b), st.mean(b), (aa_tg/st.mean(b)-1)*100, aa_pp, st.mean(data["base"]["pp512"])))

def show_text():
    print("\n== STAGE 2 TEXT (27B Q4) ==")
    for tag, arm in (("p1", "n5"), ("p2", "n10"), ("p3", "n50")):
        vals = {}
        for a in ("base", arm):
            p = os.path.join(BASE, "bash_._h1468_ab_arm.sh_text_%s_%s.%s.log" % (a, tag, REV))
            i = parse(p)
            log = i["log"]
            print("\n%s %s present=%s bytes=%d knob=%s rc=%s faults=%d" % (tag, a, i["present"], len(log), i["knob"], i["rc"], len(i["faults"])))
            for field in ("next_token_ids", "stdout_response", "stripped_stderr", "log_sizes"):
                m = re.search(r"^" + field + r": (.*)$", log, re.M)
                v = m.group(1) if m else None
                print("  %s: %s" % (field, v))
                vals[(a, field)] = v
            if i["faults"]:
                for f in i["faults"][:5]: print("  FAULT: " + f[:200])
        for field in ("next_token_ids", "stdout_response", "stripped_stderr"):
            x, y = vals.get(("base", field)), vals.get((arm, field))
            print("%s base vs %s %s identical=%s" % (tag, arm, field, x is not None and x == y))
        for a in ("base", arm):
            o = os.path.join(BASE, "h1468_ab", "text_%s_%s.stdout.txt" % (tag, a))
            e = os.path.join(BASE, "h1468_ab", "text_%s_%s.stderr.txt" % (tag, a))
            print("  files %s %s: stdout=%s(%d) stderr=%s(%d)" % (tag, a, os.path.exists(o), os.path.getsize(o) if os.path.exists(o) else -1,
                                                                 os.path.exists(e), os.path.getsize(e) if os.path.exists(e) else -1))

def show_guards():
    print("\n== STAGE 3 GUARDS ==")
    for kind in ("guard1bq4", "guardmixed"):
        for r, arm in ((1, "base"), (1, "n50"), (2, "n50"), (2, "base")):
            p = os.path.join(BASE, "bash_._h1468_ab_arm.sh_%s_%s_%d.%s.log" % (kind, arm, r, REV))
            i = parse(p)
            print("%s r%d %-4s present=%s rows=%s knob=%s L10FINAL=%s rc=%s faults=%d att=%d" % (
                kind, r, arm, i["present"], i["rows"], i["knob"], i["l10_final"], i["rc"], len(i["faults"]), i["att"]))
            if i["faults"]:
                for f in i["faults"][:5]: print("  FAULT: " + f[:200])

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "rates"): show_rates()
    if mode in ("all", "text"): show_text()
    if mode in ("all", "guards"): show_guards()
