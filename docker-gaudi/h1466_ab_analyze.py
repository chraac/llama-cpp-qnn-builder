#!/usr/bin/env python3
"""h1466 ARC_DEBUG flagless A/B analyzer (read-only; raw numbers only)."""
import re, sys, os, statistics as st

REV = "a4b9a5a8f3"
BASE = "run_logs/gaudi/device"
FAULT_RE = re.compile(r"\bERROR\b|\bE ggml|ggml-gaudi: .*failed|failed to|alloc failed|allocation failed|out of memory|OOM|SIGSEGV|Segmentation|not completed|tpc_hbw|reset device|exceeds LUT|no usable device|reading .* failed|upload failed|repack failed|ARC0 DCCM|SET_MODE|ctx_init|scal_init")
ERR_LINE_RE = re.compile(r"ARC0 DCCM|scal_init|SET_MODE|ctx_init|no usable device|alloc failed|allocation failed|refused|\bERROR\b|\bE ggml|failed|fault", re.I)
DEBUG_LINE = "ggml-gaudi: sched-arc: device in debug mode"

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
         "rc": None, "faults": [], "load_times": [], "att": 0, "l10_final": None, "debug_line": 0}
    if not log:
        return i
    i["rows"] = rows(log)
    i["bench"] = {r[0]: r[1] for r in i["rows"]}
    ki = log.find("[gaudi-knobs]")
    kw = log[ki:ki + 14000] if ki >= 0 else ""
    m = re.search(r"GGML_GAUDI_ARC_DEBUG=([^ \n]+)", kw)
    i["knob"] = m.group(1) if m else None
    i["rc"] = (re.search(r"--- END \S+ rc=(-?\d+) ---", log) or [None, None])[1]
    i["load_times"] = re.findall(r"load time =\s*([0-9.]+) ms", log)
    i["att"] = len(re.findall(r"\[gaudi-device\] hlthunk launcher:", log))
    i["debug_line"] = len(re.findall(re.escape(DEBUG_LINE), log))
    fl = re.findall(r"L10 pass cache FINAL: (\d+) hits, (\d+) misses \(([0-9.]+) % hit\), (\d+) stored, (\d+) keys", log)
    i["l10_final"] = fl[-1] if fl else None
    i["faults"] = [l.strip() for l in log.split("\n") if FAULT_RE.search(l)]
    i["err_lines"] = [l.strip() for l in log.split("\n")
                      if ERR_LINE_RE.search(l) and "L10 census:" not in l and "refused: 0 holds" not in l]
    return i

def errprint(i, maxn=30):
    if i.get("err_lines"):
        print("  error-like lines (%d):" % len(i["err_lines"]))
        for l in i["err_lines"][:maxn]:
            print("    " + l[:240])
    else:
        print("  error-like lines: 0")

def show_smoke():
    print("== STAGE 1 SMOKE (27B Q4) ==")
    for arm in ("off", "on"):
        p = os.path.join(BASE, "bash_._h1466_ab_arm.sh_smoke_%s.%s.log" % (arm, REV))
        i = parse(p)
        print("\n--- smoke %s : %s present=%s bytes=%d rc=%s" % (arm, p, i["present"], len(i["log"]), i["rc"]))
        if not i["present"]:
            continue
        print("  knob GGML_GAUDI_ARC_DEBUG=%s" % i["knob"])
        print("  debug-mode line ('%s') count=%d" % (DEBUG_LINE, i["debug_line"]))
        print("  attestation lines=%d" % i["att"])
        print("  rows=%s load_times=%s" % (i["rows"], i["load_times"]))
        print("  L10FINAL=%s" % (i["l10_final"],))
        errprint(i)

def show_rates():
    print("\n== STAGE 2 RATES (27B Q4) ==")
    data = {"off": {"tg256": [], "pp512": []}, "on": {"tg256": [], "pp512": []}}
    seq = []
    for r in (1, 2, 3, 4):
        seq.append(("off", r)); seq.append(("on", r))
    seq.append(("on", 5))
    for arm, r in seq:
        p = os.path.join(BASE, "bash_._h1466_ab_arm.sh_rate_%s_%d.%s.log" % (arm, r, REV))
        i = parse(p)
        tag = "AA" if r == 5 else "r%d" % r
        print("%s %-3s present=%s rows=%s load_times=%s knob=%s debug_line=%d L10FINAL=%s rc=%s faults=%d att=%d" % (
            tag, arm, i["present"], i["rows"], i["load_times"], i["knob"], i["debug_line"], i["l10_final"],
            i["rc"], len(i["faults"]), i["att"]))
        if i["faults"]:
            for f in i["faults"][:5]: print("  FAULT: " + f[:200])
        if r <= 4 and i["present"]:
            if "tg256" in i["bench"]: data[arm]["tg256"].append(i["bench"]["tg256"])
            if "pp512" in i["bench"]: data[arm]["pp512"].append(i["bench"]["pp512"])
    for arm in ("off", "on"):
        for t in ("tg256", "pp512"):
            v = data[arm][t]
            if v:
                print("  %s %s: n=%d mean=%.4f median=%.4f min=%.4f max=%.4f values=%s" % (
                    arm, t, len(v), st.mean(v), st.median(v), min(v), max(v), ["%.2f" % x for x in v]))
    for t in ("tg256", "pp512"):
        a, b = data["off"][t], data["on"][t]
        if a and b:
            print("  %s off/on median ratio=%.4f (%.2f%%), mean ratio=%.4f (%.2f%%), slowest_off=%.2f fastest_on=%.2f slowest_off_above_fastest_on=%s" % (
                t, st.median(a)/st.median(b), (st.median(a)/st.median(b)-1)*100,
                st.mean(a)/st.mean(b), (st.mean(a)/st.mean(b)-1)*100, min(a), max(b), min(a) > max(b)))

def show_text():
    print("\n== STAGE 3 TEXT (27B Q4) ==")
    vals = {}
    for arm in ("off", "on"):
        p = os.path.join(BASE, "bash_._h1466_ab_arm.sh_text_%s.%s.log" % (arm, REV))
        i = parse(p)
        log = i["log"]
        print("\n%s present=%s bytes=%d knob=%s debug_line=%d rc=%s faults=%d" % (
            arm, i["present"], len(log), i["knob"], i["debug_line"], i["rc"], len(i["faults"])))
        for field in ("next_token_ids", "stdout_response", "stripped_stderr", "log_sizes"):
            m = re.search(r"^" + field + r": (.*)$", log, re.M)
            v = m.group(1) if m else None
            print("  %s: %s" % (field, v))
            vals[(arm, field)] = v
        errprint(i)
    for field in ("next_token_ids", "stdout_response", "stripped_stderr", "log_sizes"):
        a, b = vals.get(("off", field)), vals.get(("on", field))
        print("text %s identical=%s" % (field, a is not None and a == b))
    for arm in ("off", "on"):
        o = os.path.join(BASE, "h1466_ab", "text_%s.stdout.txt" % arm)
        e = os.path.join(BASE, "h1466_ab", "text_%s.stderr.txt" % arm)
        print("files %s: stdout=%s(%d) stderr=%s(%d)" % (arm, os.path.exists(o), os.path.getsize(o) if os.path.exists(o) else -1,
                                                         os.path.exists(e), os.path.getsize(e) if os.path.exists(e) else -1))

def show_guards():
    print("\n== STAGE 3 GUARDS ==")
    for kind, tg, pp in (("guard1bq4", "tg256", "pp512"), ("guardmixed", "tg128", "pp512")):
        for arm in ("off", "on"):
            p = os.path.join(BASE, "bash_._h1466_ab_arm.sh_%s_%s.%s.log" % (kind, arm, REV))
            i = parse(p)
            print("%s %-3s present=%s rows=%s knob=%s debug_line=%d L10FINAL=%s rc=%s faults=%d att=%d" % (
                kind, arm, i["present"], i["rows"], i["knob"], i["debug_line"], i["l10_final"], i["rc"], len(i["faults"]), i["att"]))
            if i["faults"]:
                for f in i["faults"][:5]: print("  FAULT: " + f[:200])
            errprint(i, 10)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "smoke"): show_smoke()
    if mode in ("all", "rates"): show_rates()
    if mode in ("all", "text"): show_text()
    if mode in ("all", "guards"): show_guards()
