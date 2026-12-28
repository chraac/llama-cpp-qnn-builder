#!/usr/bin/env python3
"""h1462 Item 3 product A/B analyzer (read-only; raw numbers only)."""
import re, sys, os, statistics as st

REV = "e1d5bc95e3"
BASE = "run_logs/gaudi/device"
FAULT_RE = re.compile(r"\bERROR\b|\bE ggml|ggml-gaudi: .*failed|failed to|alloc failed|allocation failed|out of memory|OOM|SIGSEGV|Segmentation|not completed|tpc_hbw|reset device|exceeds LUT|no usable device|reading .* failed|upload failed|repack failed")

def read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().replace("\r", "")
    except OSError:
        return ""

def rows(log):
    out = []
    for m in re.finditer(r"^\|.*?\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|", log, re.M):
        out.append((m.group(1), float(m.group(2)), float(m.group(3))))
    return out

def getval(pat, text, default=None, flags=0):
    m = re.search(pat, text, flags)
    return m.group(1) if m else default

def parse(path, label):
    log = read(path)
    i = {"label": label, "path": path, "log": log, "present": bool(log), "rows": [], "bench": {},
         "knob": None, "faults": [], "rc": None}
    if not log:
        return i
    i["rows"] = rows(log)
    i["bench"] = {r[0]: r[1] for r in i["rows"]}
    ki = log.find("[gaudi-knobs]")
    kwin = log[ki:ki + 14000] if ki >= 0 else ""
    i["knob"] = getval(r"GGML_GAUDI_Q8_XP=([^ \n]+)", kwin)
    i["knob_line"] = ki >= 0
    i["xp_engaged"] = re.findall(r"^.*Q8 xp plane ENGAGED.*$", log, re.M)
    i["q8_body"] = re.findall(r"^.*Q8 decode body:.*$", log, re.M)
    i["q8_xp_trace"] = re.findall(r"^.*q8 xp trace:.*$", log, re.M)
    i["loads"] = {}
    for k in ("ggml_gemv_q8_0_lanes_xp", "ggml_quantize_q8_1_pack_xp", "ggml_gemv_q8_0_lanes_c",
              "ggml_quantize_q8_1", "ggml_gemv_q8_0_lanes_gu", "ggml_gemv_q8_0_lanes_gu_hoist",
              "ggml_gemv_q8_0_lanes_gu_hoist", "ggml_quantize_q8_1_pack"):
        i["loads"][k] = len(re.findall(r"kernel " + re.escape(k) + r":", log))
    fl = re.findall(r"L10 pass cache FINAL: (\d+) hits, (\d+) misses \(([0-9.]+) % hit\), (\d+) stored, (\d+) keys", log)
    i["l10_final"] = fl[-1] if fl else None
    cen = re.findall(r"L10 census:.*?(\d+) moe-ids, (\d+) token-cache", log)
    i["moe_ids"] = int(cen[-1][0]) if cen else None
    i["load_times"] = re.findall(r"load time =\s*([0-9.]+) ms", log)
    i["rc"] = getval(r"--- END \S+ rc=(-?\d+) ---", log)
    i["faults"] = [l.strip() for l in log.split("\n") if FAULT_RE.search(l)]
    i["att"] = len(re.findall(r"\[gaudi-device\] hlthunk launcher:", log))
    return i

def seg_counts(log, a, b, kernels):
    out = {}
    for k in kernels:
        out[k] = len(re.findall(r"launch trace: " + re.escape(k) + r" entry$", log[a:b], re.M))
    return out

Q8_KERNELS = ["ggml_gemv_q8_0_lanes_xp", "ggml_quantize_q8_1_pack_xp",
              "ggml_gemv_q8_0_lanes_c", "ggml_quantize_q8_1",
              "ggml_gemv_q8_0_lanes_gu", "ggml_gemv_q8_0_lanes_gu_hoist"]

def q4trace_counts(log, a, b, kernels):
    out = {}
    for k in kernels:
        out[k] = len(re.findall(r"q4 trace: LAUNCH kernel " + re.escape(k) + r" ", log[a:b]))
    return out

def show_mech():
    print("== STAGE 1 MECHANISM ==")
    for key in ("27bq8", "1bq8"):
        for arm in ("new", "old"):
            p = os.path.join(BASE, "bash_._h1462_ab_arm.sh_flipmech_%s_%s_1.%s.log" % (key, arm, REV))
            i = parse(p, "mech_%s_%s" % (key, arm))
            print("\n--- %s %s : %s present=%s bytes=%d rc=%s faults=%d att=%d" % (key, arm, p, i["present"], len(i["log"]), i["rc"], len(i["faults"]), i.get("att", 0)))
            if not i["present"]:
                continue
            print("  knob GGML_GAUDI_Q8_XP=%s" % i["knob"])
            print("  ENGAGED lines (%d): %s" % (len(i["xp_engaged"]), [x.strip() for x in i["xp_engaged"]]))
            print("  Q8 decode body lines (%d): %s" % (len(i["q8_body"]), [x.strip() for x in i["q8_body"]]))
            print("  q8 xp trace lines: %s" % [x.strip() for x in i["q8_xp_trace"]])
            print("  kernel loads: %s" % {k: v for k, v in i["loads"].items() if v})
            for k in ("ggml_gemv_q8_0_lanes_xp", "ggml_quantize_q8_1_pack_xp"):
                for l in re.findall(r"^.*kernel " + re.escape(k) + r":.*$", i["log"], re.M)[:1]:
                    print("    load: " + l.strip())
            log = i["log"]
            cidx = [m.start() for m in re.finditer(r"llama_context: constructing llama_context", log)]
            rws = list(re.finditer(r"^\|.*?\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|", log, re.M))
            pp = [m for m in rws if m.group(1).startswith("pp")]
            tg = [m for m in rws if m.group(1).startswith("tg")]
            seg = {}
            if len(cidx) >= 2 and pp and tg and cidx[0] < pp[0].start() < cidx[1] < tg[0].start():
                seg["pp"] = (cidx[0], pp[0].start())
                seg["tg"] = (cidx[1], tg[0].start())
            elif pp and tg and pp[0].start() < tg[0].start():
                seg["pp"] = (0, pp[0].start())
                seg["tg"] = (pp[0].start(), tg[0].start())
                print("  (segment fallback: no 2 constructing markers)")
            print("  rows=%s segs=%s" % (i["rows"], {k: (v[0], v[1]) for k, v in seg.items()}))
            for sname in ("pp", "tg"):
                if sname in seg:
                    cnt = seg_counts(log, *seg[sname], Q8_KERNELS)
                    q4c = q4trace_counts(log, *seg[sname], Q8_KERNELS)
                    print("  %s launch-trace entries: %s" % (sname, cnt))
                    print("  %s q4-trace LAUNCH lines: %s" % (sname, q4c))
            if "pp" in seg:
                print("  xp in pp segment: launch_trace_xp=%d pack_xp=%d q4trace_xp=%d" % (
                    seg_counts(log, *seg["pp"], ["ggml_gemv_q8_0_lanes_xp"])["ggml_gemv_q8_0_lanes_xp"],
                    seg_counts(log, *seg["pp"], ["ggml_quantize_q8_1_pack_xp"])["ggml_quantize_q8_1_pack_xp"],
                    q4trace_counts(log, *seg["pp"], ["ggml_gemv_q8_0_lanes_xp"])["ggml_gemv_q8_0_lanes_xp"]))
            if i["faults"]:
                for f in i["faults"][:5]:
                    print("  FAULT: " + f[:200])

def stats_block(vals):
    if not vals:
        return "n=0"
    return "n=%d mean=%.4f median=%.4f min=%.4f max=%.4f values=%s" % (
        len(vals), st.mean(vals), st.median(vals), min(vals), max(vals), ["%.2f" % x for x in vals])

def show_rates():
    print("\n== STAGE 2 RATES ==")
    for key in ("27bq8", "1bq8"):
        print("\n### %s ###" % key)
        data = {"new": {"tg64": [], "pp512": []}, "old": {"tg64": [], "pp512": []}}
        runs = [("new", r) for r in (1, 2, 3, 4)]
        seq = []
        for r in (1, 2, 3, 4):
            seq.append(("new", r)); seq.append(("old", r))
        seq.append(("old", 5))
        for arm, r in seq:
            p = os.path.join(BASE, "bash_._h1462_ab_arm.sh_fliprate_%s_%s_%d.%s.log" % (key, arm, r, REV))
            i = parse(p, "")
            tag = "AA" if r == 5 else "r%d" % r
            print("%s %-3s present=%s rows=%s load_times=%s knob=%s L10FINAL=%s rc=%s faults=%d att=%d" % (
                tag, arm, i["present"], i.get("rows"), i.get("load_times"), i.get("knob"), i.get("l10_final"),
                i.get("rc"), len(i.get("faults", [])), i.get("att", 0)))
            if i["faults"]:
                for f in i["faults"][:5]: print("  FAULT: " + f[:200])
            if r <= 4 and i["present"]:
                if "tg64" in i["bench"]: data[arm]["tg64"].append(i["bench"]["tg64"])
                if "pp512" in i["bench"]: data[arm]["pp512"].append(i["bench"]["pp512"])
        for arm in ("new", "old"):
            print("  %s tg64 : %s" % (arm, stats_block(data[arm]["tg64"])))
            print("  %s pp512: %s" % (arm, stats_block(data[arm]["pp512"])))
        for test in ("tg64", "pp512"):
            a, b = data["new"][test], data["old"][test]
            if a and b:
                print("  %s new/old median ratio=%.4f (%.2f%%), mean ratio=%.4f (%.2f%%), slowest_on=%.2f fastest_off=%.2f slowest_on_above_fastest_off=%s" % (
                    test, st.median(a)/st.median(b), (st.median(a)/st.median(b)-1)*100,
                    st.mean(a)/st.mean(b), (st.mean(a)/st.mean(b)-1)*100,
                    min(a), max(b), min(a) > max(b)))

def show_text():
    print("\n== STAGE 3 CORRECTNESS: TEXT ==")
    for key in ("27bq8", "1bq8"):
        vals = {}
        for arm in ("new", "old"):
            p = os.path.join(BASE, "bash_._h1462_ab_arm.sh_fliptext_%s_%s.%s.log" % (key, arm, REV))
            i = parse(p, "")
            log = i.get("log", "")
            print("\n%s %s present=%s bytes=%d knob=%s rc=%s faults=%d" % (key, arm, i["present"], len(log), i.get("knob"), i.get("rc"), len(i.get("faults", []))))
            for field in ("next_token_ids", "stdout_response", "stripped_stdout", "stripped_stderr", "stripped_combined", "log_sizes"):
                m = re.search(r"^" + field + r": (.*)$", log, re.M)
                v = m.group(1) if m else None
                print("  %s: %s" % (field, v))
                vals[(arm, field)] = v
            if i.get("faults"):
                for f in i["faults"][:5]: print("  FAULT: " + f[:200])
        for field in ("next_token_ids", "stdout_response", "stripped_combined"):
            a, b = vals.get(("new", field)), vals.get(("old", field))
            print("%s %s identical=%s" % (key, field, a is not None and a == b))
        sp = os.path.join(BASE, "h1462_ab")
        for arm in ("new", "old"):
            o = os.path.join(sp, "fliptext_%s_%s.stdout.txt" % (key, arm))
            e = os.path.join(sp, "fliptext_%s_%s.stderr.txt" % (key, arm))
            print("  files %s %s: stdout=%s(%d) stderr=%s(%d)" % (
                key, arm, os.path.exists(o), os.path.getsize(o) if os.path.exists(o) else -1,
                os.path.exists(e), os.path.getsize(e) if os.path.exists(e) else -1))

def show_ppl():
    print("\n== STAGE 3 CORRECTNESS: PERPLEXITY ==")
    for key in ("27bq8", "1bq8"):
        lines = {}
        for arm in ("new", "old"):
            p = os.path.join(BASE, "bash_._h1462_ab_arm.sh_flipppl_%s_%s.%s.log" % (key, arm, REV))
            i = parse(p, "")
            log = i.get("log", "")
            cl = re.findall(r"^\[1\][^\n]*$", log, re.M)
            fin = re.findall(r"Final estimate: PPL = .*", log)
            lines[arm] = cl[-1] if cl else None
            print("\n%s %s present=%s knob=%s L10FINAL=%s rc=%s faults=%d" % (key, arm, i["present"], i.get("knob"), i.get("l10_final"), i.get("rc"), len(i.get("faults", []))))
            print("  chunks: %s" % lines[arm])
            print("  final: %s" % (fin[-1] if fin else None))
            for f in i.get("faults", [])[:5]: print("  FAULT: " + f[:200])
        print("%s chunk lines identical=%s" % (key, lines.get("new") is not None and lines.get("new") == lines.get("old")))

def show_battery():
    print("\n== STAGE 3 CORRECTNESS: BATTERY (MUL_MAT) ==")
    for arm in ("new", "old"):
        p = os.path.join(BASE, "bash_._h1462_ab_arm.sh_flipbattery_%s.%s.log" % (arm, REV))
        i = parse(p, "")
        log = i.get("log", "")
        passed = re.findall(r"(\d+)/(\d+) tests passed", log)
        ok = len(re.findall(r":\s*\x1b\[1;32mOK\x1b\[0m|\bOK\b", log))
        fail = len(re.findall(r":\s*(?:\x1b\[1;31m)?FAIL\b|\bFAIL\b", log))
        print("\nbattery %s present=%s knob=%s rc=%s faults=%d passed=%s OK_count=%d FAIL_count=%d" % (
            arm, i["present"], i.get("knob"), i.get("rc"), len(i.get("faults", [])), passed, ok, fail))
        m = re.findall(r"^.*(?:tests passed|backends passed|Backend GAUDI).*$", log, re.M)
        for x in m[-4:]: print("  " + re.sub(r"\x1b\[[0-9;]*m", "", x).strip())
        for f in i.get("faults", [])[:5]: print("  FAULT: " + f[:200])

def show_guards():
    print("\n== STAGE 4 GUARDS ==")
    specs = [("guard27q4", "27B Q4", "tg256", "pp1024"),
             ("guard1bq4km", "1B Q4_K_M", "tg64", "pp512"),
             ("guardf8", "aligned F8", "tg128", "pp512"),
             ("guardmixed", "mixed F8/Q8", "tg128", "pp512")]
    XP_RE = re.compile(r"Q8 xp plane ENGAGED|kernel ggml_gemv_q8_0_lanes_xp:|kernel ggml_quantize_q8_1_pack_xp:|launch trace: ggml_gemv_q8_0_lanes_xp|launch trace: ggml_quantize_q8_1_pack_xp|q8 xp trace:")
    for kind, label, tgname, ppname in specs:
        print("\n-- %s (%s) --" % (kind, label))
        vals = {"new": [], "old": []}
        ppv = {"new": [], "old": []}
        for r, arm in ((1, "new"), (1, "old"), (2, "old"), (2, "new")):
            p = os.path.join(BASE, "bash_._h1462_ab_arm.sh_flip%s_%s_%d.%s.log" % (kind, arm, r, REV))
            i = parse(p, "")
            log = i.get("log", "")
            xplines = [x.strip() for x in XP_RE.findall(log)]
            xpline_lines = [l.strip() for l in log.split("\n") if XP_RE.search(l)]
            brk = {
                "engaged": len(re.findall(r"Q8 xp plane ENGAGED", log)),
                "load_gemv_xp": len(re.findall(r"kernel ggml_gemv_q8_0_lanes_xp:", log)),
                "load_pack_xp": len(re.findall(r"kernel ggml_quantize_q8_1_pack_xp:", log)),
                "launch_gemv_xp": len(re.findall(r"launch trace: ggml_gemv_q8_0_lanes_xp", log)),
                "launch_pack_xp": len(re.findall(r"launch trace: ggml_quantize_q8_1_pack_xp", log)),
                "q8_xp_trace": len(re.findall(r"q8 xp trace:", log)),
            }
            print("  r%d %-3s present=%s rows=%s knob=%s xp_lines=%d breakdown=%s L10FINAL=%s rc=%s faults=%d" % (
                r, arm, i["present"], i.get("rows"), i.get("knob"), len(xpline_lines), brk,
                i.get("l10_final"), i.get("rc"), len(i.get("faults", []))))
            for f in i.get("faults", [])[:5]: print("    FAULT: " + f[:200])
            if i["present"] and tgname in i["bench"]: vals[arm].append(i["bench"][tgname])
            if i["present"] and ppname in i["bench"]: ppv[arm].append(i["bench"][ppname])
        for arm in ("new", "old"):
            print("  %s %s mean=%s %s; %s mean=%s %s" % (
                arm, tgname, "%.4f" % st.mean(vals[arm]) if vals[arm] else "n/a", ["%.2f" % x for x in vals[arm]],
                ppname, "%.4f" % st.mean(ppv[arm]) if ppv[arm] else "n/a", ["%.2f" % x for x in ppv[arm]]))
        if vals["new"] and vals["old"]:
            mn, mo = st.mean(vals["new"]), st.mean(vals["old"])
            pn, po = st.mean(ppv["new"]), st.mean(ppv["old"])
            print("  delta %s new/old = %.3f%%; %s delta = %.3f%%" % (tgname, (mn/mo-1)*100, ppname, (pn/po-1)*100))

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "mech"): show_mech()
    if mode in ("all", "rates"): show_rates()
    if mode in ("all", "text"): show_text()
    if mode in ("all", "ppl"): show_ppl()
    if mode in ("all", "battery"): show_battery()
    if mode in ("all", "guards"): show_guards()
