#!/usr/bin/env python3
"""h1458 Q8_0 flagless flip gate analyzer (read-only; raw numbers only)."""
import re, sys, os, statistics as st

REV = "a8c6803a63"
BASE = "run_logs/gaudi/device"

FAULT_RE = re.compile(r"\bERROR\b|\bE ggml|ggml-gaudi: .*failed|failed to|alloc failed|allocation failed|out of memory|OOM|SIGSEGV|Segmentation|not completed|tpc_hbw|reset device|exceeds LUT|no usable device|slot arena failed|reading .* failed|upload failed")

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

def getval(pattern, text, default=None):
    m = re.search(pattern, text)
    return m.group(1) if m else default

def parse_log(path, label):
    log = read(path)
    info = {"label": label, "path": path, "log": log, "present": bool(log), "rows": [], "bench": {},
            "knob": None, "fills": 0, "kernel_loads": 0, "l10_final": None, "moe_ids": None,
            "rc": None, "faults": [], "att": 0}
    if not log:
        return info
    info["rows"] = rows(log)
    info["bench"] = {r[0]: r[1] for r in info["rows"]}
    ki = log.find("[gaudi-knobs]")
    kwin = log[ki:ki + 14000] if ki >= 0 else ""
    info["knob"] = getval(r"GGML_GAUDI_MOE_SLOT_QUANT_Q8=([^ \n]+)", kwin)
    info["knob_line_present"] = ki >= 0
    info["knob_extra"] = {k: getval(re.escape(k) + r"=([^ \n]+)", kwin) for k in (
        "GGML_GAUDI_WEIGHT_ON_DEVICE", "GGML_GAUDI_PASS_CACHE", "GGML_GAUDI_LAUNCH_TIMING", "GGML_GAUDI_Q8_TRACE", "GGML_GAUDI_SET_ROWS_STRIDED")}
    info["fills"] = len(re.findall(r"^.*q8_0 slot arena .*$", log, re.M))
    info["kernel_loads"] = len(re.findall(r"kernel ggml_moe_q8_0_slot_gemv_kc:", log))
    fl = re.findall(r"L10 pass cache FINAL: (\d+) hits, (\d+) misses \(([0-9.]+) % hit\), (\d+) stored, (\d+) keys", log)
    info["l10_final"] = fl[-1] if fl else None
    cen = re.findall(r"L10 census:.*?(\d+) moe-ids, (\d+) token-cache", log)
    info["moe_ids"] = int(cen[-1][0]) if cen else None
    info["rc"] = getval(r"--- END \S+ rc=(-?\d+) ---", log)
    info["faults"] = [l.strip() for l in log.split("\n") if FAULT_RE.search(l)]
    info["att"] = len(re.findall(r"\[gaudi-device\] hlthunk launcher:", log))
    return info

def flip_group():
    print("== F1/F2/F3 flip rounds (new=knob unset, old=knob 0) ==")
    data = {"new": [], "old": []}
    for R in range(1, 9):
        for arm in ("new", "old"):
            p = os.path.join(BASE, "bash_._h1458_q8_arm.sh_flip_%s_%d.%s.log" % (arm, R, REV))
            i = parse_log(p, "flip_%s_r%d" % (arm, R))
            print("run r%d %-3s | present=%s rows=%s knob=%s fills=%d kernel_loads=%d L10FINAL=%s moe-ids=%s rc=%s faults=%d att=%d"
                  % (R, arm, i["present"], i.get("rows"), i.get("knob"), i.get("fills", -1), i.get("kernel_loads", -1),
                     i.get("l10_final"), i.get("moe_ids"), i.get("rc"), len(i.get("faults", [])), i.get("att", 0)))
            if i["faults"]:
                for f in i["faults"][:5]:
                    print("    FAULT:", f[:200])
            if i["present"] and i["bench"].get("tg128") is not None:
                data[arm].append(i["bench"]["tg128"])
    p = os.path.join(BASE, "bash_._h1458_q8_arm.sh_flip_old_9.%s.log" % REV)
    i = parse_log(p, "flip_old_aa")
    print("run AA old | present=%s rows=%s knob=%s fills=%d kernel_loads=%d L10FINAL=%s moe-ids=%s rc=%s faults=%d att=%d"
          % (i["present"], i.get("rows"), i.get("knob"), i.get("fills", -1), i.get("kernel_loads", -1), i.get("l10_final"),
             i.get("moe_ids"), i.get("rc"), len(i.get("faults", [])), i.get("att", 0)))
    # full per-arm stats for both tests
    for arm in ("new", "old"):
        tg = []; pp = []
        for R in range(1, 9):
            p = os.path.join(BASE, "bash_._h1458_q8_arm.sh_flip_%s_%d.%s.log" % (arm, R, REV))
            i = parse_log(p, "")
            if i["bench"].get("tg128") is not None: tg.append(i["bench"]["tg128"])
            if i["bench"].get("pp512") is not None: pp.append(i["bench"]["pp512"])
        for name, v in (("tg128", tg), ("pp512", pp)):
            if v:
                print("  %s %s: n=%d mean=%.4f median=%.4f min=%.4f max=%.4f values=%s"
                      % (arm, name, len(v), st.mean(v), st.median(v), min(v), max(v), ["%.2f" % x for x in v]))
    tg_n, tg_o, pp_n, pp_o = [], [], [], []
    for R in range(1, 9):
        for arm in ("new", "old"):
            i = parse_log(os.path.join(BASE, "bash_._h1458_q8_arm.sh_flip_%s_%d.%s.log" % (arm, R, REV)), "")
            (tg_n if arm == "new" else tg_o).append(i["bench"].get("tg128"))
            (pp_n if arm == "new" else pp_o).append(i["bench"].get("pp512"))
    if all(tg_n) and all(tg_o):
        print("  tg128 new/old median ratio=%.4f (%.2f%%), mean ratio=%.4f (%.2f%%), slowest_new=%.2f fastest_old=%.2f slowest_new_above_fastest_old=%s"
              % (st.median(tg_n)/st.median(tg_o), (st.median(tg_n)/st.median(tg_o)-1)*100,
                 st.mean(tg_n)/st.mean(tg_o), (st.mean(tg_n)/st.mean(tg_o)-1)*100,
                 min(tg_n), max(tg_o), min(tg_n) > max(tg_o)))
    if all(pp_n) and all(pp_o):
        print("  pp512 new/old median ratio=%.4f (%.2f%%), mean ratio=%.4f (%.2f%%), slowest_new=%.2f fastest_old=%.2f slowest_new_above_fastest_old=%s"
              % (st.median(pp_n)/st.median(pp_o), (st.median(pp_n)/st.median(pp_o)-1)*100,
                 st.mean(pp_n)/st.mean(pp_o), (st.mean(pp_n)/st.mean(pp_o)-1)*100,
                 min(pp_n), max(pp_o), min(pp_n) > max(pp_o)))

def text_group():
    print("\n== F4 text pair (new vs old) ==")
    for arm in ("new", "old"):
        p = os.path.join(BASE, "bash_._h1458_q8_arm.sh_fliptext_%s.%s.log" % (arm, REV))
        i = parse_log(p, "fliptext_%s" % arm)
        log = i.get("log", "")
        ids = getval(r"^next_token_ids: (.*)$", log)
        resp = getval(r"^stdout_response: (.*)$", log)
        print("%s present=%s knob=%s fills=%d loads=%d L10FINAL=%s moe-ids=%s rc=%s faults=%d" % (arm, i["present"], i.get("knob"), i.get("fills", -1), i.get("kernel_loads", -1), i.get("l10_final"), i.get("moe_ids"), i.get("rc"), len(i.get("faults", []))))
        print("  next_token_ids: %s" % ids)
        print("  stdout_response: %s" % resp)
    a = read(os.path.join(BASE, "bash_._h1458_q8_arm.sh_fliptext_new.%s.log" % REV))
    b = read(os.path.join(BASE, "bash_._h1458_q8_arm.sh_fliptext_old.%s.log" % REV))
    ka = getval(r"^next_token_ids: (.*)$", a); kb = getval(r"^next_token_ids: (.*)$", b)
    ra = getval(r"^stdout_response: (.*)$", a); rb = getval(r"^stdout_response: (.*)$", b)
    print("identical next_token_ids=%s stdout_response=%s" % (ka == kb, ra == rb))
    sp = os.path.join(BASE, "h1458_q8_gate")
    for arm in ("new", "old"):
        p = os.path.join(sp, "fliptext_%s.stdout.txt" % arm)
        print("stdout file %s exists=%s bytes=%d" % (p, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else -1))

def ppl_group():
    print("\n== F5 perplexity pair (new vs old) ==")
    lines = {}
    for arm in ("new", "old"):
        p = os.path.join(BASE, "bash_._h1458_q8_arm.sh_flipppl_%s.%s.log" % (arm, REV))
        i = parse_log(p, "flipppl_%s" % arm)
        log = i.get("log", "")
        cl = re.findall(r"^\[1\][^\n]*$", log, re.M)
        fin = re.findall(r"Final estimate: PPL = .*", log)
        lines[arm] = cl[-1] if cl else None
        print("%s present=%s knob=%s fills=%d loads=%d L10FINAL=%s moe-ids=%s rc=%s faults=%d" % (arm, i["present"], i.get("knob"), i.get("fills", -1), i.get("kernel_loads", -1), i.get("l10_final"), i.get("moe_ids"), i.get("rc"), len(i.get("faults", []))))
        print("  chunks: %s" % lines[arm])
        print("  final: %s" % (fin[-1] if fin else None))
    print("chunk lines identical=%s" % (lines.get("new") is not None and lines.get("new") == lines.get("old")))

def guard_group():
    print("\n== F7 guards (new, old, old, new) ==")
    specs = [("guardq4", "Q4 35B", "tg256", "pp512"),
             ("guard27", "27B Q4", "tg256", "pp512"),
             ("guardb1", "1B Q8_0", "tg16", "pp32"),
             ("guardf8", "aligned F8", "tg128", "pp512")]
    for kind, label, tgname, ppname in specs:
        print("\n-- %s (%s) --" % (kind, label))
        vals = {"new": [], "old": []}
        ppv = {"new": [], "old": []}
        for r, arm in ((1, "new"), (1, "old"), (2, "old"), (2, "new")):
            p = os.path.join(BASE, "bash_._h1458_q8_arm.sh_%s_%s_%d.%s.log" % (kind, arm, r, REV))
            i = parse_log(p, "%s_%s_r%d" % (kind, arm, r))
            rows_s = i.get("rows")
            print("  r%d %-3s present=%s rows=%s knob=%s fills=%d kernel_loads=%d L10FINAL=%s moe-ids=%s rc=%s faults=%d"
                  % (r, arm, i["present"], rows_s, i.get("knob"), i.get("fills", -1), i.get("kernel_loads", -1),
                     i.get("l10_final"), i.get("moe_ids"), i.get("rc"), len(i.get("faults", []))))
            if i["faults"]:
                for f in i["faults"][:5]:
                    print("    FAULT:", f[:200])
            if i["present"] and tgname in i["bench"]:
                vals[arm].append(i["bench"][tgname])
            if i["present"] and ppname in i["bench"]:
                ppv[arm].append(i["bench"][ppname])
        for arm in ("new", "old"):
            print("  %s %s mean=%s %s; %s mean=%s %s" % (
                arm, tgname, ("%.4f" % st.mean(vals[arm])) if vals[arm] else "n/a", ["%.2f" % x for x in vals[arm]],
                ppname, ("%.4f" % st.mean(ppv[arm])) if ppv[arm] else "n/a", ["%.2f" % x for x in ppv[arm]]))
        if vals["new"] and vals["old"]:
            mn, mo = st.mean(vals["new"]), st.mean(vals["old"])
            pn, po = st.mean(ppv["new"]), st.mean(ppv["old"])
            print("  delta %s new vs old = %.3f%%; %s delta = %.3f%%" % (tgname, (mn/mo - 1)*100, ppname, (pn/po - 1)*100))

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "flip"): flip_group()
    if mode in ("all", "text"): text_group()
    if mode in ("all", "ppl"): ppl_group()
    if mode in ("all", "guards"): guard_group()
