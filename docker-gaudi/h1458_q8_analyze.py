#!/usr/bin/env python3
"""h1458 Q8_0 slot kernel gate log analyzer (read-only; raw numbers only)."""
import re, sys, os, math, glob

REV = "4de7c82d3d"
BASE = "run_logs/gaudi/device"

def read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().replace("\r", "")
    except OSError:
        return ""

def knob(line, name):
    m = re.search(re.escape(name) + r"=([^ ]*)", line)
    return m.group(1) if m else None

def rows(log):
    out = []
    for m in re.finditer(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(pp512|tg128)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|", log, re.M):
        out.append({"test": m.group(7), "t": float(m.group(8)), "sd": float(m.group(9)), "pos": m.start()})
    return out

def trace_counts(log, kname, a, b):
    pat = re.compile(r"launch trace: " + re.escape(kname) + r" entry$", re.M)
    return len(pat.findall(log[a:b]))

def stage_a():
    print("== STAGE A ==")
    for arm in ("off", "on"):
        p = os.path.join(BASE, "bash_._h1458_q8_arm.sh_stageA_%s_1.%s.log" % (arm, REV))
        print("\n--- arm %s : %s ---" % (arm, p))
        log = read(p)
        if not log:
            print("  MISSING LOG")
            continue
        lines = log.split("\n")
        print("  bytes=%d lines=%d" % (len(log), len(lines)))
        att = [l for l in lines if "[gaudi-device] hlthunk launcher:" in l]
        print("  attestation lines (%d): %s" % (len(att), att))
        kn = [l for l in lines if l.startswith("[gaudi-knobs]")]
        for l in kn[:1]:
            for k in ("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "GGML_GAUDI_WEIGHT_ON_DEVICE", "GGML_GAUDI_PASS_CACHE",
                      "GGML_GAUDI_LAUNCH_TIMING", "GGML_GAUDI_Q8_TRACE", "GGML_GAUDI_MOE_SLOT_QUANT"):
                print("  knob %s = %s" % (k, knob(l, k)))
        fills = [l for l in lines if "slot arena" in l.lower()]
        sizes = {}
        for l in fills:
            m = re.search(r"(\d+) experts, ([0-9.]+) \+ ([0-9.]+) MiB", l)
            if m:
                key = (m.group(1), m.group(2), m.group(3))
                sizes[key] = sizes.get(key, 0) + 1
        print("  q8_0 slot arena fills: %d  sizes=%s" % (len(fills), sizes))
        for l in fills:
            print("    " + l.strip())
        kload = [l for l in lines if "kernel ggml_moe_q8_0_slot_gemv_kc:" in l]
        print("  slot kernel load lines (%d):" % len(kload))
        for l in kload:
            print("    " + l.strip())
        other_load = [l for l in lines if "kernel ggml_moe_q4_0_slot_gemv_kc:" in l]
        print("  Q4 slot kernel load lines (%d): %s" % (len(other_load), other_load[:2]))
        for l in lines:
            if "L10 census:" in l:
                print("  " + l.strip())
            if "L10 pass cache FINAL:" in l:
                print("  " + l.strip())
        rs = rows(log)
        print("  bench rows: %s" % [(r["test"], r["t"], r["sd"]) for r in rs])
        for l in lines:
            if "load time" in l:
                print("  " + l.strip())
        # segments
        cidx = [m.start() for m in re.finditer(r"llama_context: constructing llama_context", log)]
        pp = [r for r in rs if r["test"] == "pp512"]
        tg = [r for r in rs if r["test"] == "tg128"]
        seg = {}
        if len(cidx) >= 2 and pp and tg and cidx[0] < pp[0]["pos"] < cidx[1] < tg[0]["pos"]:
            seg["pp512"] = (cidx[0], pp[0]["pos"])
            seg["tg128"] = (cidx[1], tg[0]["pos"])
        kernels = ["ggml_moe_q8_0_slot_gemv_kc", "ggml_gemv_q8_0_lanes_c", "ggml_get_rows_f32",
                   "ggml_quantize_q8_1", "ggml_set_rows_f32"]
        print("  trace segments: %s" % ({k: (v[0], v[1]) for k, v in seg.items()}))
        for knam in kernels:
            tot = len(re.findall(r"launch trace: " + re.escape(knam) + r" entry$", log, re.M))
            line = "  launches %-32s total=%d" % (knam, tot)
            if "pp512" in seg:
                cp = trace_counts(log, knam, *seg["pp512"])
                ct = trace_counts(log, knam, *seg["tg128"])
                line += "  pp512_seg=%d tg128_seg=%d (per_tg_token=%.2f)" % (cp, ct, ct / 128.0)
            print(line)
        errs = [l for l in lines if re.search(r"error|ERROR|failed|fault|abort|SIGSEGV|not completed|exceeds", l, re.I)
                and "no error" not in l.lower()]
        print("  error/fault-ish lines: %d" % len(errs))
        for l in errs[:40]:
            print("    " + l.strip()[:220])

def stage_b():
    print("== STAGE B ==")
    arms = []
    for R in range(1, 7):
        for arm in ("on", "off"):
            arms.append((R, arm, "bash_._h1458_q8_arm.sh_bench_%s_%d" % (arm, R),
                         os.path.join(BASE, "bash_._h1458_q8_arm.sh_bench_%s_%d.%s.log" % (arm, R, REV))))
    arms.append((7, "off", "bash_._h1458_q8_arm.sh_bench_off_7", os.path.join(BASE, "bash_._h1458_q8_arm.sh_bench_off_7.%s.log" % REV)))
    data = {"on": {"tg": [], "pp": []}, "off": {"tg": [], "pp": []}}
    n = 0
    for R, arm, tag, p in arms:
        n += 1
        log = read(p)
        print("\nrun %d (round %s arm %s): %s bytes=%d" % (n, R, arm, p, len(log)))
        if not log:
            print("  MISSING LOG")
            continue
        rs = rows(log)
        tg = [r for r in rs if r["test"] == "tg128"]
        pp = [r for r in rs if r["test"] == "pp512"]
        loads = re.findall(r"load time =\s*([0-9.]+) ms", log)
        fin = re.findall(r"L10 pass cache FINAL: (\d+) hits, (\d+) misses \(([0-9.]+) % hit\), (\d+) stored, (\d+) keys", log)
        cen = re.findall(r"L10 census:.*?(\d+) moe-ids, (\d+) token-cache", log)
        att = len(re.findall(r"\[gaudi-device\] hlthunk launcher:", log))
        kline = [l for l in log.split("\n") if l.startswith("[gaudi-knobs]")]
        kv = {k: knob(kline[0], k) for k in ("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "GGML_GAUDI_WEIGHT_ON_DEVICE", "GGML_GAUDI_PASS_CACHE")} if kline else {}
        ppv = (pp[-1]["t"], pp[-1]["sd"]) if pp else None
        tgv = (tg[-1]["t"], tg[-1]["sd"]) if tg else None
        if tgv:
            data[arm]["tg"].append(tgv[0])
        if ppv:
            data[arm]["pp"].append(ppv[0])
        print("  rows: pp512=%s tg128=%s" % (ppv, tgv))
        print("  load times (ms): %s" % loads)
        print("  L10 FINAL (hits,misses,hit%%,stored,keys): %s" % ((fin[-1] if fin else None),))
        print("  moe-ids refusals: %s  token-cache: %s" % ((cen[-1][0], cen[-1][1]) if cen else (None, None)))
        print("  attestations=%d knobs=%s" % (att, kv))
    print("\n== SUMMARY ==")
    def stat(v):
        if not v:
            return "n=0"
        s = sorted(v)
        med = (s[(len(s)-1)//2] + s[len(s)//2]) / 2.0
        mean = sum(v) / len(v)
        return "n=%d median=%.4f mean=%.4f min=%.4f max=%.4f values=%s" % (len(v), med, mean, s[0], s[-1], ["%.2f" % x for x in v])
    for arm in ("on", "off"):
        print("  %s tg128 : %s" % (arm, stat(data[arm]["tg"])))
        print("  %s pp512 : %s" % (arm, stat(data[arm]["pp"])))
    for key in ("tg", "pp"):
        if data["on"][key] and data["off"][key]:
            on_med = sorted(data["on"][key]); off_med = sorted(data["off"][key])
            med = lambda s: (s[(len(s)-1)//2] + s[len(s)//2]) / 2.0
            ratio = med(on_med) / med(off_med)
            mean_ratio = (sum(on_med)/len(on_med)) / (sum(off_med)/len(off_med))
            print("  %s on/off median ratio=%.4f (%.2f%%), mean ratio=%.4f (%.2f%%), slowest_on=%.2f fastest_off=%.2f slowest_on_above_fastest_off=%s" % (
                key, ratio, (ratio-1)*100, mean_ratio, (mean_ratio-1)*100, min(on_med), max(off_med), min(on_med) > max(off_med)))

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stageA"
    if mode == "stageA":
        stage_a()
    elif mode == "stageB":
        stage_b()
