#!/usr/bin/env python3
"""h1453 C70 gate analysis: recomputes the rates, paired deltas, dump/pass
counts, text/determinism differences, perplexity and guards from the raw
fetched logs. No git/model access; read-only over run_logs/gaudi/device/h1453/."""
import glob
import math
import os
import re
import statistics
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else "run_logs/gaudi/device/h1453"
REV = sys.argv[2] if len(sys.argv) > 2 else "3a1746125c"

def read(p):
    return open(p, encoding="utf-8", errors="replace").read()

def num_bench(text, test):
    best = None
    for line in text.splitlines():
        if re.match(r"^\|\s*[a-z].*\|", line) and re.search(r"\|\s*" + re.escape(test) + r"\s*\|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            # the t/s cell is the second to last (lm may add a trailing empty)
            for c in reversed(cells):
                m = re.match(r"^([0-9]+\.[0-9]+)", c)
                if m:
                    best = float(m.group(1))
                    break
            if best is not None:
                break
    return best

def knob(text, name):
    m = re.search(re.escape(name) + r"=([^ \n]+)", text)
    return m.group(1) if m else "(unset)"

def l10_hits(text):
    m = re.findall(r"L10 pass cache FINAL: (\d+) hits", text)
    return int(m[-1]) if m else None

def faults(text):
    pat = r"tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault|Compute error|host map failed|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort"
    return len(re.findall(pat, text))

def kernels_loaded(text):
    sm = len(re.findall(r"ggml-gaudi: kernel ggml_softmax_f32_router:", text))
    ar = len(re.findall(r"ggml-gaudi: kernel ggml_argsort_f32_router:", text))
    return sm, ar

def welch_ci(a, b):
    # 95% CI of mean(a)-mean(b), Welch
    na, nb = len(a), len(b)
    ma, mb = statistics.mean(a), statistics.mean(b)
    va = statistics.variance(a) if na > 1 else 0.0
    vb = statistics.variance(b) if nb > 1 else 0.0
    se = math.sqrt(va / na + vb / nb) if na and nb else 0.0
    d = ma - mb
    return d, d - 1.96 * se, d + 1.96 * se

def f8_section():
    print("== F8 A/B (tg128 / pp512), aligned full-F8, 8 interleaved rounds ==")
    vals = {"on": {"tg": {}, "pp": {}}, "off": {"tg": {}, "pp": {}}}
    meta = []
    for arm in ("on", "off"):
        for r in range(1, 9):
            p = os.path.join(BASE, f"h1453_c70_f8_{arm}r{r}.{REV}.log")
            if not os.path.isfile(p):
                print(f"  MISSING {p}")
                continue
            t = read(p)
            tg = num_bench(t, "tg128")
            pp = num_bench(t, "pp512")
            vals[arm]["tg"][r] = tg
            vals[arm]["pp"][r] = pp
            meta.append((arm, r, tg, pp, faults(t), l10_hits(t), kernels_loaded(t),
                         knob(t, "GGML_GAUDI_ROUTER_SOFTMAX"), knob(t, "GGML_GAUDI_ROUTER_ARGSORT"),
                         "PASS" if re.search(r"gate: PASS", t) else "FAIL"))
    for arm in ("on", "off"):
        for r in range(1, 9):
            row = [m for m in meta if m[0] == arm and m[1] == r]
            if row:
                m = row[0]
                print(f"  {arm:3s} r{r}: tg128={m[2]} pp512={m[3]} faults={m[4]} L10_hits={m[5]} "
                      f"loads(sm,ar)={m[6]} knobs=({m[7]},{m[8]}) gate={m[9]}")
    for arm in ("on", "off"):
        tg = [v for v in vals[arm]["tg"].values() if v is not None]
        pp = [v for v in vals[arm]["pp"].values() if v is not None]
        if tg:
            print(f"  {arm:3s} tg128: n={len(tg)} mean={statistics.mean(tg):.4f} min={min(tg):.2f} max={max(tg):.2f} "
                  f"median={statistics.median(tg):.4f} sd={(statistics.stdev(tg) if len(tg)>1 else 0):.4f}")
        if pp:
            print(f"  {arm:3s} pp512: n={len(pp)} mean={statistics.mean(pp):.3f} min={min(pp):.2f} max={max(pp):.2f}")
    tg_on = [vals["on"]["tg"][r] for r in range(1, 9) if r in vals["on"]["tg"] and vals["on"]["tg"][r]]
    tg_off = [vals["off"]["tg"][r] for r in range(1, 9) if r in vals["off"]["tg"] and vals["off"]["tg"][r]]
    if tg_on and tg_off:
        d, lo, hi = welch_ci(tg_on, tg_off)
        moff = statistics.mean(tg_off)
        print(f"  tg128 mean on={statistics.mean(tg_on):.4f} off={moff:.4f} delta={d:+.4f} ({100*d/moff:+.3f} %) "
              f"Welch95% CI [{100*lo/moff:+.3f} %, {100*hi/moff:+.3f} %]")
        paired = [(r, vals["on"]["tg"][r] - vals["off"]["tg"][r])
                  for r in range(1, 9) if r in vals["on"]["tg"] and r in vals["off"]["tg"]
                  and vals["on"]["tg"][r] and vals["off"]["tg"][r]]
        print("  paired (round, on-off t/s): " + ", ".join(f"r{r}:{d:+.3f}" for r, d in paired)
              + f" | positive {sum(1 for _, d in paired if d > 0)}/{len(paired)}")
        no_overlap = min(tg_on) > max(tg_off)
        print(f"  no-overlap clause: slowest on ({min(tg_on):.2f}) > fastest off ({max(tg_off):.2f}) -> {no_overlap}")
        # high-mode rounds: ~2% above the arm's own median
        for arm, arr in (("on", tg_on), ("off", tg_off)):
            med = statistics.median(arr)
            hi_r = [r for r in range(1, 9) if r in vals[arm]["tg"] and vals[arm]["tg"][r]
                    and vals[arm]["tg"][r] > med * 1.01]
            print(f"  {arm} rounds >1 % above arm median ({med:.3f}): {hi_r}")
    for arm in ("on", "off"):
        pp = [v for v in vals[arm]["pp"].values() if v is not None]
        if pp:
            print(f"  {arm:3s} pp512 mean={statistics.mean(pp):.3f}")
    pp_on = [vals["on"]["pp"][r] for r in range(1, 9) if r in vals["on"]["pp"] and vals["on"]["pp"][r]]
    pp_off = [vals["off"]["pp"][r] for r in range(1, 9) if r in vals["off"]["pp"] and vals["off"]["pp"][r]]
    if pp_on and pp_off:
        print(f"  pp512 delta: {100*(statistics.mean(pp_on)-statistics.mean(pp_off))/statistics.mean(pp_off):+.3f} %")
    print(f"  faults total: {sum(m[4] for m in meta)}; L10 hits > 0 in every arm: "
          f"{all(m[5] is not None and m[5] > 0 for m in meta)}")

def sd_section():
    print("== scheduler dumps (GGML_SCHED_DEBUG=2, -p 0 -n 4 -r 1) ==")
    for arm in ("off", "on"):
        p = os.path.join(BASE, f"h1453_c70_sd_{arm}.{REV}.log")
        if not os.path.isfile(p):
            print(f"  MISSING {p}")
            continue
        t = read(p)
        print(f"  --- {arm} ---")
        for pat in (r"sched_debug:.*", r"router_ops:.*", r"per_token_flush_sd:.*", r"census:.*", r"L10:.*"):
            m = re.findall(pat, t)
            if m:
                print("   ", m[-1][:220])
        print(f"    faults={faults(t)} gate={'PASS' if 'gate: PASS' in t else 'FAIL'}")

def text_section():
    print("== text / determinism ==")
    logs = {}
    for arm in ("on", "off"):
        p = os.path.join(BASE, f"h1453_c70_text_{arm}.{REV}.log")
        if os.path.isfile(p):
            t = read(p)
            ids = re.search(r"next_token_ids: n=(\d+) sha=(\S+) ids=(.*)", t)
            resp = re.search(r"stdout_response: bytes=(\d+) sha=(\S+)", t)
            ids_list = ids.group(3).strip().split() if ids else []
            logs[arm] = (t, ids, resp, ids_list)
            print(f"  text {arm}: ids_n={ids.group(1) if ids else '?'} ids_sha={ids.group(2) if ids else '?'} "
                  f"resp_bytes={resp.group(1) if resp else '?'} resp_sha={resp.group(2) if resp else '?'} "
                  f"faults={faults(t)}")
    if "on" in logs and "off" in logs:
        a, b = logs["on"][3], logs["off"][3]
        eq = sum(1 for x, y in zip(a, b) if x == y)
        first = next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        print(f"  text compare: {eq}/{min(len(a),len(b))} ids equal; first difference at token {first}")
        print(f"  on  ids: {' '.join(a[:64])}")
        print(f"  off ids: {' '.join(b[:64])}")
    shas_i, shas_r = [], []
    for r in range(1, 9):
        p = os.path.join(BASE, f"h1453_c70_det_onr{r}.{REV}.log")
        if not os.path.isfile(p):
            continue
        t = read(p)
        ids = re.search(r"next_token_ids: n=(\d+) sha=(\S+)", t)
        resp = re.search(r"stdout_response: bytes=(\d+) sha=(\S+)", t)
        shas_i.append(ids.group(2) if ids else "?")
        shas_r.append(resp.group(2) if resp else "?")
        print(f"  det on r{r}: ids_sha={ids.group(2) if ids else '?'} resp_sha={resp.group(2) if resp else '?'}")
    if shas_i:
        print(f"  determinism: unique ids_shas={len(set(shas_i))} unique resp_shas={len(set(shas_r))} -> "
              f"{'PASS' if len(set(shas_i))==1 and len(set(shas_r))==1 else 'FAIL'}")

def ppl_section():
    print("== perplexity (llama-perplexity -c 64 -b 1 --chunks 16, h1363 corpus) ==")
    vals = {}
    for arm in ("off", "on"):
        p = os.path.join(BASE, f"h1453_c70_ppl_{arm}.{REV}.log")
        if not os.path.isfile(p):
            print(f"  MISSING {p}")
            continue
        t = read(p)
        m = re.findall(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", t)
        ch = re.findall(r"\[(\d+)\]([0-9.]+)", t)
        print(f"  ppl {arm}: Final={m[-1] if m else '?'} faults={faults(t)} L10_hits={l10_hits(t)} "
              f"loads={kernels_loaded(t)} knobs=({knob(t,'GGML_GAUDI_ROUTER_SOFTMAX')},{knob(t,'GGML_GAUDI_ROUTER_ARGSORT')})")
        if m:
            vals[arm] = (float(m[-1][0]), [float(v) for _, v in ch])
    if "on" in vals and "off" in vals:
        pon, pon_sd = vals["on"][0], vals["off"][0]
        print(f"  PPL delta: on={pon} off={pon_sd} -> {100*(pon-pon_sd)/pon_sd:+.3f} % (bar <= +0.5 %)")
        con, coff = vals["on"][1], vals["off"][1]
        if con and coff and len(con) == len(coff):
            diffs = [a - b for a, b in zip(con, coff)]
            mean = statistics.mean(diffs)
            sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
            tstat = mean / (sd / math.sqrt(len(diffs))) if sd else 0.0
            print(f"  per-chunk paired: mean {mean:+.4f} sd {sd:.4f} t={tstat:+.2f} higher in "
                  f"{sum(1 for d in diffs if d > 0)}/{len(diffs)} chunks")
            print(f"  on  chunks: {' '.join(f'{v:.4f}' for v in con)}")
            print(f"  off chunks: {' '.join(f'{v:.4f}' for v in coff)}")

def guard_section():
    print("== guards ==")
    for kind, tg in (("q4", "tg256"), ("b27", "tg256"), ("b1", "tg16")):
        vals = {"on": [], "off": []}
        for arm in ("on", "off"):
            for r in (1, 2):
                p = os.path.join(BASE, f"h1453_c70_{kind}_{arm}r{r}.{REV}.log")
                if not os.path.isfile(p):
                    continue
                t = read(p)
                v = num_bench(t, tg)
                pp = num_bench(t, "pp512" if kind != "b1" else "pp32")
                if v:
                    vals[arm].append(v)
                print(f"  {kind} {arm} r{r}: {tg}={v} pp={'pp512' if kind != 'b1' else 'pp32'}={pp} "
                      f"loads={kernels_loaded(t)} faults={faults(t)} L10_hits={l10_hits(t)}")
                if kind == "b27":
                    m = re.search(r"mem: (.*)", t)
                    if m:
                        print(f"      {m.group(1)[:160]}")
        if vals["on"] and vals["off"]:
            mon, moff = statistics.mean(vals["on"]), statistics.mean(vals["off"])
            print(f"  {kind} {tg} mean on={mon:.4f} off={moff:.4f} delta={100*(mon-moff)/moff:+.3f} %")

if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    if which in ("all", "f8"):
        f8_section()
    if which in ("all", "sd"):
        sd_section()
    if which in ("all", "text"):
        text_section()
    if which in ("all", "ppl"):
        ppl_section()
    if which in ("all", "guards"):
        guard_section()
