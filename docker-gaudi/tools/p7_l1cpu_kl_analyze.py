"""Analyzer for L1 silicon-rounding gate (off vs CPU, on vs CPU KL, pre-registered criteria)."""
import argparse
import json
import math
import re
from pathlib import Path

NUM = r"([-+]?(?:[0-9.]+|nan|inf)|-nan)"
CUM = re.compile(r"\[(\d+)\]([0-9]+\.[0-9]+),")
FINAL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
ROW = re.compile(r"(?:^|\n|\s)(\d{1,2})\s+([-0-9.]+)\s*±\s*([-0-9.]+)\s+(-?(?:[0-9.]+|nan))\s*±\s*(-?(?:[0-9.]+|nan))")


def fnum(s):
    v = float(s.replace("−", "-"))
    return v if math.isfinite(v) else None


def pm(t, label):
    m = re.search(re.escape(label) + r"\s*:\s*" + NUM + r"\s*±\s*" + NUM, t)
    return (fnum(m.group(1)), fnum(m.group(2))) if m else (None, None)


def compute(ssum, off_t, on_t, cpu_t):
    harness = "gate: HARNESS_OK" in ssum and len(re.findall(r"^ARM .* ok=1 ", ssum, re.M)) == 2
    lo, _ = pm(off_t, "Mean ln(PPL(Q)/PPL(base))")
    ln_, _ = pm(on_t, "Mean ln(PPL(Q)/PPL(base))")
    ko, _ = pm(off_t, "Mean    KLD")
    kn, _ = pm(on_t, "Mean    KLD")
    kld_ratio = (kn / ko) if (kn is not None and ko not in (None, 0.0)) else None
    c1 = (kld_ratio is not None and kld_ratio <= 1.5)
    c2 = (lo is not None and ln_ is not None and ln_ <= lo + 0.01)
    cpu_fin = float(FINAL.findall(cpu_t)[-1][0]) if FINAL.findall(cpu_t) else None
    # guard: finite positive L_off baseline sanity if K_off==0 handled explicitly via kld_ratio None
    land = harness and c1 and c2 and (kld_ratio is not None)
    return {
        "harness_ok": harness,
        "L_off_vs_cpu": lo, "L_on_vs_cpu": ln_,
        "K_off_vs_cpu": ko, "K_on_vs_cpu": kn, "kld_ratio_on_over_off": kld_ratio,
        "criterion1_kld_le_1p5x": c1, "criterion2_nll_not_worse_by_gt_0p01": c2,
        "off_same_top_p_vs_cpu": pm(off_t, "Same top p")[0], "on_same_top_p_vs_cpu": pm(on_t, "Same top p")[0],
        "cpu_ppl_8": cpu_fin,
        "off_ppl_8_geom": pm(off_t, "Mean PPL(Q)")[0], "on_ppl_8_geom": pm(on_t, "Mean PPL(Q)")[0],
        "cpu_cum_ppl": [v for _, v in [(int(a), float(b)) for a, b in CUM.findall(cpu_t)][-8:]] if len(CUM.findall(cpu_t)) >= 8 else [],
        "off_q_cum_8": [float(m.group(2)) for m in ROW.finditer(off_t) if 1 <= int(m.group(1)) <= 8][-8:],
        "on_q_cum_8": [float(m.group(2)) for m in ROW.finditer(on_t) if 1 <= int(m.group(1)) <= 8][-8:],
        "verdict": "LAND_OK" if land else ("DO_NOT_LAND" if harness else "HARNESS_FAIL"),
    }


def selftest():
    ssum = "gate: HARNESS_OK\nARM a ok=1 \nARM b ok=1 \n"
    base = "Mean ln(PPL(Q)/PPL(base))     : %s ± %s\nMean    KLD:   %s ±   0.001\nSame top p:  97.0 ± 0.1 %%\nMean PPL(Q) : 5.8 ± 0.2\n"
    cpu = "Final estimate: PPL = 5.9000 +/- 0.4\n"
    # both near CPU -> LAND_OK
    r = compute(ssum, base % ("0.010", "0.002", "0.050"), base % ("0.012", "0.002", "0.060"), cpu)
    assert r["verdict"] == "LAND_OK", r
    # on much worse vs CPU -> DO_NOT_LAND
    r2 = compute(ssum, base % ("0.010", "0.002", "0.050"), base % ("0.062", "0.008", "0.400"), cpu)
    assert r2["verdict"] == "DO_NOT_LAND" and not r2["criterion1_kld_le_1p5x"] and not r2["criterion2_nll_not_worse_by_gt_0p01"], r2
    # boundary of C2: L_on == L_off + 0.01 passes, +0.0101 fails
    r3 = compute(ssum, base % ("0.010", "0.002", "0.050"), base % ("0.020", "0.002", "0.050"), cpu)
    assert r3["verdict"] == "LAND_OK"
    r4 = compute(ssum, base % ("0.010", "0.002", "0.050"), base % ("0.0202", "0.002", "0.050"), cpu)
    assert r4["verdict"] == "DO_NOT_LAND" and r4["criterion1_kld_le_1p5x"]
    print("SELFTEST PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw")
    ap.add_argument("--cpu-log")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    raw, out = Path(a.raw), Path(a.out)
    res = compute(
        (raw / "summary.txt").read_text(encoding="utf-8", errors="replace"),
        (raw / "full_off_cpu.log").read_text(encoding="utf-8", errors="replace"),
        (raw / "full_both_cpu.log").read_text(encoding="utf-8", errors="replace"),
        Path(a.cpu_log).read_text(encoding="utf-8", errors="replace"),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_l1cpu.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("verdict", "harness_ok", "L_off_vs_cpu", "L_on_vs_cpu", "K_off_vs_cpu", "K_on_vs_cpu", "kld_ratio_on_over_off", "cpu_ppl_8", "off_ppl_8_geom", "on_ppl_8_geom", "criterion1_kld_le_1p5x", "criterion2_nll_not_worse_by_gt_0p01")}, indent=2))
    return 0  # DO_NOT_LAND is a valid experimental outcome, not a script failure


if __name__ == "__main__":
    raise SystemExit(main())
