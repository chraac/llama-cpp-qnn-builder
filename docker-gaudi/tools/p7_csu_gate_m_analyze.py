"""Gate M analyzer for GGML_GAUDI_CONV_FUSED (wall bar >=3% mean & >=3/4 pairs; CPU-truth bar)."""
import argparse
import json
import math
import re
from pathlib import Path

NUM = r"([-+]?(?:[0-9.]+|nan|inf)|-nan)"
BENCH = re.compile(r"^BENCH pair=(\d+) which=(off|fused) ok=(\d) tg=([0-9.]+)", re.M)
PPL16 = re.compile(r"^PPL16 name=(\w+) ok=(\d) rc=\d+ fin=([0-9.]+)", re.M)
KL = re.compile(r"^KL name=(\w+) ok=(\d) rc=\d+", re.M)
CUM = re.compile(r"\[(\d+)\]([0-9]+\.[0-9]+),")
FINAL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)")


def fnum(s):
    v = float(s.replace("−", "-"))
    return v if math.isfinite(v) else None


def pm(t, label):
    m = re.search(re.escape(label) + r"\s*:\s*" + NUM + r"\s*±\s*" + NUM, t)
    return (fnum(m.group(1)), fnum(m.group(2))) if m else (None, None)


def cum16(t):
    ms = [(int(a), float(b)) for a, b in CUM.findall(t)][-16:]
    return [v for _, v in ms] if [i for i, _ in ms] == list(range(1, 17)) else []


def decum(cum):
    out, prev = [], 0.0
    for i, c in enumerate(cum, 1):
        s = i * 255 * math.log(c)
        out.append(round((s - prev) / 255.0, 5))
        prev = s
    return out


def compute(ssum, logs):
    harness = "gate: HARNESS_OK" in ssum
    b = {}
    for p, w, ok, tg in BENCH.findall(ssum):
        b.setdefault(int(p), {})[w] = (float(tg), ok == "1")
    offs, fused, lifts = [], [], []
    for p in range(1, 5):
        if set(b.get(p, {}).keys()) != {"off", "fused"} or not (b[p]["off"][1] and b[p]["fused"][1]):
            harness = False
            continue
        o, f = b[p]["off"][0], b[p]["fused"][0]
        offs.append(o); fused.append(f); lifts.append((f / o - 1.0) * 100.0)
    for name, kind in (("off16", "PPL16"), ("fused16", "PPL16"), ("off_cpu", "KL"), ("fused_cpu", "KL")):
        pat = PPL16 if kind == "PPL16" else KL
        m = pat.findall(ssum)
        if not any(x[0] == name and x[1] == "1" for x in m):
            harness = False
    mo = sum(offs) / len(offs) if offs else 0.0
    mf = sum(fused) / len(fused) if fused else 0.0
    wall_lift = (mf / mo - 1.0) * 100.0 if mo else 0.0
    pos = sum(1 for x in lifts if x > 0)
    wall_ok = harness and wall_lift >= 3.0 and pos >= 3

    L_off = pm(logs["off_cpu"], "Mean ln(PPL(Q)/PPL(base))")[0]
    L_f = pm(logs["fused_cpu"], "Mean ln(PPL(Q)/PPL(base))")[0]
    K_off = pm(logs["off_cpu"], "Mean    KLD")[0]
    K_f = pm(logs["fused_cpu"], "Mean    KLD")[0]
    kld_ratio = (K_f / K_off) if (K_f is not None and K_off not in (None, 0.0)) else None
    c_kld = (kld_ratio is not None and kld_ratio <= 1.5)
    c_nll = (L_off is not None and L_f is not None and L_f <= L_off + 0.01)
    q_ok = harness and c_kld and c_nll

    off_c, f_c = cum16(logs["off16"]), cum16(logs["fused16"])
    ratio16 = None
    if len(off_c) == 16 and len(f_c) == 16 and off_c[-1] > 0:
        ratio16 = ((f_c[-1] / off_c[-1]) - 1.0) * 100.0

    verdict = "BOTH_BARS_PASS" if (wall_ok and q_ok) else ("GATES_MIXED_OR_FAIL" if harness else "HARNESS_FAIL")
    return {
        "verdict": verdict, "harness_ok": harness, "wall_ok": wall_ok, "q_ok": q_ok,
        "wall_off_mean": mo, "wall_fused_mean": mf, "wall_lift_pct": wall_lift, "wall_pair_lifts_pct": lifts, "wall_pos_pairs": pos,
        "L_off": L_off, "L_fused": L_f, "K_off": K_off, "K_fused": K_f, "kld_ratio_f_over_off": kld_ratio,
        "kld_bar_1p5_pass": c_kld, "nll_bar_pass": c_nll,
        "off_same_top_p": pm(logs["off_cpu"], "Same top p"), "fused_same_top_p": pm(logs["fused_cpu"], "Same top p"),
        "ppl16_off_fin": float(FINAL.findall(logs["off16"])[-1]) if FINAL.findall(logs["off16"]) else None,
        "ppl16_fused_fin": float(FINAL.findall(logs["fused16"])[-1]) if FINAL.findall(logs["fused16"]) else None,
        "ppl16_cum_delta_pct": ratio16, "off16_cum": off_c, "fused16_cum": f_c,
        "off16_dnll": [round(a - b, 5) for a, b in zip(decum(f_c), decum(off_c))] if len(off_c) == len(f_c) == 16 else [],
    }


def selftest():
    ssum = "gate: HARNESS_OK\n"
    for p, o, f in [(1, 24, 25.2), (2, 24, 25.0), (3, 24, 25.1), (4, 24, 24.5)]:
        ssum += f"BENCH pair={p} which=off ok=1 tg={o:.2f}\nBENCH pair={p} which=fused ok=1 tg={f:.2f}\n"
    for nm in ("off16", "fused16"):
        ssum += f"PPL16 name={nm} ok=1 rc=0 fin=5.5\n"
    for nm in ("off_cpu", "fused_cpu"):
        ssum += f"KL name={nm} ok=1 rc=0\n"
    t = lambda r: f"Mean ln(PPL(Q)/PPL(base)) : {r} ± 0.001\nMean    KLD: {0.0025*r/0.0025:.5f} ± 0.0001\nSame top p: 99.0 ± 0.1 %\n"
    t_off = "Mean ln(PPL(Q)/PPL(base)) : -0.003 ± 0.001\nMean    KLD: 0.00250 ± 0.0001\nSame top p: 99.9 ± 0.1 %\n"
    t_f = "Mean ln(PPL(Q)/PPL(base)) : 0.002 ± 0.001\nMean    KLD: 0.00300 ± 0.0001\nSame top p: 99.8 ± 0.1 %\n"
    logs = {"off_cpu": t_off, "fused_cpu": t_f, "off16": " ".join(f"[{i}]5.0," for i in range(1, 17)) + " Final estimate: PPL = 5.0 +/- 0.1",
            "fused16": " ".join(f"[{i}]5.01," for i in range(1, 17)) + " Final estimate: PPL = 5.01 +/- 0.1"}
    r = compute(ssum, logs)
    assert r["verdict"] == "BOTH_BARS_PASS", r
    logs["fused_cpu"] = t_f.replace("0.00300", "0.0200").replace("0.002", "0.05")
    r2 = compute(ssum, logs)
    assert r2["verdict"] == "GATES_MIXED_OR_FAIL" and r2["wall_ok"] and not r2["q_ok"], r2
    print("SELFTEST PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    raw = Path(a.raw)
    logs = {k: (raw / f"{('ppl_' + k) if k in ('off16','fused16') else ('kl_' + k)}.log").read_text(encoding="utf-8", errors="replace")
            for k in ("off16", "fused16", "off_cpu", "fused_cpu")}
    res = compute((raw / "summary.txt").read_text(encoding="utf-8", errors="replace"), logs)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_csu_gate_m.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["harness_ok"] else 1)
