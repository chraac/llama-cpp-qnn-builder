"""Analyzer for CONV_SILU-only interleaved tg256 A/B (4 pairs)."""
import argparse
import json
import re
import statistics
from pathlib import Path

ROW = re.compile(r"^ARM pair=(\d+) which=(off|silu) ok=(\d) tg=([0-9.]+) ", re.M)


def compute(ssum):
    harness = "gate: HARNESS_OK" in ssum and len(ROW.findall(ssum)) == 8
    pairs = {}
    for p, w, ok, tg in ROW.findall(ssum):
        if ok != "1":
            harness = False
        pairs.setdefault(int(p), {})[w] = float(tg)
    offs, sils, lifts = [], [], []
    for p in sorted(pairs):
        if set(pairs[p]) != {"off", "silu"}:
            harness = False
            continue
        o, s = pairs[p]["off"], pairs[p]["silu"]
        offs.append(o); sils.append(s); lifts.append((s / o - 1.0) * 100.0)
    mo = sum(offs) / len(offs) if offs else 0.0
    ms = sum(sils) / len(sils) if sils else 0.0
    lift_pct = ((ms / mo - 1.0) * 100.0) if mo else 0.0
    flip = harness and lift_pct >= 0.0
    return {
        "harness_ok": harness, "off_means": offs, "silu_means": sils, "pair_lifts_pct": lifts,
        "off_mean_tg": mo, "silu_mean_tg": ms, "mean_lift_pct": lift_pct,
        "median_pair_lift_pct": statistics.median(lifts) if lifts else None,
        "pos_pairs": sum(1 for x in lifts if x > 0), "n_pairs": len(lifts),
        "verdict": "FLIP_OK" if flip else ("DO_NOT_FLIP" if harness else "HARNESS_FAIL"),
    }


def selftest():
    s = "gate: HARNESS_OK\n"
    for p, (o, si) in enumerate([(24.0, 24.05), (24.1, 24.08), (23.95, 24.02), (24.05, 24.1)], 1):
        s += f"ARM pair={p} which=off ok=1 tg={o:.4f} rc=0\nARM pair={p} which=silu ok=1 tg={si:.4f} rc=0\n"
    r = compute(s)
    assert r["verdict"] == "FLIP_OK" and r["mean_lift_pct"] > 0, r
    s2 = "gate: HARNESS_OK\n" + "".join(f"ARM pair={k} which=off ok=1 tg=24.0 rc=0\nARM pair={k} which=silu ok=1 tg=23.9 rc=0\n" for k in range(1, 5))
    r2 = compute(s2)
    assert r2["verdict"] == "DO_NOT_FLIP", r2
    print("SELFTEST PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    res = compute(Path(a.summary).read_text(encoding="utf-8", errors="replace"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "verdict_silu_only.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    raise SystemExit(0)  # DO_NOT_FLIP is a valid outcome, exit 0 after card release
