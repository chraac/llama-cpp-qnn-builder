"""Verdict for post-land flagless verification of GGML_GAUDI_CONV_FUSED default ON.

Pre-registered bars (before landing card window):
- harness: summary `gate: HARNESS_OK` (15/15 lines ok=1).
- wall: mean tg256 of `fl` (unset) over `off0` (=0) >= +3.0 % AND >= 3/4 pairs positive.
- empty value: `fl_empty` tg256 >= mean `off0` tg256.
- quality vs pure CPU: KLD(fl||CPU) <= 1.5 * KLD(off0||CPU) and L_fl <= L_off0 + 0.01.
- topology: PPL splits on `=0` opt-out == 514 and flagless `fl` splits < 514.
"""
import json
import math
import re
import sys
from pathlib import Path


def analyze(raw: Path) -> dict:
    s = (raw / "summary.txt").read_text(encoding="utf-8", errors="replace")
    harness_ok = "gate: HARNESS_OK" in s and "ok_lines=15/15" in s

    def tg(name):
        m = re.search(rf"^TG_{name}=([0-9.]+)\s*$", s, re.M)
        return float(m.group(1)) if m else None

    fl = [tg(f"fl{i}") for i in range(1, 5)]
    off = [tg(f"off0{i}") for i in range(1, 5)]
    fl_e = tg("fl_empty")
    wall_valid = all(v is not None and v > 0 for v in fl + off) and fl_e is not None
    if wall_valid:
        m_fl, m_off = sum(fl) / 4.0, sum(off) / 4.0
        lift = (m_fl / m_off - 1.0) * 100.0
        pair_lifts = [(a / b - 1.0) * 100.0 for a, b in zip(fl, off)]
        pos = sum(1 for x in pair_lifts if x > 0)
        wall_ok = lift >= 3.0 and pos >= 3
        empty_ok = fl_e >= m_off
    else:
        m_fl = m_off = lift = None
        pair_lifts, pos = [], 0
        wall_ok = empty_ok = False

    def kl_stats(name):
        t = (raw / name).read_text(encoding="utf-8", errors="replace") if (raw / name).exists() else ""
        mk = re.search(r"Mean\s+KLD:\s+([-0-9.]+)", t)
        ml = re.search(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s+([-0-9.]+)", t)
        return (float(mk.group(1)) if mk else None, float(ml.group(1)) if ml else None)

    k_fl, l_fl = kl_stats("kl_fl.log")
    k_off, l_off = kl_stats("kl_off0.log")
    q_vals_ok = all(v is not None and math.isfinite(v) for v in (k_fl, l_fl, k_off, l_off))
    k_ratio = (k_fl / k_off) if (q_vals_ok and k_off > 0) else None
    q_ok = bool(q_vals_ok and k_off > 0 and k_ratio <= 1.5 and l_fl <= l_off + 0.01)

    mfl = re.search(r"^PPL_fl16=.* splits=\d+/(\d+)\s*$", s, re.M)
    moff = re.search(r"^PPL_off16=.* splits=\d+/(\d+)\s*$", s, re.M)
    sp_fl = int(mfl.group(1)) if mfl else None
    sp_off = int(moff.group(1)) if moff else None
    split_ok = (sp_off == 514 and sp_fl is not None and sp_fl < sp_off)

    land_ok = bool(harness_ok and wall_ok and empty_ok and q_ok and split_ok)
    return {
        "verdict": "LAND_VERIFIED" if land_ok else "GATE_FAIL",
        "harness_ok": harness_ok,
        "wall_ok": wall_ok,
        "empty_ok": empty_ok,
        "q_ok": q_ok,
        "split_ok": split_ok,
        "wall_fl_mean": m_fl,
        "wall_off0_mean": m_off,
        "wall_lift_pct": lift,
        "wall_pair_lifts_pct": pair_lifts,
        "wall_pos_pairs": pos,
        "fl_empty_tg": fl_e,
        "K_fl": k_fl, "L_fl": l_fl, "K_off0": k_off, "L_off0": l_off,
        "kld_ratio_fl_over_off0": k_ratio,
        "ppl_splits_fl": sp_fl, "ppl_splits_off0": sp_off,
    }


def selftest() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        lines = ["gate: HARNESS_OK", "ok_lines=15/15",
                 "TG_fl1=25.78", "TG_off01=24.55", "TG_fl2=25.76", "TG_off02=24.53",
                 "TG_fl3=25.77", "TG_off03=24.78", "TG_fl4=25.84", "TG_off04=24.55",
                 "TG_fl_empty=25.80",
                 "PPL_fl16=x PPL = 5.8943 splits=4106/322",
                 "PPL_off16=x PPL = 5.8927 splits=4106/514"]
        (p / "summary.txt").write_text("\n".join(lines) + "\n")
        (p / "kl_fl.log").write_text("Mean ln(PPL(Q)/PPL(base)) :  -0.003391 ± x\nMean    KLD:   0.002492 ± x\n")
        (p / "kl_off0.log").write_text("Mean ln(PPL(Q)/PPL(base)) :  -0.003813 ± x\nMean    KLD:   0.002508 ± x\n")
        r = analyze(p)
        assert r["verdict"] == "LAND_VERIFIED" and r["wall_ok"] and r["q_ok"] and r["split_ok"], r
        s = lines[:]
        s[0] = "gate: HARNESS_FAIL"
        (p / "summary.txt").write_text("\n".join(s) + "\n")
        assert analyze(p)["verdict"] == "GATE_FAIL"
    print("SELFTEST PASS")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    raw = Path(sys.argv[sys.argv.index("--raw") + 1]) if "--raw" in sys.argv else Path("run_logs/gaudi/device/p7_convland/raw")
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else raw.parent
    r = analyze(raw)
    (out / "verdict_convland.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(r, indent=2))
    # exit 0 if harness itself ran cleanly; GATE_FAIL verdict is a valid measured outcome
    sys.exit(0 if r["harness_ok"] else 1)
