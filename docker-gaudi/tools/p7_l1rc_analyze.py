"""L1 PPL root-cause analyzer: paired KL stats, cumulative PPL series, off/off_end determinism, selftest."""
import argparse
import json
import math
import re
import tempfile
from pathlib import Path

CUM = re.compile(r"\[(\d+)\]([0-9]+\.[0-9]+),")
FINAL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")


NUM_RE = r"([-+]?(?:[0-9.]+|nan|inf)|-nan)"


def num(s):
    v = float(s.replace("−", "-"))
    return v if math.isfinite(v) else None


def parse_cum(t):
    ms = [(int(a), float(b)) for a, b in CUM.findall(t)]
    if not ms:
        return []
    last = ms[-1][0]
    seq = []
    want = last
    for idx, val in reversed(ms):
        if idx == want:
            seq.append(val)
            want -= 1
            if want == 0:
                break
    seq.reverse()
    return seq if seq and seq[0] is not None and len(seq) == last else []


def kv_pm(t, label):
    m = re.search(re.escape(label) + r"\s*:\s*" + NUM_RE + r"\s*±\s*" + NUM_RE, t)
    return (num(m.group(1)), num(m.group(2))) if m else None


def kv_plain(t, label):
    m = re.search(re.escape(label) + r"\s*:\s*" + NUM_RE, t)
    return num(m.group(1)) if m else None


def parse_arm(t, kind):
    fin = FINAL.findall(t)
    out = {
        "final_ppl": float(fin[-1][0]) if fin else None,
        "final_pm": float(fin[-1][1]) if fin else None,
        "cum_ppl": parse_cum(t),
    }
    if kind == "kl":
        out["ppl_q"] = kv_pm(t, "Mean PPL(Q)")
        out["ppl_base"] = kv_pm(t, "Mean PPL(base)")
        out["ratio"] = kv_pm(t, "Mean PPL(Q)/PPL(base)")
        out["kld_mean"] = kv_pm(t, "Mean    KLD")
        out["kld_max"] = kv_plain(t, "Maximum KLD")
        out["kld_p999"] = kv_plain(t, "99.9%   KLD")
        out["same_top_p"] = kv_pm(t, "Same top p")
        # per-chunk paired log-ratio column: chunk rows have 5 x value ± err blocks; extract log-ratio (2nd block)
        per = []
        for m in re.finditer(r"(?:^|\n|\s)(\d{1,2})\s+([-0-9.]+)\s*±\s*([-0-9.]+)\s+(-?(?:[0-9.]+|nan))\s*±\s*(-?(?:[0-9.]+|nan))\s+([-0-9.]+)\s*±\s*([-0-9.]+)", t):
            per.append((int(m.group(1)), num(m.group(4)), num(m.group(5))))
        out["per_chunk_lnratio"] = per[-16:] if len(per) >= 16 else per
    return out


def analyze(raw, out_dir):
    raw, out_dir = Path(raw), Path(out_dir)
    ssum = (raw / "summary.txt").read_text(encoding="utf-8", errors="replace")
    harness = "gate: HARNESS_OK" in ssum and len(re.findall(r"^ARM .* ok=1 ", ssum, re.M)) == 5
    res = {"harness_ok": harness, "arms": {}}
    kinds = {"off16": "base", "off_end": "ppl", "up": "kl", "silu": "kl", "both": "kl"}
    for name, kind in kinds.items():
        f = raw / f"full_{name}.log"
        t = f.read_text(encoding="utf-8", errors="replace") if f.is_file() else ""
        res["arms"][name] = parse_arm(t, kind)
    off = res["arms"]["off16"]
    offe = res["arms"]["off_end"]
    det_pct = ((offe["final_ppl"] - off["final_ppl"]) / off["final_ppl"] * 100.0) if (off["final_ppl"] and offe["final_ppl"]) else None
    res["off_end_diff_pct"] = det_pct
    n_off = len(off["cum_ppl"])
    res["off_first4_cum_ppl"] = off["cum_ppl"][3] if n_off >= 4 else None
    for arm in ("up", "silu", "both"):
        a = res["arms"][arm]
        r = a.get("ratio")
        res[f"{arm}_ratio_delta_pct"] = ((r[0] - 1.0) * 100.0, (r[1] * 100.0) if r[1] is not None else None) if (r and r[0] is not None) else None
        # per-chunk log-ratio % positive fraction and median
        pcs = [p[1] * 100.0 for p in a.get("per_chunk_lnratio", []) if p[1] is not None]
        res[f"{arm}_per_chunk_lnratio_pct"] = pcs
        res[f"{arm}_chunks_pos"] = sum(1 for x in pcs if x > 0) if pcs else None
        res[f"{arm}_chunks_n"] = len(pcs)
        # deconvolved per-chunk dNLL vs off (first 4 chunks comparison with h1487)
        if n_off and len(a["cum_ppl"]) == n_off:
            off_c = off["cum_ppl"]
            dn = []
            no = na = 0.0
            for i, (co, ca) in enumerate(zip(off_c, a["cum_ppl"]), 1):
                so, sa = i * 255 * math.log(co), i * 255 * math.log(ca)
                dn.append(round((sa - na) / 255.0 - (so - no) / 255.0, 5))
                no, na = so, sa
            res[f"{arm}_per_chunk_dnll"] = dn
    verdict = "HARNESS_OK" if harness else "HARNESS_FAIL"
    res["verdict"] = verdict
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verdict_l1rc.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"verdict={verdict} off16={off['final_ppl']} off_end={offe['final_ppl']} off_end_diff_pct={det_pct} off_first4_cum={res['off_first4_cum_ppl']}")
    for arm in ("up", "silu", "both"):
        a = res["arms"][arm]
        print(f"{arm:5s}: ratio={res[f'{arm}_ratio_delta_pct']} kld_mean={a.get('kld_mean')} kld_max={a.get('kld_max')} same_top_p={a.get('same_top_p')} chunks_pos={res[f'{arm}_chunks_pos']}/{res[f'{arm}_chunks_n']}")
        print(f"      per_chunk_dnll={res.get(f'{arm}_per_chunk_dnll')}")
    return 0 if harness else 1


def selftest():
    with tempfile.TemporaryDirectory() as td:
        raw, out = Path(td) / "raw", Path(td) / "out"
        raw.mkdir()
        (raw / "summary.txt").write_text("gate: HARNESS_OK\n" + "".join(f"ARM arm=x ok=1 rc=0\n" for _ in range(5)), encoding="utf-8")
        base_cum = [6.80, 7.22, 6.03, 5.48] + [5.4 + 0.01 * i for i in range(12)]
        for name in ("off16", "off_end"):
            (raw / f"full_{name}.log").write_text(" ".join(f"[{i+1}]{v:.4f}," for i, v in enumerate(base_cum)) + "\nFinal estimate: PPL = 5.5500 +/- 0.3800\n", encoding="utf-8")
        kl_tail = (
            "Mean PPL(Q)                   :   5.600000 ±   0.400000\n"
            "Mean PPL(base)                :   5.500000 ±   0.400000\n"
            "Mean PPL(Q)/PPL(base)         :   1.018000 ±   0.001000\n"
            "Mean    KLD:   0.000123 ±   0.000010\nMaximum KLD:   0.450000\n99.9%   KLD:   0.020000\n"
            "Same top p:  99.500 ±   0.050 %\n"
            + "".join(f"{i+1:4d}    {5.5:9.4f} ± {0.4:9.4f}     {0.018:10.5f} ± {0.002:10.5f}     {0.0001:10.5f} ± {0.00001:10.5f}    0.5%   99.5%\n" for i in range(16))
        )
        for name in ("up", "silu", "both"):
            (raw / f"full_{name}.log").write_text(" ".join(f"[{i+1}]{v*1.005:.4f}," for i, v in enumerate(base_cum)) + "\nFinal estimate: PPL = 5.5800 +/- 0.3800\n" + kl_tail, encoding="utf-8")
        rc = analyze(raw, out)
        j = json.loads((out / "verdict_l1rc.json").read_text())
        assert rc == 0 and j["verdict"] == "HARNESS_OK"
        assert abs(j["up_ratio_delta_pct"][0] - 1.8) < 1e-6 and abs(j["up_ratio_delta_pct"][1] - 0.1) < 1e-6
        assert j["up_chunks_pos"] == 16 and j["up_chunks_n"] == 16
        assert abs(j["arms"]["up"]["kld_max"] - 0.45) < 1e-9 and abs(j["arms"]["up"]["same_top_p"][0] - 99.5) < 1e-9
        assert len(j["off16_cum"] if "off16_cum" in j else j["arms"]["off16"]["cum_ppl"]) == 16
        # planted HARNESS_FAIL
        (raw / "summary.txt").write_text("gate: HARNESS_FAIL\n", encoding="utf-8")
        assert analyze(raw, out) == 1
    print("SELFTEST PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    raise SystemExit(analyze(a.raw, a.out))
