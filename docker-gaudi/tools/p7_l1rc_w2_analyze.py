"""Window 2 L1 root-cause analyzer: up_rep vs w1 up cumulative, gconv vs off16, per-chunk dNLL."""
import argparse
import json
import math
import re
from pathlib import Path

CUM = re.compile(r"\[(\d+)\]([0-9]+\.[0-9]+),")
FINAL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
ROW = re.compile(r"(?:^|\n|\s)(\d{1,2})\s+([-0-9.]+)\s*±\s*([-0-9.]+)\s+(-?(?:[0-9.]+|nan))\s*±\s*(-?(?:[0-9.]+|nan))")


def cum_ppl(t):
    ms = [(int(a), float(b)) for a, b in CUM.findall(t)][-16:]
    return [v for _, v in ms] if [i for i, _ in ms] == list(range(1, 17)) else []


def decum_nll(cum):
    out, prev = [], 0.0
    for i, c in enumerate(cum, 1):
        s = i * 255 * math.log(c)
        out.append(round((s - prev) / 255.0, 5))
        prev = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--w1-run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw, w1, out = Path(a.raw), Path(a.w1_run), Path(a.out)
    ssum = (raw / "summary.txt").read_text(encoding="utf-8", errors="replace")
    harness = "gate: HARNESS_OK" in ssum and len(re.findall(r"^ARM .* ok=1 ", ssum, re.M)) == 2

    off16 = cum_ppl((w1 / "full_off16.log").read_text(encoding="utf-8", errors="replace"))
    up_w1 = [float(m.group(2)) for m in ROW.finditer((w1 / "full_up.log").read_text(encoding="utf-8", errors="replace")) if 1 <= int(m.group(1)) <= 16][-16:]
    up_rep_t = (raw / "full_up_rep.log").read_text(encoding="utf-8", errors="replace")
    gconv_t = (raw / "full_gconv.log").read_text(encoding="utf-8", errors="replace")
    up_rep = cum_ppl(up_rep_t)
    gconv = cum_ppl(gconv_t)
    fin = lambda t: float(FINAL.findall(t)[-1][0]) if FINAL.findall(t) else None

    diffs = [abs(x - y) for x, y in zip(up_rep, up_w1)] if len(up_rep) == len(up_w1) == 16 else []
    max_diff = max(diffs) if diffs else None
    determinism = ("identical_4dp" if max_diff is not None and max_diff == 0.0 else "differs")

    fo, fu, furep, fg = decum_nll(off16), decum_nll(up_w1), decum_nll(up_rep), decum_nll(gconv)
    res = {
        "harness_ok": harness,
        "off16_final": fin((w1 / "full_off16.log").read_text(encoding="utf-8", errors="replace")),
        "up_w1_final": fin((w1 / "full_up.log").read_text(encoding="utf-8", errors="replace")),
        "up_rep_final": fin(up_rep_t), "gconv_final": fin(gconv_t),
        "up_rep_vs_up_w1_max_abs_cum_ppl_diff": max_diff, "up_rep_determinism": determinism,
        "off16_cum": off16, "up_w1_cum": up_w1, "up_rep_cum": up_rep, "gconv_cum": gconv,
        "dnll_up_w1": [round(b - a, 5) for a, b in zip(fo, fu)],
        "dnll_up_rep": [round(b - a, 5) for a, b in zip(fo, furep)],
        "dnll_gconv": [round(b - a, 5) for a, b in zip(fo, fg)],
    }
    res["verdict"] = "HARNESS_OK" if harness else "HARNESS_FAIL"
    (out / "verdict_l1rc_w2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"verdict={res['verdict']} up_rep determinism={determinism} (max diff {max_diff})")
    print(f"finals: off16={res['off16_final']} up_w1={res['up_w1_final']} up_rep={res['up_rep_final']} gconv={res['gconv_final']}")
    print("ch : off_cum | up_w1 cum / dNLL | up_rep cum / dNLL | gconv cum / dNLL")
    for i in range(16):
        print(f"{i+1:2d} : {off16[i]:7.4f} | {up_w1[i]:7.4f} ({res['dnll_up_w1'][i]:+.4f}) | {up_rep[i] if up_rep else 0:7.4f} ({res['dnll_up_rep'][i]:+.4f}) | {gconv[i] if gconv else 0:7.4f} ({res['dnll_gconv'][i]:+.4f})")
    return 0 if harness else 1


if __name__ == "__main__":
    raise SystemExit(main())
