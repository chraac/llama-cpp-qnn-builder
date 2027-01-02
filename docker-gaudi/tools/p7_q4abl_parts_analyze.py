"""Window 6 partition sweep — pre-registered in h1511.

Per (parts_hint, shape): rows_per = ceil(items / min(24, parts_hint, items));
busy_tpcs = ceil(items / rows_per). Quantity S = (med(nomem_nocvt) - med(floor)) / rows_per
per 160-block item (normalised by nb/160 for down).
Rules (all fixed before the run):
  R_A (items-per-TPC rate): on >= 2 of 3 shapes, some setting with rows_per >= 2 brings
      S down to <= 50 us per 160-block item while its parts=24 (rows_per=1) setting is >= 62 us
      (except gate_up, which is already at the fast rate) -> row-loop trip count sets the rate.
  R_FULL (candidate for a value-exact partitioning A/B): a setting whose `full` median is
      >= 20 % below the shape's default parts=24 `full` median and positive in 3/3 runs.
"""
import argparse
import json
import math
import re
from pathlib import Path

ROW = re.compile(r"\[P7 Q4ABL\] res shape=(\S+) v=(\S+) med_us=([0-9.]+)")
SH = re.compile(r"\[P7 Q4ABL\] shape=(\S+) .*? items=(\d+) .*? rows_per=(\d+) busy_tpcs=(\d+) parts_used=(\d+)")
ITEMS = {"gate_up_5120x17408": 34, "in_proj_5120x10240": 20, "qcur_5120x6144": 12, "down_17408x5120": 10,
         "s23_5120x11776": 23, "s24_5120x12288": 24, "s26_5120x13312": 26}
NB = {"down_17408x5120": 544}


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ssum = (raw / "summary.txt").read_text(encoding="utf-8", errors="replace") if (raw / "summary.txt").is_file() else ""
    gate = "gate: HARNESS_OK" in ssum
    plist = []
    for line in ssum.splitlines():
        if line.startswith("parts_list="):
            plist = [int(x) for x in line.split("=", 1)[1].strip().split(",")]
    harness_ok = gate and bool(plist)
    # cell items
    data = {}      # (p, r) -> {(sh, v): med}
    meta = {}      # (p, r) -> {sh: (rows_per, busy, parts_used)}
    for p in plist:
        for r in (1, 2, 3):
            f = raw / f"p{p}_r{r}.log"
            if not f.is_file():
                print(f"missing {f}")
                harness_ok = False
                continue
            t = f.read_text(encoding="utf-8", errors="replace")
            data[(p, r)] = {(m[0], m[1]): float(m[2]) for m in ROW.findall(t)}
            meta[(p, r)] = {m[0]: (int(m[2]), int(m[3]), int(m[4])) for m in SH.findall(t)}
            if not re.search(r"CELL_RESULT\s+ok=1\b", t):
                harness_ok = False

    shapes = [s for s in (plist and meta.get((plist[0], 1), {}).keys() or [])]
    # keep requested order (from summary's shapes= line)
    for line in ssum.splitlines():
        if line.startswith("shapes="):
            shapes = line.split("=", 1)[1].strip().split(",")
    full_pass = {}
    for sh in shapes:
        nb = NB.get(sh, 160)
        print(f"SHAPE {sh}")
        res = {}
        for p in plist:
            if all((p, r) in data and (sh, "full") in data[(p, r)] for r in (1, 2, 3)):
                t_full = [data[(p, r)][(sh, "full")] for r in (1, 2, 3)]
                t_nc = [data[(p, r)][(sh, "nomem_nocvt")] for r in (1, 2, 3)]
                t_fl = [data[(p, r)][(sh, "floor")] for r in (1, 2, 3)]
            else:
                continue
            rows_per, busy, pu = meta[(p, 1)][sh]
            skel_tot = med(t_nc) - med(t_fl)
            skel_per_160 = skel_tot / rows_per * (160.0 / nb)
            print(f"  parts_hint={p:3d} rows_per={rows_per} busy_tpcs={busy:2d} | full med={med(t_full):8.3f} runs={[round(x, 2) for x in t_full]}"
                  f" | skeleton/item(160b)={skel_per_160:6.2f}us")
            res[p] = {"rows_per": rows_per, "busy": busy, "full": t_full, "full_med": med(t_full), "skel_per_item_160": skel_per_160}
        f0 = res.get(plist[0], {}).get("full_med")
        if f0:
            for p, r in res.items():
                # per-run paired saving: default run i minus setting run i
                ds = [data[(plist[0], i + 1)][(sh, "full")] - r["full"][i] for i in range(3)]
                red = 100.0 * (f0 - r["full_med"]) / f0
                r["red_pct_vs_default"] = red
                r["pos_runs"] = sum(1 for x in ds if x > 0)
                r["cand_full"] = (red >= 20.0 and r["pos_runs"] == 3)
            good = [p for p in res if res[p].get("cand_full")]
            full_pass[sh] = good
            print(f"  FULL_CANDIDATES (>=20% and 3/3 vs default) shape={sh}: {good} with reds "
                  f"{ {p: round(res[p].get('red_pct_vs_default', 0), 2) for p in res} }")
    # R_A across shapes
    shapes_ra = []
    for sh in shapes:
        nb = NB.get(sh, 160)
        s24 = None
        s2 = []
        for p in plist:
            vals = [data[(p, r)].get((sh, "nomem_nocvt")) - data[(p, r)].get((sh, "floor")) for r in (1, 2, 3)] if all((p, r) in data for r in (1, 2, 3)) else []
            if not vals:
                continue
            m = meta[(p, 1)][sh]
            s_per_160 = med(vals) / m[0] * (160.0 / nb)
            if m[0] == 1:
                s24 = s_per_160
            else:
                s2.append(s_per_160)
        if s24 is not None and s2 and s24 >= 62.0 and min(s2) <= 50.0:
            shapes_ra.append(sh)
    verdict_a = len(shapes_ra) >= 2
    print(f"R_A (rows_per>=2 reaches fast rate on >=2 shapes): {verdict_a} shapes={shapes_ra}")
    res = {"harness_ok": harness_ok, "verdict_a_items_per_tpc_rate": verdict_a, "shapes_ra": shapes_ra,
           "full_candidates": full_pass,
           "verdict": "HARNESS_OK" if harness_ok else "HARNESS_FAIL"}
    (out / "verdict_parts.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if harness_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
