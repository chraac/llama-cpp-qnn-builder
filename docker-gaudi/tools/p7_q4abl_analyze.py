"""Phase 7 Q4 xp ablation ladder analyzer — pre-registered bar >=20% AND >=3 us launch+sync.

Window 1: single-class bodies vs `full`. Window 2 (pre-registered in
h1511): adds derived paired differences; the same bar is applied to
`noscale` (full - noscale), `nomem` (full - nomem) and the dequant ceiling
(nomem - nomem_nocvt). The variant list is whatever the raw logs carry.
"""
import argparse
import json
import re
from pathlib import Path

ROW = re.compile(
    r"\[P7 Q4ABL\] res shape=(\S+) v=(\S+) med_us=([0-9.]+) min_us=([0-9.]+) runs=(\d+) guard_bad=(\d+) pool=(\S+) size=(\d+)")

# (name, minuend, subtrahend) — a positive value means the subtrahend's class costs that much
DERIVED = [
    ("scale_chain", "full", "noscale"),
    ("fold_acc", "noscale", "noepi"),
    ("w_act_loads", "full", "nnold"),
    ("all_loads", "full", "nomem"),
    ("mac_chain", "nomem", "nomin"),
    ("dequant_ceiling", "nomem", "nomem_nocvt"),
    ("skeleton", "nomem_nocvt", "floor"),
]
BARED = {"noscale": ("full", "noscale"), "nomem": ("full", "nomem"), "dequant_ceiling": ("nomem", "nomem_nocvt")}


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {}      # run -> {(shape, v): (med, min, guard_bad)}
    order = []     # variant names in first-appearance order
    harness_ok = True
    for r in (1, 2, 3):
        p = raw / f"run_r{r}.log"
        if not p.is_file():
            raise SystemExit(f"missing {p}")
        t = p.read_text(encoding="utf-8", errors="replace")
        rows = ROW.findall(t)
        nv = len(set(m[1] for m in rows))
        if len(rows) < 2 or len(rows) % nv:
            print(f"RUN {r} has {len(rows)} res rows (not a full shapes x variants grid)")
            harness_ok = False
        data[r] = {}
        for m in rows:
            if m[1] not in order:
                order.append(m[1])
            data[r][(m[0], m[1])] = (float(m[2]), float(m[3]), int(m[5]))
        if len(data[r]) != len(rows):
            print(f"RUN {r} duplicate (shape, variant) rows")
            harness_ok = False
        if not re.search(r"CELL_RESULT\s+ok=1\b", t):
            print(f"RUN {r} CELL_RESULT ok=1 missing")
            harness_ok = False
        for (sh, v), (m, mn, gb) in data[r].items():
            if gb != 0:
                print(f"GUARD BAD r{r} {sh} {v}: {gb}")
                harness_ok = False
    grid = set(data[1].keys())
    for r in (2, 3):
        if set(data[r].keys()) != grid:
            print(f"RUN {r} grid differs from run 1")
            harness_ok = False
    ssum = (raw / "summary.txt").read_text(encoding="utf-8", errors="replace") if (raw / "summary.txt").is_file() else ""
    if "gate: HARNESS_OK" not in ssum:
        print("summary.txt lacks gate: HARNESS_OK")
        harness_ok = False
    for name in ("full", "floor"):
        if name not in order:
            print(f"control body {name} missing")
            harness_ok = False

    shapes = sorted({sh for (sh, v) in grid})
    variants = [v for v in order if v not in ("full", "floor")]
    res = {"harness_ok": harness_ok, "shapes": shapes, "variants": variants, "cells": {}, "class_pass_counts": {}}
    print(f"HARNESS data_ok={harness_ok} shapes={shapes} variants={variants}")

    def runs_of(sh, v):
        return [data[r][(sh, v)][0] for r in (1, 2, 3)]

    def pair(sh, a, b):
        """Per-run paired difference med(a) - med(b), and the same on the medians."""
        if (sh, a) not in grid or (sh, b) not in grid:
            return None
        ra, rb = runs_of(sh, a), runs_of(sh, b)
        d_runs = [x - y for x, y in zip(ra, rb)]
        return {"runs": [round(x, 3) for x in d_runs], "delta_us": med(ra) - med(rb),
                "pos_runs": sum(1 for x in d_runs if x > 0)}

    for sh in shapes:
        f_med = med(runs_of(sh, "full"))
        fl_med = med(runs_of(sh, "floor"))
        body_full = f_med - fl_med
        print(f"SHAPE {sh} full medians={runs_of(sh, 'full')} med_of_med={f_med:.3f} floor_med={fl_med:.3f} "
              f"floor_share={100.0*fl_med/f_med:.1f}% body={body_full:.3f}")
        res["cells"][sh] = {"full_med": f_med, "floor_med": fl_med, "variants": {}, "derived": {}}
        for v in variants:
            p = pair(sh, "full", v)
            pct = 100.0 * p["delta_us"] / f_med if f_med > 0 else 0.0
            body_drop_pct = (100.0 * p["delta_us"] / body_full) if body_full > 0 else None
            res["cells"][sh]["variants"][v] = {
                "runs": runs_of(sh, v), "med": med(runs_of(sh, v)), "delta_us": p["delta_us"], "pct": pct,
                "pos_runs": p["pos_runs"], "body_drop_pct": body_drop_pct}
            bdrop = f"{body_drop_pct:.1f}%" if body_drop_pct is not None else "n/a"
            print(f"  {v:13s} med={med(runs_of(sh, v)):8.3f} saving={p['delta_us']:+8.3f}us ({pct:+6.2f}%) "
                  f"body_drop={bdrop} pos_runs={p['pos_runs']}/3")
        for name, a, b in DERIVED:
            p = pair(sh, a, b)
            if p is None:
                continue
            pct = 100.0 * p["delta_us"] / f_med if f_med > 0 else 0.0
            res["cells"][sh]["derived"][name] = {**p, "pct": pct}
            print(f"  >> {name:16s} = {a} - {b:13s}: {p['delta_us']:+8.3f}us ({pct:+6.2f}% of full) "
                  f"pos_runs={p['pos_runs']}/3 runs={p['runs']}")

    # Window 3 (pre-registered): skeleton per 160-block item on the busiest TPC.
    # items_on_busiest_tpc = ceil(items / min(24, items)) — the launcher chunks by ceil-quotient
    # (gaudi-launch-hlthunk.cpp:1322) and skips empty tails (:1723), so gate_up is 17 TPCs x 2 items
    # + 7 idle and s26 is 13 x 2 + 11 idle; s23/s24/s26 are K=5120 probes.
    items_of = {"gate_up_5120x17408": 34, "in_proj_5120x10240": 20, "qcur_5120x6144": 12, "down_17408x5120": 10,
                "s23_5120x11776": 23, "s24_5120x12288": 24, "s26_5120x13312": 26}
    blocks_of = {"down_17408x5120": 544}
    skel = {}
    for sh in shapes:
        if (sh, "nomem_nocvt") not in grid or sh not in items_of:
            continue
        items = items_of[sh]
        tpc = min(24, items)
        busiest = -(-items // tpc)
        per_item = (med(runs_of(sh, "nomem_nocvt")) - med(runs_of(sh, "floor"))) / busiest
        per160 = per_item * 160.0 / blocks_of.get(sh, 160)
        skel[sh] = {"items": items, "tpcs": tpc, "busiest_items": busiest, "idle_tpcs": 24 - tpc, "skeleton_per_160_blocks_us": per160}
        print(f"SKELETON {sh}: items={items} tpcs={tpc} idle={24 - tpc} busiest_items={busiest} "
              f"skeleton_per_160_blocks={per160:.2f}us nocvt_exposed={(100.0 * (med(runs_of(sh, 'nomem')) - med(runs_of(sh, 'nomem_nocvt'))) / res['cells'][sh]['full_med']):.1f}%")
    if {"gate_up_5120x17408", "in_proj_5120x10240", "s24_5120x12288"} <= set(skel):
        fast = skel["gate_up_5120x17408"]["skeleton_per_160_blocks_us"]
        slow = skel["in_proj_5120x10240"]["skeleton_per_160_blocks_us"]
        s24 = skel["s24_5120x12288"]["skeleton_per_160_blocks_us"]
        mid = 0.5 * (fast + slow)
        w3 = "LAUNCH_WIDE_NOT_TWO_ITEMS" if s24 <= mid else "TWO_ITEMS_PER_TPC"
        res["window3"] = {"fast_ref": fast, "slow_ref": slow, "s24": s24, "midpoint": mid, "verdict": w3}
        print(f"WINDOW3 fast_ref(gate_up)={fast:.2f} slow_ref(in_proj)={slow:.2f} midpoint={mid:.2f} s24={s24:.2f} VERDICT {w3}")
    res["skeleton"] = skel

    # Pre-registered bar: >=20% of full AND >=3 us, positive in 3/3 runs, on a strict majority of shapes
    need = len(shapes) // 2 + 1
    for cls, (a, b) in BARED.items():
        passed = []
        for sh in shapes:
            p = pair(sh, a, b)
            if p is None:
                continue
            pct = 100.0 * p["delta_us"] / res["cells"][sh]["full_med"]
            if pct >= 20.0 and p["delta_us"] >= 3.0 and p["pos_runs"] == 3:
                passed.append(sh)
        res["class_pass_counts"][cls] = len(passed)
        print(f"CLASS_SUMMARY {cls}: passes bar on {len(passed)}/{len(shapes)} shapes {passed}")
    actionable = sorted([c for c, n in res["class_pass_counts"].items() if n >= need])
    res["need_shapes"] = need
    res["actionable_classes"] = actionable
    if not any(pair(shapes[0], a, b) is not None for a, b in BARED.values()):
        decision = "DIAGNOSTIC_ONLY_NO_BARED_CLASS_PRESENT"
    elif "noscale" in actionable:
        decision = "SCALE_CHAIN"
    elif "dequant_ceiling" in actionable:
        decision = "DEQUANT"
    elif "nomem" in actionable:
        decision = "ALL_LOADS_ONLY"
    else:
        decision = "NEITHER_LOOP_RESTRUCTURE"
    res["decision"] = decision
    print(f"ACTIONABLE_CLASSES (bar >=20% AND >=3us on >={need} of {len(shapes)} shapes, 3/3 positive runs): {actionable}")
    print(f"DECISION {decision}")
    res["verdict"] = "HARNESS_OK" if harness_ok else "HARNESS_FAIL"
    (out / "verdict_q4abl.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if harness_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
