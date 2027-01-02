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
PAIR = re.compile(r"\[P7 Q4ABL\] pair shape=(\S+) v=(\S+) med_us=([0-9.]+)")
TRIP = {"nn_b8": 8, "nn_b4": 4, "nn_b2": 2, "nomem_nocvt": 1}   # block-loop bound = B / divisor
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
    pdata = {}    # run -> {(shape, v): pair median}
    pair_on = False
    for r in (1, 2, 3):
        t = (raw / f"run_r{r}.log").read_text(encoding="utf-8", errors="replace")
        prows = PAIR.findall(t)
        pdata[r] = {(m[0], m[1]): float(m[2]) for m in prows if m[2] != "NA"}
        if prows and any(m[2] == "NA" for m in prows):
            print(f"RUN {r} has pair rows with med_us=NA (paired launch not taken)")
            harness_ok = False
        pair_on = pair_on or bool(prows)
    if pair_on and any(set(pdata[r].keys()) != set(pdata[1].keys()) or len(pdata[r]) != len(PAIR.findall((raw / f"run_r{r}.log").read_text(encoding="utf-8", errors="replace"))) for r in (2, 3)):
        print("pair grid differs between runs")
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
    if "floor" not in order:
        print("control body floor missing")
        harness_ok = False
    # reference body for percentages: `full` when the window times it, else `nomem_nocvt` (skeleton windows)
    ref = "full" if "full" in order else ("nomem_nocvt" if "nomem_nocvt" in order else None)
    if ref is None:
        print("no reference body (full or nomem_nocvt)")
        harness_ok = False

    shapes = sorted({sh for (sh, v) in grid})
    variants = [v for v in order if v not in ("full", "nomem_nocvt", "floor")]
    print(f"REFERENCE {ref}")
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
        f_med = med(runs_of(sh, ref))
        fl_med = med(runs_of(sh, "floor"))
        body_full = f_med - fl_med
        print(f"SHAPE {sh} {ref} medians={runs_of(sh, ref)} med_of_med={f_med:.3f} floor_med={fl_med:.3f} "
              f"floor_share={100.0*fl_med/f_med:.1f}% body={body_full:.3f}")
        res["cells"][sh] = {"full_med": f_med, "floor_med": fl_med, "variants": {}, "derived": {}}
        for v in variants:
            p = pair(sh, ref, v)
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
        if (sh, "nomem_nocvt") not in grid or (sh, "nomem") not in grid or sh not in items_of:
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

    # Window 4 (pre-registered): per-launch warm-up vs work.
    need4 = len(shapes) // 2 + 1
    w4 = {"trip": {}, "pair": {}}
    rule_a_shapes, rule_b_shapes = [], []
    for sh in shapes:
        nb = 544 if sh == "down_17408x5120" else 160
        fl = med(runs_of(sh, "floor"))
        pts = [(nb // TRIP[v], med(runs_of(sh, v)) - fl) for v in ("nn_b8", "nn_b4", "nn_b2", "nomem_nocvt") if (sh, v) in grid]
        if len(pts) == 4:
            xs = [float(b) for b, _ in pts]
            ys = [float(y) for _, y in pts]
            n = float(len(xs))
            mx, my = sum(xs) / n, sum(ys) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            icept = my - slope * mx
            ss_res = sum((y - (icept + slope * x)) ** 2 for x, y in zip(xs, ys))
            ss_tot = sum((y - my) ** 2 for y in ys)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            skel = ys[-1]
            a_rule = skel > 0 and icept >= 0.5 * skel
            if a_rule:
                rule_a_shapes.append(sh)
            w4["trip"][sh] = {"points": {str(int(b)): round(y, 3) for b, y in pts}, "intercept_us": icept, "slope_us_per_block": slope, "r2": r2,
                              "intercept_share_of_skeleton": (icept / skel) if skel > 0 else None, "rule_a": a_rule}
            print(f"TRIP {sh}: t(blocks)-floor={w4['trip'][sh]['points']} fit intercept={icept:.2f}us slope={slope * 1000:.1f}ns/block r2={r2:.4f} "
                  f"intercept/skeleton={(100.0 * icept / skel) if skel > 0 else 0:.0f}% RULE_A={a_rule}")
        if (sh, "nomem_nocvt") in pdata[1]:
            single = med(runs_of(sh, "nomem_nocvt"))
            paired = med([pdata[r][(sh, "nomem_nocvt")] for r in (1, 2, 3)])
            extra = paired - single
            b_rule = (single - fl) > 0 and extra <= 0.5 * (single - fl)
            if b_rule:
                rule_b_shapes.append(sh)
            w4["pair"][sh] = {"single": single, "pair": paired, "pair_extra_us": extra, "rule_b": b_rule}
            print(f"PAIR {sh}: single={single:.3f} pair(two launches)={paired:.3f} pair_extra={extra:+.3f}us "
                  f"(second launch costs {100.0 * extra / (single - fl) if single > fl else 0:.0f}% of one single-launch skeleton) RULE_B={b_rule}")
    if w4["trip"] or w4["pair"]:
        if len(rule_a_shapes) >= need4 or len(rule_b_shapes) >= need4:
            w4verdict = "PER_LAUNCH_WARM_UP"
        else:
            w4verdict = "WORK_NOT_WARM_UP"
        res["window4"] = {**w4, "rule_a_shapes": rule_a_shapes, "rule_b_shapes": rule_b_shapes, "verdict": w4verdict}
        print(f"WINDOW4 rule_A(intercept>=50% of skeleton) on {len(rule_a_shapes)}/{len(shapes)} {rule_a_shapes}; "
              f"rule_B(pair_extra<=50% of skeleton) on {len(rule_b_shapes)}/{len(shapes)} {rule_b_shapes}; VERDICT {w4verdict}")

    # Window 5 (pre-registered): skeleton decomposition. Component cost = t(nomem_nocvt) - t(sk_X), medians minus nothing
    # (floor cancels), normalised per 160-block item on the busiest TPC.
    SKEL_COMP = [("mac", "sk_nomac"), ("shuffle", "sk_noshuf"), ("int16_fold", "sk_nofold"), ("f32_epi", "sk_noepi32")]
    w5_shapes = [sh for sh in shapes if all((sh, v) in grid for v in ("nomem_nocvt", "sk_min", "sk_maconly", "floor") + tuple(v for _, v in SKEL_COMP))]
    if w5_shapes:
        def per_item(sh, us):
            items = items_of.get(sh, 24)
            return us / (-(-items // min(24, items)))
        skel5, comp5, floor5, maconly5 = {}, {}, {}, {}
        for sh in w5_shapes:
            fl = med(runs_of(sh, "floor"))
            skel5[sh] = per_item(sh, med(runs_of(sh, "nomem_nocvt")) - fl)
            floor5[sh] = per_item(sh, med(runs_of(sh, "sk_min")) - fl)
            maconly5[sh] = per_item(sh, med(runs_of(sh, "sk_maconly")) - med(runs_of(sh, "sk_min")))
            for name, v in SKEL_COMP:
                comp5[(sh, name)] = per_item(sh, med(runs_of(sh, "nomem_nocvt")) - med(runs_of(sh, v)))
            print(f"SKEL5 {sh}: skeleton_per_item={skel5[sh]:.2f}us loop_floor(sk_min-floor)={floor5[sh]:.2f} "
                  f"mac_only(maconly-min)={maconly5[sh]:.2f} | " + " ".join(f"{n}={comp5[(sh, n)]:+.2f} ({100.0 * comp5[(sh, n)] / skel5[sh]:.0f}%)" for n, _ in SKEL_COMP))
        owners = [n for n, _ in SKEL_COMP if all(comp5[(sh, n)] >= 0.5 * skel5[sh] for sh in w5_shapes)]
        r3 = all(floor5[sh] >= 0.5 * skel5[sh] for sh in w5_shapes)
        ref_pair = [sh for sh in ("gate_up_5120x17408", "s23_5120x11776") if sh in w5_shapes]
        r2, ratios = False, {}
        if len(ref_pair) == 2:
            a_, b_ = ref_pair
            ratio_ref = skel5[b_] / skel5[a_]
            for n, _ in SKEL_COMP:
                ca = comp5[(a_, n)]
                ratios[n] = (comp5[(b_, n)] / ca) if ca > 1.0 else None
            ok = [r for r in ratios.values() if r is not None]
            r2 = bool(ok) and all(0.8 * ratio_ref <= r <= 1.2 * ratio_ref for r in ok)
            print(f"SKEL5_RATE gate_up->s23: skeleton ratio={ratio_ref:.2f} component ratios=" + " ".join(f"{n}={('%.2f' % r) if r else 'n/a'}" for n, r in ratios.items()))
        if owners:
            v5 = "SINGLE_OWNER_" + owners[0].upper()
        elif r3:
            v5 = "LOOP_FLOOR_DOMINATES"
        elif r2:
            v5 = "UNIFORM_RATE_FACTOR"
        else:
            v5 = "MIXED_REPORT_TABLE"
        res["window5"] = {"shapes": w5_shapes, "skeleton_per_item": skel5, "loop_floor": floor5, "mac_only": maconly5,
                          "components": {f"{sh}|{n}": c for (sh, n), c in comp5.items()}, "owners": owners,
                          "r2_uniform": r2, "ratios": ratios, "r3_loop_floor": r3, "verdict": v5}
        print(f"WINDOW5 owners(>=50% on all shapes)={owners} R2_uniform_rate={r2} R3_loop_floor={r3} VERDICT {v5}")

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
