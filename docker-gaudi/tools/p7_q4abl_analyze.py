"""Phase 7 Q4 xp ablation ladder analyzer — pre-registered bar >=20% AND >=3 us launch+sync."""
import argparse
import json
import math
import re
from pathlib import Path

ROW = re.compile(
    r"\[P7 Q4ABL\] res shape=(\S+) v=(\S+) med_us=([0-9.]+) min_us=([0-9.]+) runs=(\d+) guard_bad=(\d+) pool=(\S+) size=(\d+)")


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

    # data[run][(shape, v)] = med_us
    data = {}
    harness_ok = True
    for r in (1, 2, 3):
        p = raw / f"run_r{r}.log"
        if not p.is_file():
            raise SystemExit(f"missing {p}")
        t = p.read_text(encoding="utf-8", errors="replace")
        rows = ROW.findall(t)
        if len(rows) < 32:
            print(f"RUN {r} only {len(rows)} res rows (<32)")
            harness_ok = False
        data[r] = {(m[0], m[1]): (float(m[2]), float(m[3]), int(m[5])) for m in rows}
        if not re.search(r"CELL_RESULT\s+ok=1\b", t):
            print(f"RUN {r} CELL_RESULT ok=1 missing")
            harness_ok = False
        for (sh, v), (m, mn, gb) in data[r].items():
            if gb != 0:
                print(f"GUARD BAD r{r} {sh} {v}: {gb}")
                harness_ok = False
    cr_ok = True
    ssum = (raw / "summary.txt").read_text(encoding="utf-8", errors="replace") if (raw / "summary.txt").is_file() else ""
    if "gate: HARNESS_OK" not in ssum:
        print("summary.txt missing gate: HARNESS_OK (checking runs directly)")

    shapes = sorted({sh for (sh, v) in data[1].keys()})
    variants = ["nocvt", "noshuf", "nomac", "nowld", "noact", "noepi"]
    res = {"harness_ok": harness_ok, "shapes": shapes, "cells": {}, "class_pass_counts": {}}
    print(f"HARNESS data_ok={harness_ok} shapes={shapes}")

    for sh in shapes:
        f_med = med([data[r][(sh, "full")][0] for r in (1, 2, 3)])
        fl_med = med([data[r][(sh, "floor")][0] for r in (1, 2, 3)]) if (sh, "floor") in data[1] else None
        f_runs = [data[r][(sh, "full")][0] for r in (1, 2, 3)]
        print(f"SHAPE {sh} full medians={f_runs} med_of_med={f_med:.3f} floor_med={fl_med} "
              f"floor_share={(100.0*fl_med/f_med if fl_med and f_med else 0):.1f}%")
        res["cells"][sh] = {"full_med": f_med, "floor_med": fl_med, "variants": {}}
        for v in variants + (["floor"] if fl_med is not None else []):
            v_runs = [data[r][(sh, v)][0] for r in (1, 2, 3)]
            v_med = med(v_runs)
            d_runs = [data[r][(sh, "full")][0] - data[r][(sh, v)][0] for r in (1, 2, 3)]
            delta = f_med - v_med
            pct = 100.0 * delta / f_med if f_med > 0 else 0.0
            pos_runs = sum(1 for x in d_runs if x > 0)
            body_full = (f_med - fl_med) if fl_med is not None else None
            body_v = (v_med - fl_med) if fl_med is not None else None
            body_drop_pct = (100.0 * (body_full - body_v) / body_full) if body_full and body_v is not None and body_full > 0 else None
            actionable = (pct >= 20.0 and delta >= 3.0 and pos_runs == 3) if v != "floor" else None
            res["cells"][sh]["variants"][v] = {
                "runs": v_runs, "med": v_med, "delta_us": delta, "pct": pct,
                "pos_runs": pos_runs, "body_drop_pct": body_drop_pct, "actionable": actionable,
            }
            tag = f"ACTIONABLE={actionable}" if actionable is not None else "FLOOR"
            bdrop = f"{body_drop_pct:.1f}%" if body_drop_pct is not None else "n/a"
            print(f"  {v:7s} med={v_med:7.3f} runs={[round(x,2) for x in v_runs]} saving={delta:+6.3f}us ({pct:+6.2f}%) pos_runs={pos_runs} body_drop={bdrop} {tag}")

    for v in variants:
        pc = sum(1 for sh in shapes if res["cells"][sh]["variants"].get(v, {}).get("actionable"))
        res["class_pass_counts"][v] = pc
        print(f"CLASS_SUMMARY {v}: passes bar on {pc}/{len(shapes)} shapes (rung actionable iff strict majority n//2+1 shapes)")
    # Pre-registered rung class actionable iff passes bar on strict majority of shapes (n//2 + 1: 3 of 4)
    need = len(shapes) // 2 + 1
    res["need_shapes"] = need
    res["actionable_classes"] = sorted([v for v in variants if res["class_pass_counts"][v] >= need])
    print(f"ACTIONABLE_CLASSES (bar >=20% AND >=3us on >={need} of {len(shapes)} shapes, 3/3 positive runs): {res['actionable_classes']}")
    res["verdict"] = "HARNESS_OK" if harness_ok else "HARNESS_FAIL"
    (out / "verdict_q4abl.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if harness_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
