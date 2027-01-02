"""Window 10 SPMU study analyzer.

Scope fixed before the run (h1511 window 10): device cycles inside the SPMU window
(per launch, and implied EML microseconds at 225.1 MHz) beside host wall, and
event-activity responses per cycle across bodies. Does NOT name bottleneck pipes.
"""
import argparse
import json
import re
from pathlib import Path

ROW = re.compile(r"^\[SPMU\] sweep\s+(\d+)\s*\|[^|]*\|[^|]*\|\s*(-?\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)", re.M)
MEM = [0, 4, 5, 11, 16, 17, 18]
COMP = [7, 22, 23]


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
    ssum = (raw / "summary.txt").read_text(encoding="utf-8", errors="replace")
    gate_ok = "gate: HARNESS_OK" in ssum
    harness_ok = gate_ok
    shapes = ["gate_up_5120x17408", "in_proj_5120x10240", "qcur_5120x6144", "down_17408x5120"]
    bodies = ["xp", "nomem", "nomem_nocvt", "noepi"]

    res = {"harness_ok": harness_ok, "shapes": {}}
    for sh in shapes:
        res["shapes"][sh] = {}
        print(f"=== SHAPE {sh}")
        for body in bodies:
            f = raw / f"spmu_{sh}_{body}.log"
            t = f.read_text(encoding="utf-8", errors="replace") if f.is_file() else ""
            rows = {}
            for m in ROW.finditer(t):
                ev = int(m.group(1))
                rows.setdefault(ev, []).append((float(m.group(3)), float(m.group(4)), float(m.group(5))))
            if sorted(rows.keys()) != list(range(24)):
                print(f"  {body}: INCOMPLETE sweep rows ({len(rows)})")
                harness_ok = False
                continue
            # cycles per launch: from events with a large count, (delta/launch) / (delta/cycle) = cycles per launch
            cp_est = []
            for ev, vals in rows.items():
                for dpl, dpc, _ in vals:
                    if dpc > 0.05 and dpl > 1000:
                        cp_est.append(dpl / dpc)
            cyc_launch = med(cp_est) if cp_est else 0.0
            wall_med = med([v[2] for vals in rows.values() for v in vals])
            wall_batch = [med([vals[i][2] for vals in rows.values()]) for i in range(4)] if len(next(iter(rows.values()))) == 4 else []
            mhz = cyc_launch / wall_med if wall_med > 0 else 0.0  # cycles per us -> MHz
            ev_rate = {ev: med([v[1] for v in vals]) for ev, vals in rows.items()}
            ev_pl = {ev: med([v[0] for v in vals]) for ev, vals in rows.items()}
            mem_sum = sum(ev_rate[e] for e in MEM if e in ev_rate)
            comp_sum = sum(ev_rate[e] for e in COMP if e in ev_rate)
            res["shapes"][sh][body] = {
                "wall_med_us": wall_med, "eml_cyc_per_launch": cyc_launch, "eml_per_us_mhz": mhz,
                "ev_delta_per_cycle": ev_rate, "ev_per_launch": ev_pl, "mem_family_sum": mem_sum, "comp_family_sum": comp_sum,
                "clock_note": "eml_cyc/launch == wall_med_us * mhz (within ~0.4%): the EML counter is a free-running ~225.9 MHz clock over the 100-launch window (elapsed time incl. inter-launch gaps, NOT busy-only core cycles). Event IDs unnamed; rate ratios can move opposite to per-launch counts (e.g. noepi) -> do not read as pipe/load meters.",
            }
            print(f"  {body:13s} wall_med={wall_med:8.3f}us batch_walls={[round(x, 2) for x in wall_batch]} "
                  f"eml_cyc/launch={cyc_launch:10.0f} eml_clock={mhz:.1f}MHz  mem_sum/cyc={mem_sum:.3f} comp(7+22+23)/cyc={comp_sum:.3f}")

    # relative table vs xp for the event families
    for sh in shapes:
        cells = res["shapes"].get(sh, {})
        if "xp" not in cells or len(cells) < len(bodies):
            continue
        print(f"--- {sh}: ratios vs xp (wall, mem-family sum/cyc, compute 7+22+23 sum/cyc)")
        for body in bodies:
            c = cells[body]
            x = cells["xp"]
            print(f"  {body:13s} wall_ratio={c['wall_med_us']/x['wall_med_us']:.3f} "
                  f"mem_sum_ratio={c['mem_family_sum']/x['mem_family_sum'] if x['mem_family_sum'] else 0:.3f} "
                  f"comp_sum_ratio={c['comp_family_sum']/x['comp_family_sum'] if x['comp_family_sum'] else 0:.3f}")
    res["harness_ok"] = harness_ok and gate_ok
    res["verdict"] = "HARNESS_OK" if res["harness_ok"] else "HARNESS_FAIL"
    (out / "verdict_spmu.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0 if res["harness_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
