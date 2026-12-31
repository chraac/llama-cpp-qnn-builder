"""Phase 6 L1 flagless bar analyzer — re-derives all numbers from raw per-arm logs."""
import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
BENCH_RE = re.compile(r"tg256\s*\|\s*([0-9]+\.[0-9]+)\s*(?:±|\+/-)\s*([0-9.]+)")
PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+\.[0-9]+)\s*\+/-\s*([0-9.]+)")


def load_raw(raw_dir: Path, label: str) -> str:
    p = raw_dir / f"{label}.log"
    if not p.is_file():
        raise SystemExit(f"MISSING raw log {p}")
    return p.read_text(encoding="utf-8", errors="replace")


def check_common(text: str, label: str, cell=False) -> dict:
    clean = ANSI.sub("", text)
    gates = re.findall(r"^  gate: (PASS|FAIL)\s*$", clean, flags=re.M)
    kv = {}
    for line in clean.splitlines():
        if line.startswith("  attest="):
            for m in re.finditer(r"([A-Za-z0-9_]+)=(\d+)", line):
                kv[m.group(1)] = int(m.group(2))
    upd_loads = len(re.findall(r"kernel ggml_ssm_conv_update_f32:", clean))
    sil_loads = len(re.findall(r"kernel ggml_silu_exact_f32:", clean))
    upd_sram = len(re.findall(r"kernel ggml_ssm_conv_update_f32: pool=sram", clean))
    sil_sram = len(re.findall(r"kernel ggml_silu_exact_f32: pool=sram", clean))
    info = {"label": label, "gate": gates[-1] if gates else "MISSING",
            "attest": kv.get("attest", 0), "mock": kv.get("mock", 1),
            "faults": kv.get("faults", 1), "hits": kv.get("L10_hits", 0),
            "upd_loads": upd_loads, "sil_loads": sil_loads,
            "upd_sram": upd_sram, "sil_sram": sil_sram}
    ok = (info["gate"] == "PASS" and info["mock"] == 0 and info["faults"] == 0)
    if cell:
        return {"ok": ok, **info}
    ok = ok and info["attest"] > 0 and info["hits"] > 0
    return {"ok": ok, **info}


def bench_val(text: str, label: str) -> float:
    vals = [float(m.group(1)) for m in BENCH_RE.finditer(ANSI.sub("", text))]
    if not vals:
        raise SystemExit(f"No tg256 value in {label}")
    return vals[-1]


def mean(xs):
    return sum(xs) / len(xs)


def rel_pct(new, old):
    return 100.0 * (new - old) / old


def text_identical(repo_root: Path, a: Path, b: Path) -> bool:
    tool = repo_root / "docker-gaudi" / "tools" / "cli_text_diff.py"
    def run(x, y):
        return subprocess.run([sys.executable, "-I", str(tool), str(x), str(y),
                               "--prompt", "The capital of France is"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    r = run(a, b)
    out = (r.stdout or "") + (r.stderr or "")
    if "not found" in out:
        la, lb = a.with_suffix(".log"), b.with_suffix(".log")
        if la.is_file() and lb.is_file():
            r = run(la, lb)
            out = (r.stdout or "") + (r.stderr or "")
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else out.strip()[:120]
    print("TEXT_DIFF", a.name, b.name, "rc=", r.returncode, "verdict=", last)
    return r.returncode == 0 and last == "IDENTICAL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bench", "guard_text", "ppl_dec", "ppl_pre"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    args = ap.parse_args()
    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"stage": args.stage, "bars": {}, "data": {}}
    ok_all = True

    def bar(name, cond, detail):
        nonlocal ok_all
        res["bars"][name] = {"pass": bool(cond), "detail": detail}
        print(f"BAR {name} {'PASS' if cond else 'FAIL'} {detail}")
        if not cond:
            ok_all = False

    if args.stage == "bench":
        for lbl in ("cell_silu", "cell_conv"):
            c = check_common(load_raw(raw, lbl), lbl, cell=True)
            res["data"][lbl] = c
            bar(lbl + "_smoke", c["ok"], json.dumps(c, sort_keys=True))
        off, on = [], []
        pair_lifts = []
        for r in range(1, 5):
            to = load_raw(raw, f"bench_off_r{r}")
            tn = load_raw(raw, f"bench_on_r{r}")
            co, cn = check_common(to, f"bench_off_r{r}"), check_common(tn, f"bench_on_r{r}")
            vo, vn = bench_val(to, "off"), bench_val(tn, "on")
            if not (co["upd_loads"] == 0 and co["sil_loads"] == 0):
                co["ok"] = False
            if not (cn["upd_loads"] > 0 and cn["sil_loads"] > 0 and cn["upd_sram"] > 0 and cn["sil_sram"] > 0):
                cn["ok"] = False
            res["data"][f"off{r}"] = {**co, "tps": vo}
            res["data"][f"on{r}"] = {**cn, "tps": vn}
            ok_all = ok_all and co["ok"] and cn["ok"]
            off.append(vo); on.append(vn)
            pair_lifts.append(rel_pct(vn, vo))
        mo, mn = mean(off), mean(on)
        lift = rel_pct(mn, mo)
        print(f"BENCH off={off} mean={mo:.4f} on={on} mean={mn:.4f} lift_pct={lift:.3f} pair_lifts={[round(x,3) for x in pair_lifts]}")
        bar("q4_tg256_lift_ge_3pct", lift >= 3.0 and all(res["data"][f"{k}{r}"]["ok"] for k in ("off","on") for r in range(1,5)),
            f"off_mean={mo:.4f} on_mean={mn:.4f} lift={lift:+.3f}% (bar >= +3.0%)")
        emp = []
        for lbl in ("bench_empty_e1", "bench_empty_e2"):
            t = load_raw(raw, lbl)
            ce = check_common(t, lbl)
            ve = bench_val(t, lbl)
            ok_e = ce["ok"] and ce["upd_sram"] > 0 and ce["sil_sram"] > 0
            emp.append((ve, ok_e))
            res["data"][lbl] = {**ce, "tps": ve}
        me = mean([v for v, _ in emp])
        ediff = abs(rel_pct(me, mn))
        bar("compose_empty_within_1pct_and_engaged", ediff <= 1.0 and all(e for _, e in emp),
            f"empty_vals={[v for v,_ in emp]} empty_mean={me:.4f} diff_vs_on={ediff:.3f}% (bar <= 1%)")
        # diagnostic arm reported only
        td = load_raw(raw, "bench_diag_cu0_d1")
        vd = bench_val(td, "diag")
        cd = check_common(td, "diag")
        res["data"]["diag"] = {**cd, "tps": vd}
        print(f"DIAG bench_diag_cu0 tps={vd:.4f} upd_loads={cd['upd_loads']} sil_loads={cd['sil_loads']} (report only)")

    elif args.stage == "guard_text":
        off, on = [], []
        for r in range(1, 5):
            to, tn = load_raw(raw, f"1b_off_r{r}"), load_raw(raw, f"1b_on_r{r}")
            co, cn = check_common(to, "off"), check_common(tn, "on")
            vo, vn = bench_val(to, "off"), bench_val(tn, "on")
            clean_c = co["upd_loads"] == 0 and co["sil_loads"] == 0 and cn["upd_loads"] == 0 and cn["sil_loads"] == 0
            res["data"][f"1b_off{r}"] = {**co, "tps": vo}
            res["data"][f"1b_on{r}"] = {**cn, "tps": vn}
            off.append(vo); on.append(vn)
            if not (co["ok"] and cn["ok"] and clean_c):
                ok_all = False
        mo, mn = mean(off), mean(on)
        lift = rel_pct(mn, mo)
        print(f"1B off={off} mean={mo:.4f} on={on} mean={mn:.4f} lift_pct={lift:.3f}")
        bar("1b_guard_ge_minus_1pct", lift >= -1.0 and ok_all, f"1B lift={lift:+.3f}% (bar >= -1.0%) and zero kernel loads on 1B")
        on_ok = True
        for lbl in ("text_off", "text_on", "text_empty"):
            t = load_raw(raw, lbl)
            ct = check_common(t, lbl)
            res["data"][lbl] = ct
            if not ct["ok"]:
                on_ok = False
        bar("text_arms_harness_ok", on_ok, "all three text arms gate=PASS, attest>0, 0 faults")
        p_off = raw / "text_off.stdout"
        p_on = raw / "text_on.stdout"
        p_emp = raw / "text_empty.stdout"
        same_on_emp = text_identical(Path(args.repo), p_on, p_emp) if p_on.is_file() and p_emp.is_file() else False
        same_off_on = text_identical(Path(args.repo), p_off, p_on) if p_off.is_file() and p_on.is_file() else False
        res["data"]["text_on_vs_empty_identical"] = same_on_emp
        res["data"]["text_off_vs_on_identical"] = same_off_on
        bar("text_on_equals_text_empty", same_on_emp, f"unset vs '' identical={same_on_emp}; off vs unset identical={same_off_on} (info)")

    elif args.stage in ("ppl_dec", "ppl_pre"):
        vals = {}
        for lbl in (f"{args.stage}_off1", f"{args.stage}_on", f"{args.stage}_off2"):
            t = load_raw(raw, lbl)
            c = check_common(t, lbl)
            pv = [float(m.group(1)) for m in PPL_RE.finditer(ANSI.sub("", t))]
            if not pv:
                raise SystemExit(f"No Final estimate in {lbl}")
            vals[lbl] = pv[-1]
            res["data"][lbl] = {**c, "ppl": pv[-1], "all_estimates": sorted(set(pv))}
            ok_all = ok_all and c["ok"]
        a, b, d = vals[f"{args.stage}_off1"], vals[f"{args.stage}_on"], vals[f"{args.stage}_off2"]
        offm = mean([a, d])
        delta = rel_pct(b, offm)
        spread = 100.0 * abs(a - d) / offm
        print(f"PPL {args.stage} off1={a} on={b} off2={d} mean_off={offm:.5f} delta_vs_off_pct={delta:+.5f}% off_spread_pct={spread:.5f}%")
        res["data"]["ppl_delta_pct"] = delta
        res["data"]["ppl_off_spread_pct"] = spread
        if args.stage == "ppl_dec":
            bar("ppl_dec_delta_le_0.3pct", ok_all and delta <= 0.3, f"delta={delta:+.4f}% (bar <= +0.3%), hard_ok={ok_all}")
            bar("ppl_dec_off_spread_le_0.05pct", spread <= 0.05, f"off1/off2 spread={spread:.5f}% (bar <= 0.05%)")
        else:
            warn = (delta > 0.3) or (spread > 0.05)
            res["data"]["prefill_flag"] = warn
            print(f"PREFILL_REPORT delta={delta:+.4f}% spread={spread:.5f}% warn_flag={warn} (prefill report-only per confirmed bar)")
            bar("ppl_pre_arms_harness_ok", ok_all, f"prefill harness ok={ok_all} (numbers reported)")

    verdict = "PASS" if ok_all and all(v["pass"] for v in res["bars"].values()) else "FAIL"
    res["verdict"] = verdict
    (out / f"verdict_{args.stage}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"STAGE {args.stage} VERDICT={verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
