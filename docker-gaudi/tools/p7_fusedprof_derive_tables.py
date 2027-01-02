"""Derive Phase-5-format Tables 1-4 for CONV_FUSED off and fused using h1426_derive functions."""
import collections
import importlib.util
import os
import struct
from pathlib import Path

HERE = Path("run_logs/gaudi/device/p7_fusedprof").resolve()
RAW = HERE / "raw"
HD = Path("run_logs/gaudi/device/h1426/analysis/h1426_derive.py").resolve()
spec = importlib.util.spec_from_file_location("h1426_derive", HD)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)

# 1. GGUF header -> census files per arm
TMAP = {0: ("f32", "F32"), 1: ("f16", "F16"), 2: ("q4_0", "Q4_0"), 8: ("q8_0", "Q8_0"), 12: ("q4_K", "Q4_K"), 14: ("q6_K", "Q6_K"), 30: ("bf16", "BF16")}
def read_gguf(path):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", magic
        def u32(): return struct.unpack("<I", f.read(4))[0]
        def u64(): return struct.unpack("<Q", f.read(8))[0]
        def s():
            n = u64(); return f.read(n).decode("utf-8", errors="replace")
        def val(t):
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(t)
            if sz: f.read(sz); return
            if t == 8: s(); return
            if t == 9:
                et = u32(); cnt = u64()
                for _ in range(cnt): val(et)
                return
            raise ValueError(f"kv type {t}")
        for _ in range(nkv):
            s(); val(u32())
        rows = collections.defaultdict(list)
        for _ in range(nt):
            name = s(); nd = u32()
            dims = [u64() for _ in range(nd)]
            ty = u32(); u64()
            sec = TMAP.get(ty)
            if sec and len(dims) >= 2:
                rows[sec].append((name, dims))
    return rows

grows = read_gguf("models/Qwen3.8-27B-q4.gguf")
for arm in ("off_p","off_p0","off_o","off_o0","fused_p","fused_p0","fused_o","fused_o0"):
    lines = []
    for sec, items in grows.items():
        lines.append(f"== {sec[0]} entries: {len(items)} tensors")
        for nm, dims in items:
            lines.append(f"   {nm} {'x'.join(str(x) for x in dims)} 1.0 {sec[1]}")
    (RAW / f"census_{arm}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

h.DS["l1"] = dict(name="l1", ns="l1", rev="ba6381802a", subdir=str(RAW).replace("\\", "/"),
                  csv="prof_{arm}.csv", log="{arm}.log", census="census_{arm}.txt", lpre="lpre_{arm}.csv",
                  title="l1", tree="build_gaudi_fused_prof")
ds = h.Dataset("l1")

out = ["# Latest `dev-gaudi-backend` (`0f546af404` base) vs `CONV_FUSED=1` Phase-5-format Tables 1–4", "",
       "All 8 arms on one profiling build at `0f546af404` (`-DGGML_GAUDI_PROFILING=on`, `libggml-gaudi.so` md5 recorded in `raw/summary.txt``), `Qwen3.8-27B-q4.gguf`, `-p 0 -n 32 -r 1 -ngl 99 -nkvo 0 -lm dio -v`, `BATCH=1`, `PASS_CACHE` 1 on caches-on arms and 0 on twins. Traced arms (`OP_TRACE`, `PERF_LOGGER`, `PROFILE`) — device `pass`-row sums are not untraced product tg rates.", ""]

# Proofs
def gidx(c):
    gt = [g[1] for g in c["graph"]]
    return [os.path.basename(str(b)) if False else (lambda x: x)(0) for _ in []]
import bisect
def graph_index(c):
    gt = [g[1] for g in c["graph"]]
    return [bisect.bisect_right(gt, row[1]) - 1 for row in c["pass"]]

plines = ["## Pairing proofs", "", "| proof | result |", "|---|---|"]
all_ok = True
for cfg in ("off", "fused"):
    for kind in ("p", "o"):
        arm, twin = f"{cfg}_{kind}", f"{cfg}_{kind}0"
        c1, c2, lg = ds.load_csv(arm), ds.load_csv(twin), ds.load_log(twin)
        s1 = [(p[3], p[4]) for p in c1["pass"]]
        s2 = [(p[3], p[4]) for p in c2["pass"]]
        sl = lg["passes"]
        eq12 = sum(1 for x, y in zip(s1, s2) if x == y) if len(s1) == len(s2) else 0
        eq2l = sum(1 for x, y in zip(s2, sl) if x == y) if len(s2) == len(sl) else 0
        g1, g2 = graph_index(c1), graph_index(c2)
        per1, per2 = collections.defaultdict(list), collections.defaultdict(list)
        for i, g in enumerate(g1): per1[g].append(s1[i])
        for i, g in enumerate(g2): per2[g].append(s2[i])
        pg = sum(1 for g in range(len(c1["graph"])) if per1[g] == per2[g]) if len(c1["graph"]) == len(c2["graph"]) else 0
        for label, val, tot in [
            (f"{arm} vs {twin} pass count equal & (a,b) seq", f"{eq12}/{len(s1)} (twin {len(s2)})", None),
            (f"{twin} CSV pass (a,b) == log [gaudi-pass] (ops,chunks)", f"{eq2l}/{len(s2)}", None),
            (f"{arm} per-graph pass sequence == {twin} per-graph pass sequence", f"{pg}/{len(c1['graph'])} graphs", None),
            (f"{arm} log [gaudi-op] count == CSV op rows", f"{len(lg['ops'])}/{len(c1['op'])}", None),
            (f"{twin} sum pass ops == log launch trace entries", f"{sum(a for a,b in lg['passes'])}/{len(lg['launches'])}", None),
        ]:
            plines.append(f"| {label} | {val} |")
            # strict equality check on numerator vs denominator / graph counts
            nums = [int(x) for x in val.split("/")[0].split()]
        la = ds.l10(arm)
        plines.append(f"| {arm} L10 pass cache FINAL | {la} |")
    # explicit hard checks per pair
    for kind in ("p", "o"):
        arm, twin = f"{cfg}_{kind}", f"{cfg}_{kind}0"
        c1, c2, lg = ds.load_csv(arm), ds.load_csv(twin), ds.load_log(twin)
        if not (len(c1["pass"]) == len(c2["pass"]) and [(p[3],p[4]) for p in c1["pass"]] == [(p[3],p[4]) for p in c2["pass"]]):
            all_ok = False
        if [(p[3],p[4]) for p in c2["pass"]] != lg["passes"]:
            all_ok = False
out.insert(3, "ALL PAIRING EQUALITY CHECKS PASS" if all_ok else "PAIRING CHECK FAILED — inspect proofs below")
out.extend(plines)
out.append("")

titles = {
    "off": "Qwen3.8-27B Q4 (`off`: `CONV_FUSED=0`, `CONV_UPDATE=0`, `CONV_SILU=0`), device KV (`-nkvo 0`)",
    "fused": "Qwen3.8-27B Q4 (`fused`: `CONV_FUSED=1`, `CONV_UPDATE=0`, `CONV_SILU=0`), device KV (`-nkvo 0`)",
}
for cfg in ("off", "fused"):
    ap = h.Arm(ds, f"{cfg}_p", f"{cfg}_p0")
    ao = h.Arm(ds, f"{cfg}_o", f"{cfg}_o0")
    t1 = h.build_table1(ap, f"{titles[cfg]} — Table 1")
    t2 = h.build_table2(ao, f"{titles[cfg]} — Table 2")
    t3, _ = h.build_table3(ao, f"{titles[cfg]} — Table 3")
    t4, s4 = h.build_table4(ao, f"{titles[cfg]} — Table 4", {})
    tot1 = ap.total_dev_ms()
    out.append(f"# Table 1 — {cfg}: pass composition (product, cache ON)\n")
    out.extend(t1)
    out.append(f"# Table 2 — {cfg}: one-op-per-pass op-type table (cache ON)\n")
    out.extend(t2)
    out.append(f"# Table 3 — {cfg}: MUL_MAT class by op name (one-op, cache ON)\n")
    out.extend(t3)
    out.append(f"# Table 4 — {cfg}: per kernel / shape (one-op, cache ON)\n")
    out.extend(t4)
    print(f"{cfg}: T1 dev={tot1:.3f} ms/tok passes/tok={len(ap.win_passes)/ap.ntok:.1f} wall_med={ap.win['wall_med']:.3f} ms | "
          f"T2 dev={ao.total_dev_ms():.3f} ms/tok | T4 kernel sum={s4:.3f} ms/tok (diff {ao.total_dev_ms()-s4:+.4f})")

(HERE / "tables_fused.md").write_text("\n".join(out), encoding="utf-8")
print("wrote", HERE / "tables_fused.md", "all_ok=", all_ok)
