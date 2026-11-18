#!/usr/bin/env python3
"""tower_ops.py — h502: price the prefill tower's seven CPU ops (card-free).

The tower is the size-7 CPU split of the pp512 graph in
`run_logs/gaudi/device/h442_prof512.2af5e2d14.log` (`## SPLIT #38`, recurring at
#38 + 38k for the 16 full-attention layers). Its ops and output planes at pp512
(recovered from that dump; h482 c1ae0886):

    CONT v_cont       1 MiB (f16)
    MUL_MAT kq       24 MiB (f32)   K[f16] x Q[f32], GQA 4 kv -> 24 q heads
    SOFT_MAX kq      24 MiB (f32)
    MUL_MAT kqv      12 MiB (f32)
    CONT attn_pregate 12 MiB (f32)
    CONT gate        12 MiB (f32)
    SIGMOID gate     12 MiB (f32)

There is no per-CPU-op span in the profile, so this tool rebuilds each op as a
standalone `test-backend-ops` generic-op case (see `test_generic_op` /
`make_test_cases_from_file`) at the tower shape for a column count n, and the
perf mode times it on the CPU backend.

Shapes are parameterised by n (columns/tokens) so the ladder runs at the three
recorded scales (32 / 128 / 512). Output plane sizes are printed so a generated
file can be checked against the dump before it is trusted.

Usage:
    python -I tower_ops.py gen --scales 32 128 512 --outdir .
    python -I tower_ops.py parse <perf-log> ...      # -> per-op us, per-tower sum
    python -I tower_ops.py manifest                  # shapes + plane bytes

The generic-op test-file line format (make_test_cases_from_file):
    op type ne0 ne1 ne2 ne3 n_params p... n_src {src_type ne0..3 nb0..3} name
"""

import argparse
import json
import re
import struct
import sys

# ---- enums, from ggml.h @ 879df48fc (comments stripped when counting) -------
F32, F16 = 0, 1
MUL_MAT, CONT, SOFT_MAX, UNARY = 29, 35, 46, 92
SIGMOID = 7

# ---- Qwen3.8-27B full-attention geometry (log header, h442) -----------------
HEAD_DIM = 256     # attention.key_length
N_HEAD = 24        # attention.head_count
N_HEAD_KV = 4      # attention.head_count_kv
GATE_DIM = 6144    # N_HEAD * HEAD_DIM: the half of Qcur_full the gate copies
SCALE = 1.0 / (HEAD_DIM ** 0.5)   # softmax scale in the non-FA path
N_TOWERS = 16      # full-attention layers (3,7,...,63) at pp512
RESIDUAL_MS = 250.71  # h482: CPU residual, host - d2h, 16 towers

TYPE_SIZE = {F32: 4, F16: 2}


def f32bits(x):
    return struct.unpack("<i", struct.pack("<f", x))[0]


def contiguous_nb(type_size, ne):
    b0 = type_size
    b1 = b0 * ne[0]
    b2 = b1 * ne[1]
    b3 = b2 * ne[2]
    return [b0, b1, b2, b3]


def src(type_, ne):
    return type_, list(ne), contiguous_nb(TYPE_SIZE[type_], ne)


def nbytes(type_size, ne):
    n = 1
    for d in ne:
        n *= d
    return n * type_size


def line(op, out_type, out_ne, params, srcs, name):
    parts = [str(op), str(out_type)]
    parts += [str(d) for d in out_ne]
    parts.append(str(len(params)))
    parts += [str(p) for p in params]
    parts.append(str(len(srcs)))
    for type_size, ne, nb in srcs:
        parts.append(str(type_size))
        parts += [str(d) for d in ne]
        parts += [str(d) for d in nb]
    parts.append(name)
    return " ".join(parts)


def tower(n):
    """The seven tower ops at column count n. Returns [(label, line, out_bytes)]."""
    hd, H, KV, G = HEAD_DIM, N_HEAD, N_HEAD_KV, GATE_DIM
    cases = []

    # 1 CONT v_cont: cache_v view -> contiguous, f16 [hd, KV, n]
    ne = [hd, KV, n, 1]
    cases.append(("CONT v_cont", line(CONT, F16, ne, [], [src(F16, ne)], "cont_v_cont"),
                  nbytes(2, ne)))
    # 2 MUL_MAT kq: K[f16 hd,n,KV] x Q[f32 hd,n,H] -> [n, n, H] f32
    out = [n, n, H, 1]
    cases.append(("MUL_MAT kq", line(MUL_MAT, F32, out, [],
                  [src(F16, [hd, n, KV, 1]), src(F32, [hd, n, H, 1])], "mul_mat_kq"),
                  nbytes(4, out)))
    # 3 SOFT_MAX over ne0=n, with the [n,n] f32 causal mask
    cases.append(("SOFT_MAX kq", line(SOFT_MAX, F32, out, [f32bits(SCALE), 0],
                  [src(F32, out), src(F32, [n, n, 1, 1])], "soft_max_kq"),
                  nbytes(4, out)))
    # 4 MUL_MAT kqv: v_cont[f16 n,hd,KV] x softmax[f32 n,n,H] -> [hd, n, H] f32
    out4 = [hd, n, H, 1]
    cases.append(("MUL_MAT kqv", line(MUL_MAT, F32, out4, [],
                  [src(F16, [n, hd, KV, 1]), src(F32, [n, n, H, 1])], "mul_mat_kqv"),
                  nbytes(4, out4)))
    # 5 CONT attn_pregate: kqv permuted view -> contiguous
    cases.append(("CONT attn_pregate", line(CONT, F32, out4, [], [src(F32, out4)],
                  "cont_attn_pregate"), nbytes(4, out4)))
    # 6 CONT gate_reshaped: Qcur_full half -> contiguous, [G, n] f32
    outg = [G, n, 1, 1]
    cases.append(("CONT gate", line(CONT, F32, outg, [], [src(F32, outg)],
                  "cont_gate_reshaped"), nbytes(4, outg)))
    # 7 SIGMOID gate
    cases.append(("SIGMOID", line(UNARY, F32, outg, [SIGMOID], [src(F32, outg)],
                  "sigmoid_gate"), nbytes(4, outg)))
    return cases


def check_scale(names, cases, scale):
    """Sanity: the pp512 planes must match the dump's 1/24/24/12/12/12/12 MiB."""
    expect = {32: [64 << 10, 96 << 10, 96 << 10, 768 << 10, 768 << 10, 768 << 10, 768 << 10],
              128: [256 << 10, 1536 << 10, 1536 << 10, 3 << 20, 3 << 20, 3 << 20, 3 << 20],
              512: [1 << 20, 24 << 20, 24 << 20, 12 << 20, 12 << 20, 12 << 20, 12 << 20]}
    if scale not in expect:
        return
    got = [b for _, _, b in cases]
    for nm, e, g in zip(names, expect[scale], got):
        if e != g:
            print(f"  !! {nm}: plane {g} != dump {e}", file=sys.stderr)


ROW_RE = re.compile(r"^\s*([A-Z_0-9]+)\((.*?)\):.*?\s+(\d+)\s+runs\s+-\s+([0-9.]+)\s+us/run")
MARK_RE = re.compile(r"pp(\d+)")


def parse_logs(paths):
    """Rows from one or more perf logs. The scale is taken from a `ppN` marker
    line (e.g. `###=== pp512 ===`) when present, else from the file name."""
    rows = []
    for path in paths:
        scale = None
        fm = MARK_RE.search(path)
        if fm:
            scale = int(fm.group(1))
        with open(path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if "pp" in ln and "===" in ln:
                    mm = MARK_RE.search(ln)
                    if mm:
                        scale = int(mm.group(1))
                        continue
                m = ROW_RE.match(ln)
                if not m:
                    continue
                op, vars_, runs, us = m.group(1), m.group(2), int(m.group(3)), float(m.group(4))
                name = ""
                nm = re.search(r"name=([A-Za-z0-9_]+)", vars_)
                if nm:
                    name = nm.group(1)
                rows.append({"op": op, "name": name, "runs": runs, "us": us,
                             "scale": scale or 0, "file": path})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="write one test file per scale")
    g.add_argument("--scales", type=int, nargs="+", default=[32, 128, 512])
    g.add_argument("--outdir", default=".")
    g.add_argument("--strided-cont", action="store_true",
                   help="(reserved) make CONT sources non-contiguous")

    m = sub.add_parser("manifest", help="print shapes and plane bytes")
    m.add_argument("--scales", type=int, nargs="+", default=[32, 128, 512])

    p = sub.add_parser("parse", help="parse perf logs and report")
    p.add_argument("logs", nargs="+")

    a = ap.parse_args(argv)

    if a.cmd == "gen":
        for scale in a.scales:
            cases = tower(scale)
            check_scale([c[0] for c in cases], cases, scale)
            path = f"{a.outdir}/tower_pp{scale}.txt"
            with open(path, "w", encoding="utf-8") as f:
                for _, ln, _ in cases:
                    f.write(ln + "\n")
            tot = sum(b for _, _, b in cases)
            print(f"{path}: {len(cases)} ops, {tot/1048576:.2f} MiB out/plane-total")
        return 0

    if a.cmd == "manifest":
        for scale in a.scales:
            print(f"== n={scale} ==")
            for nm, _, b in tower(scale):
                print(f"  {nm:20s} out {b/1048576:8.3f} MiB")
        return 0

    if a.cmd == "parse":
        rows = parse_logs(a.logs)
        if not rows:
            print("no perf rows parsed", file=sys.stderr)
            return 1
        # group by scale parsed from the file name tower_ppN
        per = {}
        for r in rows:
            per.setdefault(r["scale"], []).append(r)
        out = {"towers": N_TOWERS, "residual_ms": RESIDUAL_MS, "scales": {}}
        for scale in sorted(per):
            rs = per[scale]
            tot = sum(r["us"] for r in rs)
            print(f"== n={scale}: {len(rs)} ops, per-tower sum {tot/1000:.3f} ms ==")
            for r in rs:
                share = 100.0 * r["us"] / tot if tot else 0.0
                print(f"  {r['op']:10s} {r['name']:18s} {r['us']:10.2f} us  {share:5.1f} %")
            if scale == 512:
                total_ms = tot * N_TOWERS / 1000.0
                err = 100.0 * (total_ms - RESIDUAL_MS) / RESIDUAL_MS
                print(f"  SUM x{N_TOWERS} = {total_ms:.2f} ms vs {RESIDUAL_MS:.2f} ms "
                      f"({err:+.1f} %)")
                out["scales"]["512"] = {"per_tower_ms": tot / 1000.0,
                                        "total_ms": total_ms, "err_pct": err,
                                        "ops": [{k: r[k] for k in ("op", "name", "us")} for r in rs]}
            else:
                out["scales"][str(scale)] = {"per_tower_ms": tot / 1000.0,
                                             "ops": [{k: r[k] for k in ("op", "name", "us")} for r in rs]}
        print(json.dumps(out, indent=1))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
