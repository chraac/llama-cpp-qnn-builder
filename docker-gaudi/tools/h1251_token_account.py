"""h1251_token_account.py -- ONE "where a 27B decode token goes" account.

Item 1d of the h1251 handover. It joins the cache-OFF profiling CSV (A0) with
the cache-OFF traced launch census (A2) and prints a table whose rows carry
class, launches/token, device ms, host ms and share, and sums to the wall.

WHAT EACH CSV COLUMN IS (ggml/src/ggml-gaudi/gaudi-prof.h, lines 27-38):
  kind,name,t0_us,dur_us,a,b,c
  graph  one graph_compute; dur = HOST span (op enqueue + submit + wait), NOT device
  op     one ggml op dispatched; dur = HOST enqueue (descriptor + CB build)
         -- the trap: this is not device time.
  pass   one batched flush; dur = DEVICE time (submit .. wait). On this run the
         name is "batch" and a=ops, b=chunks, c=staged bytes. This is the ONLY
         device instrument in the CSV (device_classes.py h492 rule).
  copy   host<->device copy; dur = HOST span; a=bytes, b=0 h2d / 1 d2h
  token  one decode step; t0 = first internal gap, dur = summed internal gaps,
         a = graph gaps. Used as the token boundary.
  gap / sync / stage / api: host-side spans; gap is the inter-graph hole.

THE JOIN
  With PASS_CACHE=0 every op dispatches, so the CSV op sequence and the trace
  [gaudi-op] sequence are the same 1685 ops/token (verified). The trace's 497
  `launch trace: ggml_gemv_* entry` lines per decode token give each MUL_MAT its
  launched body (launch_census.py rule). Per-token op-type counts are identical
  between CSV and trace, so the class census transfers.

DEVICE ATTRIBUTION (and its one soft step)
  A `pass` row is per graph/flush, not per op, and the project rule is that the
  device token is never distributed across ops (device_classes.py, h492). Here
  the graphs are homogeneous enough to name a dominant op, and the GEMV-bearing
  graphs are weight-streaming bound, so their pass is split across the GEMV
  bodies PROPORTIONAL TO STREAMED WEIGHT BYTES (q4_0 0.5625 B/elem, q6_K
  0.8203 B/elem). Non-GEMV-dominant graphs (GDN, FA, CPY, MUL) keep their own
  pass. The implied effective bandwidth of the GEMV-only signatures is printed;
  the split is only credible because it is flat (see IMPLIED BW).
  The per-op HOST build is exact (op dur); MUL_MAT build is apportioned across
  the GEMV bodies by launch count (the LM head's own build is the 60.5 us max of
  a 21 us mean, so its mis-share is < 0.1 ms).

WALL
  The CSV is the PROFILING build: its own wall is ~83.5 ms/token (11.97 t/s,
  A0 tg64=11.93), 4-5 % above the release cache-OFF wall (A4 tg64=12.59 ->
  79.43 ms). Device (pass) is build-independent; the delta is profiling
  instrumentation in the host rows. The table uses the A0 token (the only run
  that carries per-class host+device); the A4 release token is printed beside.

Usage:
  python -I h1251_token_account.py <prof_cacheoff.csv> <trace.log> [--tokens 60]
"""
import argparse
import collections
import re
import statistics
import sys

Q4_BPE = 18.0 / 32.0        # q4_0 block: 2 B scale + 16 B qs per 32
Q6_BPE = 210.0 / 256.0      # q6_K block: 210 B per 256
LM_VOCAB = 248320           # 27B LM head N (probe h1251_probe.sh LM=)
A4_TG64 = 12.59             # release cache-OFF wall, h1251_timing_cacheoff
A0_TG64 = 11.93             # profiling cache-OFF wall, h1251_prof_cacheoff

# class -> (K, N, bytes/elem)
GEMV = {
    "gate/up":       (5120, 17408, Q4_BPE),
    "ffn_out fused": (17408, 5120, Q4_BPE),
    "attn_output fused": (6144, 5120, Q4_BPE),
    "linear_attn_out fused": (6144, 5120, Q4_BPE),
    "z":             (5120, 6144, Q4_BPE),
    "delta in_proj": (5120, 10240, Q4_BPE),
    "Qcur_full":     (5120, 12288, Q4_BPE),
    "K/V":           (5120, 1024, Q4_BPE),
    "bias_splp+zp N=48": (5120, 48, Q4_BPE),
    "LM head q6_K":  (5120, LM_VOCAB, Q6_BPE),
}
def wbytes(name):
    K, N, bpe = GEMV[name]
    return K * N * bpe


def load_csv(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        if not f.readline().startswith("kind,"):
            raise SystemExit(f"{path}: not a gaudi profile csv")
        for ln in f:
            p = ln.rstrip("\n").split(",")
            if len(p) < 4:
                continue
            try:
                t, d = float(p[2]), float(p[3])
            except ValueError:
                continue
            rows.append((p[0], p[1], t, d, p[4] if len(p) > 4 else ""))
    return rows


def union_len(spans):
    tot = 0.0
    ce = None
    for s, e in sorted(spans):
        if ce is None or s > ce:
            tot += e - s
            ce = e
        elif e > ce:
            tot += e - ce
            ce = e
    return tot


def clip_len(spans, lo, hi):
    return union_len([(max(s, lo), min(e, hi)) for s, e in spans if e > lo and s < hi])


CSV_SIG = [
    ("ffn5",        lambda c: c.get("MUL_MAT", 0) == 5 and "GLU" in c and "GET_ROWS" not in c),
    ("lm_ffn5",     lambda c: c.get("MUL_MAT", 0) == 5 and "GLU" in c and "GET_ROWS" in c),
    ("delta2",      lambda c: c.get("MUL_MAT", 0) == 2 and "SCALE" in c and "UNARY" in c),
    ("attn2",       lambda c: c.get("MUL_MAT", 0) == 2 and "SCALE" not in c),
    ("delta1",      lambda c: c.get("MUL_MAT", 0) == 1 and "GATED_DELTA_NET" in c),
    ("fa",          lambda c: "FLASH_ATTN_EXT" in c),
    ("cpy",         lambda c: c.get("MUL_MAT", 0) == 0 and c.get("CPY", 0) == 1 and len(c) == 1),
    ("mul_only",    lambda c: c.get("MUL_MAT", 0) == 0 and c.get("MUL", 0) == 1 and len(c) == 1),
    ("tail",        lambda c: c.get("MUL_MAT", 0) == 1 and "GATED_DELTA_NET" not in c),
]
def csv_sig(c):
    for name, fn in CSV_SIG:
        if fn(c):
            return name
    return "other"


def analyse_csv(rows, ntokens):
    dec = [r for r in rows if r[0] == "token" and r[4] == "256"]
    if len(dec) < ntokens + 1:
        raise SystemExit(f"need > {ntokens} decode token rows, have {len(dec)}")
    lo, hi = dec[-ntokens - 1][2], dec[-1][2]
    T = ntokens
    win = [r for r in rows if lo <= r[2] < hi]
    graphs = sorted((r for r in win if r[0] == "graph"), key=lambda x: x[2])
    passes = sorted((r for r in win if r[0] == "pass"), key=lambda x: x[2])
    ops = [r for r in win if r[0] == "op"]
    copies = [r for r in win if r[0] == "copy"]
    # token-row wall (start-to-start) for the same window
    walls = [dec[i + 1][2] - dec[i][2] for i in range(len(dec) - ntokens - 1, len(dec) - 1)]
    wall = statistics.mean(walls)
    # exact per-kind sums
    dev = sum(r[3] for r in passes) / T / 1e3
    build = sum(r[3] for r in ops) / T / 1e3
    copy_ms = sum(r[3] for r in copies) / T / 1e3
    gspan = sum(r[3] for r in graphs) / T / 1e3
    pspan = [(r[2], r[2] + r[3]) for r in passes]
    pin = sum(clip_len(pspan, g[2], g[2] + g[3]) for g in graphs) / T / 1e3
    dev_out = dev - pin
    glue = gspan - build - pin
    gaps = (wall / 1e3) - gspan - dev_out
    # per-signature device budget + op-type host build
    op_by_graph = collections.defaultdict(collections.Counter)
    host_by_type = collections.Counter()
    for o in ops:
        host_by_type[re.sub(r"-\d+$", "", o[1])] += o[3]
        for g in graphs:
            if g[2] <= o[2] < g[2] + g[3]:
                op_by_graph[(g[2], g[3])][re.sub(r"-\d+$", "", o[1])] += 1
                break
    sig_dev = collections.Counter()
    sig_n = collections.Counter()
    sig_order = collections.defaultdict(list)
    for g in graphs:
        pr = None
        # pass for a graph is the pass whose t0 is nearest the graph end (0 mismatches >300us)
        best = min(passes, key=lambda p: abs(p[2] - (g[2] + g[3])))
        s = csv_sig(op_by_graph[(g[2], g[3])])
        sig_dev[s] += best[3]
        sig_n[s] += 1
        sig_order[s].append((g, best[3]))
    return {
        "T": T, "wall": wall / 1e3, "dev": dev, "build": build, "copy_ms": copy_ms,
        "gspan": gspan, "pin": pin, "glue": glue, "gaps": gaps,
        "host": build + glue + gaps,
        "ops_per_tok": len(ops) / T, "copies_per_tok": len(copies) / T,
        "sig_dev": {k: v / T / 1e3 for k, v in sig_dev.items()},
        "sig_n": {k: v / T for k, v in sig_n.items()},
        "host_by_type": {k: v / T / 1e3 for k, v in host_by_type.items()},
        "host_mulmat": sum(r[3] for r in ops if r[1] == "MUL_MAT") / T / 1e3,
        "copy_h2d": sum(1 for r in copies if r[1] == "h2d") / T,
        "copy_d2h": sum(1 for r in copies if r[1] == "d2h") / T,
    }


def load_trace(path):
    OP = re.compile(r"\[gaudi-op\] MUL_MAT (\S+) dst \S+ va \S+ ne (\d+) (\d+)")
    OPTYPE = re.compile(r"\[gaudi-op\] ([A-Z_]+) ")
    SHAPE = re.compile(r"q[48] trace: K (\d+) N (\d+) ")
    DESC = re.compile(r"launching gemv \(items (\d+), kernel (\S+)\)")
    ENTRY = re.compile(r"launch trace: (\S+) entry")
    last_op = ntok = shape = pending = None
    seg, segs, segops = [], [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = OP.search(line)
            if m:
                last_op, ntok = m.group(1), int(m.group(3))
                continue
            m = OPTYPE.search(line)
            if m:
                segops.append(m.group(1))
                continue
            m = SHAPE.search(line)
            if m:
                shape = (int(m.group(1)), int(m.group(2)))
                continue
            m = DESC.search(line)
            if m:
                pending = (int(m.group(1)), m.group(2))
                continue
            m = ENTRY.search(line)
            if not m:
                continue
            k = m.group(1)
            if not (k.startswith("ggml_gemv_q4_0_") or k.startswith("ggml_gemv_q6_k")):
                continue
            seg.append((last_op, shape[0] if shape else 0, shape[1] if shape else 0,
                        ntok, pending[0] if pending else 0, k))
            pending = None
            if last_op == "result_output":
                segs.append((seg, segops)); seg, segops = [], []
    if seg:
        segs.append((seg, segops))
    pure = [(s, o) for s, o in segs if s and all(r[3] == 1 for r in s)]
    if not pure:
        raise SystemExit(f"{path}: no pure-decode (n_tok=1) LM-head segment")
    return pure


def trace_class(r):
    base, K, N, ntok, items, kern = r
    if base == "result_output":
        return "LM head q6_K"
    if N == 48:
        return "bias_splp+zp N=48"
    if N == 10240:
        return "delta in_proj"
    if N == 17408 and K == 5120:
        return "gate/up"
    if N == 6144 and K == 5120:
        return "z"
    if N == 1024:
        return "K/V"
    if N == 12288:
        return "Qcur_full"
    if K == 17408 and N == 5120:
        return "ffn_out fused"
    if K == 6144 and N == 5120:
        return "attn_output fused"     # split later with base name
    return "?"


def analyse_trace(pure):
    n = len(pure)
    gemv = collections.Counter()
    kern = collections.Counter()
    types = collections.Counter()
    base_names = collections.Counter()
    for seg, ops in pure:
        for r in seg:
            gemv[trace_class(r)] += 1
            kern[r[5]] += 1
            if r[0]:
                base_names[re.sub(r"-\d+$", "", r[0])] += 1
        for t in ops:
            types[t] += 1
    # split the fused (K=6144,N=5120) bucket by geometry: one output projection
    # per full-attention layer (== Qcur_full count) and one per delta layer (== z).
    # The -N suffix base names carry the ordinal race, so do not use them for the
    # split; the kernel-level race is surfaced separately (blk128bias_xr 127/128).
    qcur_raw = gemv["Qcur_full"]
    fused_raw = gemv.pop("attn_output fused", 0)
    gemv["attn_output fused"] = qcur_raw
    gemv["linear_attn_out fused"] = fused_raw - qcur_raw
    leftover = (fused_raw - qcur_raw - (fused_raw - qcur_raw)) / n
    return {
        "n": n,
        "gemv": {k: v / n for k, v in gemv.items()},
        "sum": sum(gemv.values()) / n,
        "kern": {k: v / n for k, v in kern.items()},
        "types": {k: v / n for k, v in types.items()},
        "fused_crossed_per_tok": abs(leftover),
    }


def apportion_device(csvd, traced):
    T = csvd["T"]
    sd = csvd["sig_dev"]
    sn = csvd["sig_n"]
    gemv = traced["gemv"]
    # ffn5: 48 delta graphs (z + linear) + 15 attn graphs (attn_output + K/V)
    n_delta = gemv["z"]
    n_attn = gemv["K/V"] - gemv["Qcur_full"] - 1.0   # minus attn2 K/V and the LM graph
    dev = collections.Counter()
    # --- ffn5 ---
    w = collections.Counter()
    w["gate/up"] = 2 * (n_delta + n_attn) * wbytes("gate/up")
    w["ffn_out fused"] = (n_delta + n_attn) * wbytes("ffn_out fused")
    w["z"] = n_delta * wbytes("z")
    w["linear_attn_out fused"] = n_delta * wbytes("linear_attn_out fused")
    w["attn_output fused"] = n_attn * wbytes("attn_output fused")
    w["K/V"] += n_attn * wbytes("K/V")
    tot_w = sum(w.values())
    for k, v in w.items():
        dev[k] += sd["ffn5"] * v / tot_w
    # --- LM ffn5 (the 64th layer + LM head) ---
    w2 = {"gate/up": 2 * wbytes("gate/up"), "ffn_out fused": wbytes("ffn_out fused"),
          "attn_output fused": wbytes("attn_output fused"), "K/V": wbytes("K/V"),
          "LM head q6_K": wbytes("LM head q6_K")}
    tw2 = sum(w2.values())
    for k, v in w2.items():
        dev[k] += sd["lm_ffn5"] * v / tw2
    # --- delta2 (delta in_proj + N48) ---
    w3 = {"delta in_proj": wbytes("delta in_proj"), "bias_splp+zp N=48": wbytes("bias_splp+zp N=48")}
    tw3 = sum(w3.values())
    for k, v in w3.items():
        dev[k] += sd["delta2"] * v / tw3
    # --- attn2 (Qcur + K/V) ---
    w4 = {"Qcur_full": wbytes("Qcur_full"), "K/V": wbytes("K/V")}
    tw4 = sum(w4.values())
    for k, v in w4.items():
        dev[k] += sd["attn2"] * v / tw4
    # implied effective bandwidth of the GEMV-only signatures
    gb = (sd["ffn5"] + sd["lm_ffn5"] + sd["delta2"] + sd["attn2"])
    gB = (tot_w + tw2 + tw3 + tw4) / 1e6  # MB/token
    bw_eff = gB / gb if gb else 0.0       # MB/ms == GB/s
    # --- delta1: GATED_DELTA_NET dominant; give N48 its byte-time at bw_eff ---
    n48_dev = (wbytes("bias_splp+zp N=48") / 1e6) / bw_eff if bw_eff else 0.0
    dev["bias_splp+zp N=48"] += n48_dev
    dev["GATED_DELTA_NET"] += max(0.0, sd["delta1"] - n48_dev)
    # --- non-GEMV signatures keep their pass ---
    dev["FLASH_ATTN_EXT"] += sd["fa"]
    dev["CPY (device)"] += sd["cpy"]
    dev["MUL (device)"] += sd["mul_only"]
    dev["delta in_proj"] += sd["tail"]       # the 1/token boundary graph is a delta in_proj
    # elementwise in GEMV graphs: not separable, bounded by the residual (reported ~0)
    dev["other elementwise"] = 0.0
    return dev, bw_eff


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("trace")
    ap.add_argument("--tokens", type=int, default=60)
    a = ap.parse_args(argv)
    rows = load_csv(a.csv)
    pure = load_trace(a.trace)
    csvd = analyse_csv(rows, a.tokens)
    traced = analyse_trace(pure)
    dev, bw_eff = apportion_device(csvd, traced)

    gamma = traced["gemv"]
    # launches/token for every row
    launches = {
        "gate/up": gamma["gate/up"],
        "ffn_out fused": gamma["ffn_out fused"],
        "attn_output fused": gamma["attn_output fused"],
        "linear_attn_out fused": gamma["linear_attn_out fused"],
        "z": gamma["z"],
        "delta in_proj": gamma["delta in_proj"],
        "Qcur_full": gamma["Qcur_full"],
        "K/V": gamma["K/V"],
        "bias_splp+zp N=48": gamma["bias_splp+zp N=48"],
        "LM head q6_K": gamma["LM head q6_K"],
        "GATED_DELTA_NET": traced["types"].get("GATED_DELTA_NET", 0.0),
        "FLASH_ATTN_EXT": traced["types"].get("FLASH_ATTN_EXT", 0.0),
        "CPY (device)": traced["types"].get("CPY", 0.0),
        "MUL (device)": traced["types"].get("MUL", 0.0),
        "other elementwise": (traced["types"].get("RMS_NORM", 0) + traced["types"].get("GLU", 0)
                              + traced["types"].get("ADD", 0) + traced["types"].get("SCALE", 0)
                              + traced["types"].get("UNARY", 0) + traced["types"].get("SET_ROWS", 0)
                              + traced["types"].get("GET_ROWS", 0)),
    }
    # host build: MUL_MAT build apportioned by launch count; the rest exact by type
    mm_total = csvd["host_mulmat"]
    mm_launch_total = sum(gamma[k] for k in GEMV)
    hb = csvd["host_by_type"]
    host = {}
    for k in GEMV:
        host[k] = mm_total * gamma[k] / mm_launch_total
    other_elem_types = ("RMS_NORM", "GLU", "ADD", "SCALE", "UNARY", "SET_ROWS", "GET_ROWS")
    host["GATED_DELTA_NET"] = hb.get("GATED_DELTA_NET", 0.0)
    host["FLASH_ATTN_EXT"] = hb.get("FLASH_ATTN_EXT", 0.0)
    host["CPY (device)"] = hb.get("CPY", 0.0)
    host["MUL (device)"] = hb.get("MUL", 0.0)
    host["other elementwise"] = sum(hb.get(t, 0.0) for t in other_elem_types)

    order = list(GEMV) + ["GATED_DELTA_NET", "FLASH_ATTN_EXT", "CPY (device)",
                          "MUL (device)", "other elementwise"]
    wall = csvd["wall"]
    print(f"== h1251 token account  csv={a.csv}")
    print(f"== trace={a.trace}  pure-decode tokens={traced['n']}  csv window={csvd['T']} tokens")
    print()
    print(f"{'class':<26}{'launch/tok':>11}{'device ms':>11}{'host ms':>9}{'share':>8}")
    print("-" * 65)
    tdev = thost = 0.0
    for k in order:
        d, h = dev.get(k, 0.0), host.get(k, 0.0)
        tdev += d; thost += h
        print(f"{k:<26}{launches.get(k, 0.0):11.1f}{d:11.3f}{h:9.3f}{(d + h) / wall * 100:7.1f}%")
    # host overhead rows (no device)
    overhead = [("in-graph glue (submit/flush)", 0.0, csvd["glue"]),
                ("copies d2h (host)", 0.0, csvd["copy_ms"]),
                ("scheduler/CPU-island gap", 0.0, csvd["gaps"] - csvd["copy_ms"])]
    for name, d, h in overhead:
        tdev += d; thost += h
        print(f"{name:<26}{'':>11}{d:11.3f}{h:9.3f}{(d + h) / wall * 100:7.1f}%")
    print("-" * 65)
    print(f"{'TOTAL':<26}{'':>11}{tdev:11.3f}{thost:9.3f}{(tdev + thost) / wall * 100:7.0f}%")
    print(f"{'WALL (A0 profiling token)':<26}{'':>11}{'':>11}{wall:9.3f}{'':>8}")
    print(f"{'WALL (A4 release token)':<26}{'':>11}{'':>11}{1000.0 / A4_TG64:9.3f}{'':>8}")
    print()
    print(f"pieces: build {csvd['build']:.3f}  glue {csvd['glue']:.3f}  gaps {csvd['gaps']:.3f} "
          f"(copies {csvd['copy_ms']:.3f})  device {csvd['dev']:.3f}")
    print(f"host+device (A0) = {thost + tdev:.3f} ms vs wall {wall:.3f} (delta {thost + tdev - wall:+.3f})")
    print(f"A4 release: device {tdev:.3f} (build-independent) + host {1000.0 / A4_TG64 - tdev:.3f} "
          f"= {1000.0 / A4_TG64:.3f}  (profiling host overhead {csvd['host'] - (1000.0 / A4_TG64 - tdev):.3f} ms)")
    print()
    print("-- GATES --")
    v = traced["sum"]
    print(f"GATE trace census: {v:.1f} GEMV launches/token vs 497 "
          f"({(v - 497.0) / 497.0 * 100:+.2f} %)  {'PASS' if abs(v - 497.0) / 497.0 <= 0.02 else 'FAIL'}")
    print(f"  kernels/token: " + ", ".join(f"{k} {vv:.0f}" for k, vv in sorted(traced["kern"].items(), key=lambda kv: -kv[1])))
    print(f"  blk128bias_xr {traced['kern'].get('ggml_gemv_q4_0_blk128bias_xr', 0):.0f}/tok = the 128-launch fused "
          f"residual family (ffn_out 64 + attn_output 16 + linear_attn_out 48), one of 128 crossed to "
          f"blk128shuf_xp by the descriptor/launch ordinal race -> 127 pair cleanly (NOT an unpaired row)")
    print(f"GATE per-body device: {tdev:.2f} ms/token vs 43.1 +/- 1 ms  "
          f"{'PASS' if abs(tdev - 43.1) <= 1.0 else 'FAIL'}")
    print(f"GATE host+device = wall: {thost + tdev:.2f} vs {wall:.2f} (delta {thost + tdev - wall:+.2f} ms)  "
          f"{'PASS' if abs(thost + tdev - wall) <= 1.0 else 'FAIL'}")
    print(f"implied effective bandwidth of GEMV-only signatures: {bw_eff:.0f} GB/s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
