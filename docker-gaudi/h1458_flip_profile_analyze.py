#!/usr/bin/env python3
"""Mechanism counters for the h1458 slot flip profiled pair (diagnosis only).

Reads prof_<arm>_r1.csv + bash_._h1458_flip_arm.sh_prof_<arm>_1.<rev>.log
from run_logs/gaudi/device (or --dir) and prints wall/dev/pass counters,
L10 hits/misses, moe-ids, arena fills, h2d copy counts and size histograms.
"""
import argparse
import bisect
import collections
import csv
import glob
import os
import re
import statistics as st

L10_RE = re.compile(r"L10 pass cache FINAL: (\d+) hits, (\d+) misses \(([0-9.]+) % hit\), (\d+) stored, (\d+) keys")
CEN_RE = re.compile(r"L10 census: (\d+) graphs, submitted (\d+) chunks, (\d+) ops over (\d+) flushes, (\d+) host fills; refused: (.+?) ---")
V2_RE = re.compile(r"L10 pass cache v2: (\d+) graphs, submitted (\d+) chunks, (\d+) ops over (\d+) flushes; refused: (.+?) ---")
BENCH_RE = re.compile(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)")
FAULT_RE = re.compile(r"tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device")
NT = 32


def load_csv(path):
    d = {k: [] for k in ("graph", "pass", "op", "token", "copy")}
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.reader(fh)
        try:
            next(rd)
        except StopIteration:
            return d
        for r in rd:
            if len(r) < 7 or r[0] not in d:
                continue
            try:
                d[r[0]].append((r[1], float(r[2]), float(r[3]), int(float(r[4])), int(float(r[5])), int(float(r[6]))))
            except ValueError:
                continue
    return d


def token_window(d, nt=NT):
    graphs, toks = d["graph"], d["token"]
    ends = [g[1] + g[2] for g in graphs]
    gr = [(bisect.bisect_right(ends, t[1] + 2.0) - 1, t[3] + 1) for t in toks]
    steady = collections.Counter(ng for _, ng in gr[-nt:]).most_common(1)[0][0]
    idx = [i for i in range(len(toks)) if gr[i][1] == steady][-nt:]
    tks = [t[1] for t in toks]
    ints = sorted((tks[i] - tks[i - 1]) / 1000.0 for i in range(idx[0], idx[-1] + 1))
    return dict(idx=idx, steady=steady, wall_med=st.median(ints), wall_mean=sum(ints) / len(ints),
                toks=toks, gr=gr)


def pass_window(d, win):
    gt = [g[1] for g in d["graph"]]
    gi = [bisect.bisect_right(gt, p[1]) - 1 for p in d["pass"]]
    # graph rows in the token window are the last `steady` graphs per token;
    # sum passes belonging to graphs whose start is in the steady window.
    # graph ids covering the steady token window
    g0 = win["gr"][win["idx"][0]][0]
    g1 = win["gr"][win["idx"][-1]][0] + win["gr"][win["idx"][-1]][1]
    wp = [i for i, g in enumerate(gi) if g0 <= g < g1]
    return wp, g0, g1


def copy_state(d):
    res = {}
    for size in (16, 512):
        arr = [r[2] for r in d["copy"] if r[0] == "h2d" and r[3] == size]
        res[size] = (len(arr), st.median(arr) if arr else 0.0)
    return res


def h2d_window(d, win):
    t0 = win["toks"][win["idx"][0] - 1][1] if win["idx"][0] > 0 else win["toks"][win["idx"][0]][1]
    t1 = win["toks"][win["idx"][-1]][1]
    rows = [r for r in d["copy"] if r[0] == "h2d" and t0 <= r[1] <= t1]
    hist = collections.Counter(r[3] for r in rows)
    return len(rows), hist, sum(r[2] for r in rows) / 1000.0


def parse_log(path):
    m = dict(bench={}, knobs={}, l10=None, census=None, v2=[], arena_fills=0, faults=0)
    if not os.path.exists(path):
        return m
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("[gaudi-knobs]"):
                for k, v in re.findall(r"(GGML_GAUDI_[A-Z0-9_]+)=([^\s]+)", line):
                    m["knobs"][k] = v
            mm = L10_RE.search(line)
            if mm:
                m["l10"] = (int(mm.group(1)), int(mm.group(2)), float(mm.group(3)), int(mm.group(4)), int(mm.group(5)))
            mm = V2_RE.search(line)
            if mm:
                ref = {k: int(n) for n, k in re.findall(r"(\d+)\s+([A-Za-z-]+)", mm.group(5))}
                m["v2"].append(ref)
            mm = CEN_RE.search(line)
            if mm:
                ref = {k: int(n) for n, k in re.findall(r"(\d+)\s+([A-Za-z-]+)", mm.group(6))}
                m["census"] = dict(graphs=int(mm.group(1)), chunks=int(mm.group(2)), ops=int(mm.group(3)),
                                   flushes=int(mm.group(4)), host_fills=int(mm.group(5)), refused=ref)
            if "Q4_0 slot arena " in line and "ggml-gaudi:" in line:
                m["arena_fills"] += 1
            if "±" in line and "|" in line:
                clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
                for mm in BENCH_RE.finditer(clean):
                    m["bench"][mm.group(1)] = (float(mm.group(2)), float(mm.group(3)))
            if FAULT_RE.search(line):
                m["faults"] += 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="run_logs/gaudi/device")
    ap.add_argument("--rev", default="1c23f02598")
    args = ap.parse_args()
    D = args.dir
    OUT = os.path.join(D, "h1458_slot_flip")
    print("== profiled pair mechanism counters (35B Q4, -p 512 -n 256 -r 3, profiling build) ==")
    for arm in ("new", "old"):
        csvp = os.path.join(OUT, "prof_%s_r1.csv" % arm)
        logs = sorted(glob.glob(os.path.join(D, "bash_._h1458_flip_prof_arm.sh_prof_%s_1.%s.log" % (arm, args.rev))))
        pr = parse_log(logs[0]) if logs else {}
        if not os.path.exists(csvp):
            print("%s: missing CSV %s" % (arm, csvp))
            continue
        d = load_csv(csvp)
        win = token_window(d)
        wp, g0, g1 = pass_window(d, win)
        dev_ms = sum(d["pass"][i][2] for i in wp) / NT / 1000.0
        cs = copy_state(d)
        hn, hist, hms = h2d_window(d, win)
        census = pr.get("census") or {}
        refused = census.get("refused", {})
        v2 = pr.get("v2", [])
        pre_ref = v2[0].get("moe-ids", 0) if v2 else 0
        tot_ref = refused.get("moe-ids", 0)
        tg = pr.get("bench", {}).get("tg256", (float("nan"), float("nan")))
        pp = pr.get("bench", {}).get("pp512", (float("nan"), float("nan")))
        l10 = pr.get("l10") or (-1, -1, -1.0, -1, -1)
        kn = pr.get("knobs", {})
        print("\narm=%s knob=%s" % (arm, kn.get("GGML_GAUDI_MOE_SLOT_QUANT", "(missing)")))
        print("  tg256=%.4f±%.2f pp512=%.4f±%.2f | wall_med=%.3f ms/tok wall_mean=%.3f | dev=%.3f ms/tok passes/tok=%.1f steady_tokens=%d"
              % (tg[0], tg[1], pp[0], pp[1], win["wall_med"], win["wall_mean"], dev_ms, len(wp) / NT, win["steady"]))
        print("  L10 FINAL hits=%d misses=%d hit%%=%.2f stored=%d keys=%d" % l10)
        print("  census graphs=%s chunks=%s ops=%s flushes=%s host_fills=%s" % (
            census.get("graphs"), census.get("chunks"), census.get("ops"), census.get("flushes"), census.get("host_fills")))
        print("  moe-ids prefill=%d total=%d decode=%d | arena fills=%d faults=%d" % (
            pre_ref, tot_ref, max(0, tot_ref - pre_ref), pr.get("arena_fills", 0), pr.get("faults", 0)))
        print("  copy16 n=%d med=%.2f us | copy512 n=%d med=%.2f us | steady h2d n=%d total_ms=%.2f top_sizes=%s" % (
            cs[16][0], cs[16][1], cs[512][0], cs[512][1], hn, hms, hist.most_common(6)))


if __name__ == "__main__":
    main()
