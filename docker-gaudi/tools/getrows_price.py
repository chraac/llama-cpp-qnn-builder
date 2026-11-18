#!/usr/bin/env python3
"""h493 - join the per-token GET_ROWS op rows and decide what they price.

The ggml-gaudi profiler (GGML_GAUDI_PROFILE=<csv>) records one `op` row per
ggml op *dispatched to the Gaudi backend*. The 98 per-token one-row CPU state
gathers (cache_r/cache_s, dst = CPU) are dispatched to the CPU backend and
therefore have NO `op` row. The two GET_ROWS `op` rows that DO appear per token
are the Gaudi *output* gathers (node #3788/#3789: attn_output-63 / l_out-62 by
out_ids) - the same two gathers whose ~22-28 us host cost the old
"98 x ~25-28 us ~ 2.4 ms" estimate extrapolated to the whole class.

The tool does the join honestly: it maps op GET_ROWS rows to tokens by
`t0_us`/`dur_us`, sums per token (never whole-run / tokens), and cross-checks
the row population against the sched dump's CPU-vs-GAUDI GET_ROWS census. It
reports a lower bound only when the op rows cover the *right* population; when
they cover a disjoint population it reports "not measured" for the 98.

Usage:
  getrows_price.py <profile.csv> [--log <sched-dump.log>] [--census 98]
                                  [--token-ms 112.23] [--gap-us 1000]
"""

import argparse
import collections
import csv
import re
import statistics
import sys

SPLIT_RE = re.compile(r"^## SPLIT #\d+: (\w+) #")


def load_get_rows(path):
    """Return [(t0_us, dur_us)] for kind==op, name==GET_ROWS, sorted by t0."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for x in csv.DictReader(f):
            if x.get("kind") == "op" and x.get("name") == "GET_ROWS":
                rows.append((float(x["t0_us"]), float(x["dur_us"])))
    rows.sort()
    return rows


def cluster_tokens(rows, gap_us, steady_reset_us=1_000_000.0):
    """Group rows into per-token clusters; return (clusters, steady_start).

    A new token starts when the gap to the previous GET_ROWS row exceeds
    `gap_us` (intra-token rows are tens of us apart; neighbouring tokens are
    ~100 ms apart). A gap >= `steady_reset_us` marks a load/prefill break; the
    steady slice is everything after the last such break.
    """
    if not rows:
        return [], 0
    clusters = [[rows[0]]]
    reset_idx = 0
    for prev, cur in zip(rows, rows[1:]):
        gap = cur[0] - prev[0]
        if gap > gap_us:
            clusters.append([cur])
            if gap >= steady_reset_us:
                reset_idx = len(clusters) - 1
        else:
            clusters[-1].append(cur)
    return clusters, reset_idx


def parse_census(log_path):
    """Per-graph GET_ROWS counts by split backend + the GAUDI node lines.

    Returns (backend_counts, per_graph_by_backend, gaudi_lines, graphs).
    """
    per_graph = collections.defaultdict(lambda: collections.Counter())
    gaudi_lines = []
    cur = None
    graph = -1
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("graph_reserve: reserving a graph"):
                graph += 1
            m = SPLIT_RE.match(line)
            if m:
                cur = m.group(1)
                continue
            if "(  GET_ROWS)" in line and cur:
                per_graph[cur][graph] += 1
                if cur == "GAUDI" and len(gaudi_lines) < 4:
                    gaudi_lines.append(line.strip())
    totals = {be: sum(c.values()) for be, c in per_graph.items()}
    return totals, per_graph, gaudi_lines, graph + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--log", help="sched-dump log for the CPU/GAUDI GET_ROWS census")
    ap.add_argument("--census", type=int, default=98, help="GET_ROWS per token (h479)")
    ap.add_argument("--token-ms", type=float, default=112.23, help="shipped token (h445 clean)")
    ap.add_argument("--gap-us", type=float, default=1000.0, help="token gap threshold")
    args = ap.parse_args()

    rows = load_get_rows(args.csv)
    print(f"profile        {args.csv}")
    print(f"GET_ROWS op rows (whole run)  {len(rows)}")
    if not rows:
        print("verdict        NOT MEASURED - no GET_ROWS op rows")
        return 1

    whole = sum(d for _, d in rows)
    print(f"whole-run sum  {whole:.1f} us over {len(rows)} rows "
          f"(NOT the per-token price; never / tokens)")

    clusters, reset_idx = cluster_tokens(rows, args.gap_us)
    steady = clusters[reset_idx:]
    n_tok = len(steady)
    n_rows = sum(len(c) for c in steady)
    per_tok = [sum(d for _, d in c) for c in steady]
    us_per_tok = sum(per_tok) / n_tok if n_tok else 0.0
    median_tok = statistics.median(per_tok) if per_tok else 0.0
    rows_per_tok = n_rows / n_tok if n_tok else 0.0

    print()
    print("token join (steady slice)")
    print(f"  clusters (tokens)      {len(clusters)}  (dropped prefill/load: {reset_idx})")
    print(f"  steady tokens          {n_tok}")
    print(f"  steady rows            {n_rows}")
    print(f"  rows / token           {rows_per_tok:.2f}")
    print(f"  us / token (sum)       {us_per_tok:.2f}")
    print(f"  us / token (median)    {median_tok:.2f}")
    print(f"  % of {args.token_ms} ms      {100.0 * us_per_tok / (args.token_ms * 1000):.4f} %")
    print(f"  row-count coverage     {100.0 * rows_per_tok / args.census:.2f} % of {args.census}/token")

    pop_gaudi = None
    pop_cpu = None
    if args.log:
        totals, per_graph, gaudi_lines, n_graphs = parse_census(args.log)
        print()
        print(f"census         {args.log}  ({n_graphs} graph dumps)")
        # the decode graph is the modal per-graph count; reserve shapes differ
        def mode(be):
            c = collections.Counter(per_graph[be].values())
            return c.most_common(1)[0][0] if c else 0
        pop_cpu, pop_gaudi = mode("CPU"), mode("GAUDI")
        print(f"  GET_ROWS per graph     CPU {pop_cpu}   GAUDI {pop_gaudi}   "
              f"(totals CPU {totals.get('CPU', 0)}, GAUDI {totals.get('GAUDI', 0)})")
        for ln in gaudi_lines:
            print(f"  GAUDI node: {ln[:120]}")
        if pop_gaudi and abs(rows_per_tok - pop_gaudi) < 0.5:
            print(f"  MATCH: the {rows_per_tok:.0f} op rows/token are the {pop_gaudi} "
                  f"GAUDI output gathers; the {pop_cpu} CPU state gathers have NO op rows.")

    print()
    # ---- verdict ---------------------------------------------------------
    if pop_gaudi is not None and abs(rows_per_tok - pop_gaudi) < 0.5 and args.census > pop_gaudi:
        # op rows price a disjoint population; the 98 are CPU-side and unprofiled
        print("separation     the op rows price the GAUDI output gathers, not the 98 "
              "CPU state gathers.")
        print("               the 98 live in the unprofiled CPU split island "
              "(SCALE+GET_ROWS+CPY)")
        print("               with no per-op span, so they cannot be separated within 50 %.")
        print("verdict        NOT MEASURED for the 98 host gathers")
        print(f"               ({us_per_tok:.2f} us/token is the {rows_per_tok:.0f} "
              f"GAUDI output gathers: a disjoint population)")
        return 0
    if 0.5 * args.census <= rows_per_tok:
        print("separation     op-row population covers >= 50 % of the census")
        print(f"verdict        PRICE {us_per_tok:.1f} us/token")
        return 0
    print(f"separation     op rows cover {100.0 * rows_per_tok / args.census:.1f} % "
          f"of {args.census}/token (< 50 %)")
    print(f"verdict        LOWER BOUND {us_per_tok:.1f} us/token at "
          f"{100.0 * rows_per_tok / args.census:.1f} % coverage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
