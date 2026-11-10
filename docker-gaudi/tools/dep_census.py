#!/usr/bin/env python3
"""Re-derive the dependency EDGE CLASSES from a GGML_GAUDI_BATCH_TRACE census.

The edge counts are exact: each `batch op N: <kernel> parts P ... deps D` line
is one consumer and D lists its producer op indices in the same pass.

The `words` column is a MODEL (sum of the producer's `parts` once per edge),
NOT the launcher's `dep_wait_words_`: the launcher emits one index per producer
partition *per consumer queue*, skips same-queue producers, and skips deps an
op already waited on (gaudi-launch-hlthunk.cpp). Use it to rank edge classes,
never to quote a wait-word total. The exact per-class wait words need the
temporary per-class counter (h150 item 0) — see the h150 record.
"""
import re
import sys
from collections import Counter

OP_RE = re.compile(
    r"batch op (\d+): (\S+) parts (\d+) in (\d+) out (\d+) deps (.*?) slots ")


def family(k):
    f = []
    for tok in ("gemv", "gemm", "reduce", "quantize", "rope", "rms_norm",
                "mul", "add", "scale", "flash", "concat", "copy", "set_rows",
                "get_rows", "swiglu", "pad", "cast", "shuffle", "unary"):
        if tok in k:
            f.append(tok)
    if "gemv" in f and "splitk" in k:
        return "gemv_splitk"
    return "+".join(f) if f else k


def main(path):
    passes = []
    cur = {}
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            m = OP_RE.search(line)
            if m:
                oid, kern, parts, nin, nout, deps = m.groups()
                deps = [] if deps.strip() == "none" else [int(x) for x in deps.split()]
                cur[int(oid)] = (kern, int(parts), deps)
                continue
            if "batch pass:" in line and cur:
                passes.append(cur)
                cur = {}
    if cur:
        passes.append(cur)

    total_words = 0
    total_edges = 0
    class_edges = Counter()
    class_words = Counter()
    gemv_gemv_edges = []
    for p in passes:
        for oid, (kern, parts, deps) in p.items():
            for d in deps:
                if d not in p:
                    print(f"WARN: op {oid} dep {d} missing in pass", file=sys.stderr)
                    continue
                pkern, pparts, _ = p[d]
                w = pparts
                total_words += w
                total_edges += 1
                cls = f"{family(pkern)} -> {family(kern)}"
                class_edges[cls] += 1
                class_words[cls] += w
                if "gemv" in pkern and "gemv" in kern:
                    gemv_gemv_edges.append((oid, kern, d, pkern, w, "splitk" in pkern and "splitk" in kern))

    print(f"passes parsed: {len(passes)}")
    print(f"edges: {total_edges}  wait words: {total_words}")
    print()
    print(f"{'edge class':52s} {'edges':>6s} {'words':>7s} {'%words':>7s}")
    for cls, w in class_words.most_common():
        print(f"{cls:52s} {class_edges[cls]:6d} {w:7d} {100.0*w/total_words:6.1f}%")
    print()
    gg_words = sum(e[4] for e in gemv_gemv_edges)
    gg_sk = [e for e in gemv_gemv_edges if e[5]]
    sk_words = sum(e[4] for e in gg_sk)
    print(f"GEMV->GEMV: {len(gemv_gemv_edges)} edges, {gg_words} words "
          f"({100.0*gg_words/total_words:.1f}% of wait words, "
          f"{100.0*len(gemv_gemv_edges)/total_edges:.1f}% of edges)")
    print(f"  splitk GEMV->splitk GEMV: {len(gg_sk)} edges, {sk_words} words "
          f"({100.0*sk_words/total_words:.1f}% of wait words)")

    # correctness of the word model
    print()
    print("NOTE: the words column is the per-edge model (producer parts), not the")
    print("launcher's dep_wait_words_ total; edge counts are exact.")


if __name__ == "__main__":
    main(sys.argv[1])
