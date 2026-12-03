"""Launch census of a GAUDI trace: which Q4_0 decode body did each GEMV really run?

An engagement proof for a body swap must count the kernels that LAUNCH, not the
descriptors built. `q4 trace: launching gemv (items N, kernel K)` prints at
descriptor-build time, and the bias-pair hold then swaps the launch to its
fused body: h1234's proof read 466 xp descriptors and missed the 128 fused
launches per token that never ran the new body.

Needs a trace taken with  GGML_GAUDI_Q8_TRACE=1  (the `launch trace` and
`q4 trace` lines) and, for op names and n_tok,  GGML_GAUDI_OP_TRACE=1  (the
`[gaudi-op]` lines). llama-cli and llama-bench print GGML_LOG_INFO lines only
with -v.

Usage:
    python -I launch_census.py <trace.log> [--limit N]

Prints the launched-reader histogram split by n_tok (decode = 1), the table
`(op, K, N, items) -> launched kernel`, and a GATE line with the number of
launches of an ORIGINAL blk128 body (ggml_gemv_q4_0_blk128shuf, ..._rot,
ggml_gemv_q4_0_blk128bias). 0 is the pass condition at a tip >= bced337dc4.

Exit code: 0 gate passes, 3 an original body launched, 2 the trace has no
launch-trace lines (nothing was proven), 1 usage error.
"""
import argparse
import collections
import re
import sys

ORIGINAL = ("ggml_gemv_q4_0_blk128shuf", "ggml_gemv_q4_0_blk128shuf_rot", "ggml_gemv_q4_0_blk128bias")
FIXED = ("ggml_gemv_q4_0_blk128shuf_xp", "ggml_gemv_q4_0_blk128shuf_xr", "ggml_gemv_q4_0_blk128bias_xr")

OP = re.compile(r"\[gaudi-op\] MUL_MAT (\S+) dst \S+ va \S+ ne (\d+) (\d+)")
SHAPE = re.compile(r"q4 trace: K (\d+) N (\d+) ")
DESC = re.compile(r"q4 trace: launching gemv \(items (\d+), kernel (\S+)\)")
ENTRY = re.compile(r"launch trace: (\S+) entry")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace")
    ap.add_argument("--limit", type=int, default=30, help="rows of the per-op table to print")
    a = ap.parse_args(argv)
    try:
        fh = open(a.trace, encoding="utf-8", errors="replace")
    except OSError as e:
        raise SystemExit(f"{a.trace}: {e}")
    last_op, n_tok = None, None
    shape, pending = None, None
    per_kernel = collections.Counter()        # (kernel, n_tok) -> launches
    per_pair = collections.Counter()          # (op, K, N, n_tok, items, kernel) -> launches
    with fh:
        for line in fh:
            m = OP.search(line)
            if m:
                last_op, n_tok = re.sub(r"-\d+$", "", m.group(1)), int(m.group(3))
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
            if "quantize" in k or not k.startswith("ggml_gemv_q4_0_"):
                continue
            per_kernel[(k, n_tok)] += 1
            if pending is not None:
                per_pair[(last_op, shape[0] if shape else 0, shape[1] if shape else 0, n_tok, pending[0], k)] += 1
            pending = None
    if not per_kernel:
        print(f"GATE NOT PROVEN: {a.trace} has no `launch trace: ggml_gemv_q4_0_* entry` line "
              "(take the trace with GGML_GAUDI_Q8_TRACE=1 and -v)")
        return 2
    orig = sum(v for (k, _), v in per_kernel.items() if k in ORIGINAL)
    orig_decode = sum(v for (k, t), v in per_kernel.items() if k in ORIGINAL and t == 1)
    print(f"== {a.trace}")
    print("launched Q4_0 reader kernels (launch-trace entries; n_tok 1 = decode):")
    for (k, t), v in sorted(per_kernel.items(), key=lambda kv: (-kv[1], kv[0])):
        tag = "ORIGINAL" if k in ORIGINAL else ("fixed" if k in FIXED else "")
        print(f"  {v:7d}  n_tok={t!s:>4}  {k}  {tag}")
    print("(op, K, N, n_tok, items) -> launched kernel:")
    for key, v in sorted(per_pair.items(), key=lambda kv: -kv[1])[: a.limit]:
        print(f"  {v:7d}  {key[0]:<18} K={key[1]:<6} N={key[2]:<6} n_tok={key[3]!s:<3} items={key[4]:<3} -> {key[5]}")
    print(f"GATE original-blk128-body launches: {orig_decode} at n_tok == 1, {orig} total "
          f"({'PASS' if orig == 0 else 'FAIL'})")
    return 0 if orig == 0 else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
