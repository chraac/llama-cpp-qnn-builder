#!/usr/bin/env python3
"""h345: offline fit of the blk128 `bi=1` weight operand.

Card-free and build-free. It reproduces `h328_stage` (deterministic, no RNG)
and the h342 fold-half model in Python, then joins the result to the per-row
`got` values the h342 card run already printed (1024 [H328 row] lines, col 0),
scoring the enumerated candidate transforms per block.

Twin gate: the control candidate must reproduce the card's own scores --
blocks 0/2/3 128/128, block 1 1/128 (arm half=0) and 4/128 (arm half=1).
Non-vacuity: at least one non-control candidate must score differently.

Run:  python -I h345_fit.py <h342_perrow.log>
Exit: 0 always (this is a fit report, not a gate).
"""

import re
import sys

K, NB, NTOK = 256, 8, 4
M = 512          # h342's measured shape
N_PAD = 512      # one 512-row block
FOLD_B = NB - 1  # the instrument stores the fold at b = nb-1
NSEG = 2048      # bytes per 128-row segment
NBLK = 8192      # bytes per 32-k block


def code(row, kk):
    h = (row * 2654435761 + kk * 40503) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 2246822519) & 0xFFFFFFFF
    h ^= h >> 15
    return h & 15


def stage():
    """h328_stage at n_tok=4, rows=512, in the model's own index space."""
    q = [0] * (K * NTOK)
    for kk in range(K):
        for c in range(NTOK):
            q[kk * NTOK + c] = ((kk * 7 + c * 13 + 11) % 61) - 30
    wq = bytearray(N_PAD * (K // 2))
    for row in range(M):
        item, loc = row // 512, row % 512
        bi, r = loc // 128, loc % 128
        for b in range(NB):
            base = item * (NB * NBLK) + b * NBLK + bi * NSEG
            for cc in range(8):
                e = b * 32 + 4 * cc
                off = base + cc * 256 + 2 * r
                wq[off] = code(row, e) | (code(row, e + 1) << 4)
                wq[off + 1] = code(row, e + 2) | (code(row, e + 3) << 4)
    return q, wq


def read_log(path):
    """Per-arm 512 (row -> got) at col 0, plus the [H342 arm] r0 rows."""
    arms, got, r0 = {}, [], {}
    cur = None
    pat_launch = re.compile(r"\[H328 launch\].*half=(\d+)")
    pat_row = re.compile(r"\[H328 row\] m=512 row=(\d+) bad=\d+ col=(\d+) got=(\S+)")
    pat_arm = re.compile(
        r"\[H342 arm\] half=(\d+) rb=\d+ col=(\d+) block=(\d+) "
        r"match_v1=(\d+)/128 match_v2=(\d+)/128 match_sum=(\d+)/128 "
        r"r0_got=(\S+) r0_v1=(-?\d+) r0_v2=(-?\d+) r0_sum=(-?\d+)")
    for line in open(path, "r", errors="replace"):
        m = pat_launch.search(line)
        if m:
            cur = int(m.group(1))
            got.append([])
            continue
        m = pat_row.search(line)
        if m and int(m.group(2)) == 0 and cur is not None:
            got[-1].append((int(m.group(1)), float(m.group(3))))
            continue
        m = pat_arm.search(line)
        if m:
            key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            r0[key] = dict(got=float(m.group(7)), v1=int(m.group(8)),
                           v2=int(m.group(9)), sm=int(m.group(10)),
                           m1=int(m.group(4)), m2=int(m.group(5)),
                           ms=int(m.group(6)))
    for i, rows in enumerate(got):
        arms[i] = dict(rows)
    return arms, r0


def fold_seg(q, wq, params):
    """(a1, a2) 128-vectors for ONE segment at b=FOLD_B, col 0.

    params keys: seg, row_shift, byte_shift, lane_swap, nib_swap,
                 zp ('both'|'none'|'low'|'high'|'act'), act_swap.
    """
    seg = params.get("seg", 1)
    rs = params.get("row_shift", 0)
    bs = params.get("byte_shift", 0)
    lane_swap = params.get("lane_swap", False)
    nib_swap = params.get("nib_swap", False)
    zp = params.get("zp", "both")
    act_swap = params.get("act_swap", False)
    a1 = [0] * 128
    a2 = [0] * 128
    for cc in range(8):
        wk = 4 * (FOLD_B * 8 + cc)
        w0, w1 = q[(wk + 0) * NTOK], q[(wk + 1) * NTOK]
        w2, w3 = q[(wk + 2) * NTOK], q[(wk + 3) * NTOK]
        l1, h1, l2, h2 = (w2, w3, w0, w1) if act_swap else (w0, w1, w2, w3)
        if zp == "act":
            l1, h1, l2, h2 = l1 - 8, h1 - 8, l2 - 8, h2 - 8
        off = FOLD_B * NBLK + seg * NSEG + cc * 256
        for r in range(128):
            rr = r + rs
            ie = 2 * rr + (1 if lane_swap else 0) + bs
            io = 2 * rr + (0 if lane_swap else 1) + bs
            be = wq[off + ie] if 0 <= off + ie < len(wq) else 0
            bo = wq[off + io] if 0 <= off + io < len(wq) else 0
            if nib_swap:
                lo_e, hi_e = be >> 4, be & 15
                lo_o, hi_o = bo >> 4, bo & 15
            else:
                lo_e, hi_e = be & 15, be >> 4
                lo_o, hi_o = bo & 15, bo >> 4
            if zp in ("both", "low"):
                lo_e -= 8
                lo_o -= 8
            if zp in ("both", "high"):
                hi_e -= 8
                hi_o -= 8
            a1[r] += l1 * lo_e + h1 * hi_e
            a2[r] += l2 * lo_o + h2 * hi_o
    return a1, a2


def close(got, want):
    return abs(got - want) <= 1e-5 * abs(want) + 1e-3


CANDIDATES = [
    ("control a1/a2", {}),
    ("half swap", {"half_swap": True}),
    ("nibble swap in byte", {"nib_swap": True}),
    ("byte-pair swap (2r<->2r+1)", {"lane_swap": True}),
    ("byte offset +1 (k+2)", {"byte_shift": 1}),
    ("byte offset -1 (k-2)", {"byte_shift": -1}),
    ("byte offset +2 (k+4)", {"byte_shift": 2}),
    ("byte offset -2 (k-4)", {"byte_shift": -2}),
    ("row shift +1", {"row_shift": 1}),
    ("row shift +2", {"row_shift": 2}),
    ("row shift -1", {"row_shift": -1}),
    ("row shift -2", {"row_shift": -2}),
    ("zero point: none", {"zp": "none"}),
    ("zero point: low nibble only", {"zp": "low"}),
    ("zero point: high nibble only", {"zp": "high"}),
    ("zero point: on activation", {"zp": "act"}),
    ("segment base 0 (all blocks)", {"seg": 0}),
    ("segment base 2 (all blocks)", {"seg": 2}),
    ("segment base 3 (all blocks)", {"seg": 3}),
    ("activation swap (lo/hi)", {"act_swap": True}),
]


def score_candidate(q, wq, arms, params):
    """Per-arm per-block match counts. A block's faithful segment is its own."""
    out = {}
    explicit_seg = "seg" in params
    for arm in (0, 1):
        got = arms.get(arm, {})
        if not got:
            continue
        scores = []
        for blk in range(4):
            seg = params["seg"] if explicit_seg else blk
            a1, a2 = fold_seg(q, wq, dict(params, seg=seg))
            if params.get("half_swap"):
                model = a2 if arm == 0 else a1
            else:
                model = a1 if arm == 0 else a2
            n = 0
            for r in range(128):
                row = blk * 128 + r
                if row in got and close(got[row], model[r]):
                    n += 1
            scores.append(n)
        out[arm] = scores
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "run_logs/gaudi/device/device/h342_perrow.log"
    q, wq = stage()
    arms, r0 = read_log(path)

    # -- staging twin anchors ---------------------------------------------
    a1, a2 = fold_seg(q, wq, {"seg": 1})
    print("[fit] staging twin: block1 r0 v1=%d (log -285) v2=%d (log -232) sum=%d (log -517)"
          % (a1[0], a2[0], a1[0] + a2[0]))
    sums = []
    for b in range(4):
        b1, b2 = fold_seg(q, wq, {"seg": b})
        sums.append(b1[0] + b2[0])
    print("[fit] h339 sum anchors = %s (expected [526, -517, 162, -88])" % (sums,))
    print("[fit] log arms: %s rows; [H342 arm] lines parsed: %d"
          % ({k: len(v) for k, v in arms.items()}, len(r0)))

    # -- residual structure (block 1, col 0) -------------------------------
    print("\n[fit] block 1 col 0 residual (got - model), top values:")
    for arm in (0, 1):
        got = arms.get(arm, {})
        model = (a1 if arm == 0 else a2)
        deltas = {}
        for r in range(128):
            row = 128 + r
            if row in got:
                d = int(round(got[row] - model[r]))
                deltas[d] = deltas.get(d, 0) + 1
        top = sorted(deltas.items(), key=lambda kv: -kv[1])[:10]
        print("      arm half=%d: %d rows; top deltas %s" % (arm, len(got), top))

    # -- candidate scores ---------------------------------------------------
    print("\n[fit] candidate scores (blocks 0/1/2/3 of 128 rows):")
    print("      %-32s %-20s %-20s" % ("candidate", "arm half=0", "arm half=1"))
    results = []
    for name, params in CANDIDATES:
        sc = score_candidate(q, wq, arms, params)
        results.append((name, sc))
        print("      %-32s %-20s %-20s" % (name, sc.get(0), sc.get(1)))

    # -- verdict ------------------------------------------------------------
    ctrl = dict(results).get("control a1/a2", {})
    print("\n[fit] twin gate (control must be [128,1,128,128] / [128,4,128,128]):")
    print("      arm0=%s arm1=%s -> %s" % (ctrl.get(0), ctrl.get(1),
          "PASS" if ctrl.get(0) == [128, 1, 128, 128] and ctrl.get(1) == [128, 4, 128, 128]
          else "MISMATCH"))
    best = sorted(results, key=lambda kv: (-(kv[1].get(0, [0] * 4)[1] + kv[1].get(1, [0] * 4)[1]),
                                          -sum(kv[1].get(0, [])) - sum(kv[1].get(1, []))))
    print("\n[fit] best block-1 pair (must beat 1+4 with controls intact):")
    for name, sc in best[:6]:
        print("      %-32s arm0=%s arm1=%s" % (name, sc.get(0), sc.get(1)))


if __name__ == "__main__":
    main()
