#!/usr/bin/env python3
# q4_blk128_stagefit.py -- h235: with the acc16 x2 weight-port map FIXED at the
# silicon-measured P2 2-way form (h232: B/D P2 256/256, P4 4/256), enumerate the
# other stages of the h229 full-pipeline emulator and score every variant
# against the card's KNOWN numbers from the two captured runs.
#
# RESULT (this tool): one P2-preserving variant reproduces BOTH runs exactly --
# the EPILOGUE ROW ORDER (stage f). It is not a store-offset change: the card's
# inferred order is the row permutation the h229 "4-way map" induces,
#   perm(R) = 2*(R & 63) + (R >> 6)        (== P4(R) >> 1 for R < 128)
# i.e. folded lanes 0,2,4,...,126 are stored to rows 0..63 and lanes
# 1,3,5,...,127 to rows 64..127 (an even/odd de-interleave of the 128-lane fold
# result). The port map stays P2; only the lane->row association moves.
#
# RUNS (each from its own source/body):
#   A  feba2ee30  h223 body. dir = 0x80 | 2*(l&1) | hi, second chunk |0x04.
#                 Known card values (5): rows 0-4. Row 0 is exact (= CPU ref),
#                 rows 1-4 are the four printed FAIL rows.
#                 Log: run_logs/gaudi/device/h223_restructured.feba2ee30.log
#   B  98e406bb4  the pre-h223 body the card actually ran. Its dirs use the
#                 ROW-HALF bit l>>7 (qoff = 2*(l>>7)), second chunk |0x04 -- the
#                 form the h223 commit message names as the bug. Known card
#                 values (4): rows 0-3 only; the log prints no more.
#                 Log: run_logs/gaudi/device/h223_restructured.98e406bb4.log
#   Total oracle = 9 numbers, not 12. Run B rows 4-7 were never printed.
#
#   SOURCE CONTRADICTION: `git show 98e406bb4:.../gemv_q4_0_blk128shufprobe_gaudi2.c`
#   is the h222 CENSUS body with placeholder dirs (lid&0x0f)|0x80 / |0xa0, not
#   the l>>7 form. The committed source reproduces neither run under any map
#   (P4 here gives -2169.56 / -1689.19 / 2310.19 / 1643.56); the l>>7 form
#   reproduces run B exactly. The run used an uncommitted l>>7 body.
#
# P2 (fixed, never a knob): acc lane L <- operand position 2L / 2L+1 for
# L < 128; the folded lane L reads plane positions 2L and 2L+1 (row L).
# Stage (b) (the 64*(l>>6) group term) is implemented but INVISIBLE in this
# fixture: 64*g mod 8 == 0, so it cannot change any activation index.
#
# Run: py -3 -I docker-gaudi/tools/q4_blk128_stagefit.py
# Card-free: no card, no build, no container, no model load.

K = 14336
NB = 448
N = 4096

ACTS = [((k * 7 + 11) % 61) - 30 for k in range(K)]          # fixture activation
XD = [0.5 + (b % 5) * 0.25 for b in range(NB)]               # fixture x scale
WD_T = [[0.25 + ((r * 13 + b * 7) % 9) * 0.125 for r in range(8)] for b in range(NB)]

def code(r, k):
    return (r * 3 + k * 5) & 15                              # fixture weight code

CARD_A = [484.8125, -698.34375, -2283.5625, 2646.03125, -2292.28125]
CARD_B = [674.75, 1230.25, -1911.0, 1537.1875]
WANT = [484.8125, 1893.125, -537.875, -3316.03125, 483.21875]
TOL = 6e-3

# ---------------------------------------------------------------------------
# source-derived direction forms (one per run; NOT a free knob)
def dir_of(run, cc, x, hi):
    if run == 'A':                       # feba2ee30
        d = 0x80 | (2 * (x & 1)) | (1 if hi else 0)
        if cc & 1:
            d |= 0x04                    # b/d-pair = a/c-pair | 0x04
        return d
    if run == 'B7':                      # 98e406bb4 as BUILT (h223 message: l>>7)
        d = 0x80 | (2 * (x >> 7)) | (1 if hi else 0)
        if cc & 1:
            d |= 0x04
        return d
    if run == 'B':                       # 98e406bb4 as COMMITTED (census placeholders)
        return (x & 0x0f) | 0x80 | (0x20 if (hi ^ (cc & 1)) else 0)
    raise ValueError(run)

def act_ai(run, shuf, cc, p, hi, group):
    """activation k index (inside the 32-element block) for operand lane p."""
    x = ((4 * p) & 255) if shuf == '4l' else p
    d = dir_of(run, cc, x, hi)
    src = (64 * (p >> 6) + (d & 0x7f)) if group else (d & 0x7f)
    return ((cc >> 1) * 8) + (src & 7)

# ---------------------------------------------------------------------------
# stage knobs
#   shuf : 'l' | '4l'            (a) direction-byte index
#   group: True | False          (b) 64*(l>>6) term (invisible here)
#   poss : False | True          (c)/(d) position pair / chunk byte swap
#   fold : 'both' | 'v1' | 'v2'  (e) fold v1+v2 / v1 / v2
#   epi  : 'natural' | 'perm4'   (f) epilogue row order
#   nib  : False | True          (g) consecutive-k vs nibble pairs (k, k+16)
DEF = {'shuf': 'l', 'group': True, 'poss': False, 'fold': 'both', 'epi': 'natural', 'nib': False}
KEYS = ['shuf', 'group', 'poss', 'fold', 'epi', 'nib']

def weight_k(cc, s, hi, poss, nib):
    if poss:
        s ^= 1                           # position 2rr <-> 2rr+1 (== byte 2cc<->2cc+1)
    k = 4 * cc + 2 * s + hi
    if nib and hi:
        k = (4 * cc + 2 * s + 16) % 32   # ggml k / k+16 in one byte
    return k

def slots_for(run, cfg, L):
    out = []
    rr = L % 128
    for cc in range(8):
        for s in (0, 1):
            if cfg['fold'] == 'v1' and s:
                continue
            if cfg['fold'] == 'v2' and not s:
                continue
            for hi in (0, 1):
                k = weight_k(cc, s, hi, cfg['poss'], cfg['nib'])
                ai = act_ai(run, cfg['shuf'], cc, 2 * rr + s, hi, cfg['group'])
                out.append((k, ai))
    return tuple(out)

# G[out][k] = sum_b x[b]*w_d[b,out]*act_b[ai(k)]  (cached by slot tuple)
_GCACHE = {}
def gvec(run, slots, out):
    key = (run, slots, out)
    g = _GCACHE.get(key)
    if g is None:
        g = [0.0] * 32
        for b in range(NB):
            w = XD[b] * WD_T[b][out]
            base = b * 32
            for k, ai in slots:
                g[k] += w * ACTS[base + ai]
        _GCACHE[key] = g
    return g

def value(L, out, run, cfg):
    """output row `out` fed by folded lane row L (the epilogue stage)."""
    g = gvec(run, slots_for(run, cfg, L), out)
    return sum((code(L, k) - 8) * g[k] for k in range(32))

# the "4-way permutation" of stage (f): the row order the h229 P4 map induces.
# P4(R)>>1 == perm(R) for R < 128; perm is a bijection on each 128-row block.
def perm4_src(out_row):
    R = out_row % 128
    return (out_row // 128) * 128 + 2 * (R & 63) + (R >> 6)

# int32 x2 map (q4_0_repack_host's pos formula) -- the OTHER 4-way reading.
# Kept as a diagnostic: as an epilogue row order it leaves rows 4m+2/4m+3 with
# no source, so it cannot be the card's order.
def pint32(loc):
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1)
_INV32 = {pint32(l): l for l in range(256)}

def perm32_src(out_row):
    loc = out_row % 256
    return None if loc not in _INV32 else (out_row // 256) * 256 + _INV32[loc]

def epi_src(out_row, epi):
    if epi == 'natural':
        return out_row
    if epi == 'perm4':
        return perm4_src(out_row)
    return perm32_src(out_row)

# ---------------------------------------------------------------------------
# direct pmap model (diagnostic): the preserved emulator's rows() with an
# arbitrary weight-port map, used to validate the model against h229.
def p2(L):
    return 2 * L if L < 128 else 2 * (L - 128) + 1

def p4(L):
    return 4 * (L & 63) + 2 * ((L >> 6) & 1) + ((L >> 7) & 1)

def row_pmap(pmap, run, out, group=True):
    tot = 0.0
    for b in range(NB):
        f = 0
        for cc in range(8):
            for half in (0, 1):
                p = pmap(out + 128 * half)
                row = p >> 1
                for hi in (0, 1):
                    k = 4 * cc + 2 * (p & 1) + hi
                    ai = act_ai(run, 'l', cc, p, hi, group)
                    f += ACTS[b * 32 + ai] * (code(row, k) - 8)
        tot += f * XD[b] * WD_T[b][out]
    return tot

# the compensating PLANE write under the fixed P2 map + the card's (permuted)
# epilogue: data row rr goes to plane position 2*perm4(rr) = 4*(rr&63)+2*(rr>>6).
# One line in gaudi-q8-repack.cpp q4_0_blk128_repack_host (and its fixture twin):
#     off = base + cc*256 + 2*r   ->   base + cc*256 + (4*(r&63) + 2*(r>>6))
# It is numerically the SAME line as the emulator's P4-hypothesis fix; the point
# here is that it is justified with the map held at P2, not by moving the map.
def row_fix_p2(run, out):
    q0 = 2 * perm4_src(out)         # plane positions that now hold data row `out`
    tot = 0.0
    for b in range(NB):
        f = 0
        for cc in range(8):
            for q in (q0, q0 + 1):
                for hi in (0, 1):
                    k = 4 * cc + 2 * (q & 1) + hi
                    ai = act_ai(run, 'l', cc, q, hi, True)
                    f += ACTS[b * 32 + ai] * (code(out, k) - 8)
        tot += f * XD[b] * WD_T[b][out]
    return tot

# body lines each knob tests (report column)
BLINE = {
    'shuf=4l':  "v_i8_shuffle_b dir vector: index 4*l vs l",
    'group=False': "shuffle gather: 64*(l>>6) term dropped",
    'poss=True': "repack off=base+cc*256+2*rr (+1): pair order swapped",
    'fold=v1':  "fold (short128)(ia.v1+ia.v2): v1 only",
    'fold=v2':  "fold (short128)(ia.v1+ia.v2): v2 only",
    'epi=perm4': "epilogue: BLK128_EPI ROWOFF + o0..o7 store rows",
    'epi=perm32': "epilogue as int32-x2 row order (diagnostic)",
    'nib=True': "repack c0|c1<<4 / c2|c3<<4: nibble pair k/k+16",
}

def close(a, b):
    return abs(a - b) <= TOL

def fmt(v):
    return " ".join("%11.5f" % x for x in v)

def score(cfg, runs):
    va = []
    for r in range(5):
        L = epi_src(r, cfg['epi'])
        va.append(-1.0 if L is None else value(L, r, runs[0], cfg))
    vb = []
    for r in range(4):
        L = epi_src(r, cfg['epi'])
        vb.append(-1.0 if L is None else value(L, r, runs[1], cfg))
    return va, vb

def main():
    print("h235 stage fit -- weight-port map FIXED at P2 (h232 silicon: 256/256)")
    print("oracle: run A rows 0-4 (5 numbers), run B rows 0-3 (4 numbers) = 9")
    print("run B scored with its BUILT dir form l>>7 (see the source note)\n")

    # ---- baseline + model validation against h229's two card runs ----
    print("model validation (direct pmap, preserved-emulator form):")
    a2 = [row_pmap(p2, 'A', r) for r in range(5)]
    a4 = [row_pmap(p4, 'A', r) for r in range(5)]
    b4 = [row_pmap(p4, 'B7', r) for r in range(4)]
    b4c = [row_pmap(p4, 'B', r) for r in range(4)]
    print("  P2 x runA dirs   :", fmt(a2), "== CPU ref:", all(close(a2[i], WANT[i]) for i in range(5)))
    print("  P4 x runA dirs   :", fmt(a4), "== card A :", all(close(a4[i], CARD_A[i]) for i in range(5)))
    print("  P4 x l>>7 dirs   :", fmt(b4), "== card B :", all(close(b4[i], CARD_B[i]) for i in range(4)))
    print("  P4 x committed B :", fmt(b4c), "== card B :", all(close(b4c[i], CARD_B[i]) for i in range(4)))
    print("  P4(R)>>1 == perm4(R) for R<128:", all((p4(R) >> 1) == perm4_src(R) for R in range(128)))

    # ---- full cross product of the enumerated stages ----
    import itertools
    space = [('l', '4l'), (True, False), (False, True), ('both', 'v1', 'v2'),
             ('natural', 'perm4'), (False, True)]
    uniq = {}
    for combo in itertools.product(*space):
        cfg = dict(zip(KEYS, combo))
        va, vb = score(cfg, ('A', 'B7'))
        sig = tuple(round(x, 6) for x in va + vb)
        uniq.setdefault(sig, (cfg, va, vb))
    # the int32-map epilogue, for completeness
    cfg32 = dict(DEF); cfg32['epi'] = 'perm32'
    va32, vb32 = score(cfg32, ('A', 'B7'))
    uniq.setdefault(tuple(round(x, 6) for x in va32 + vb32), (cfg32, va32, vb32))

    print("\n%-30s %-52s %-7s %-7s %s" %
          ("variant", "body line / stage", "A 0-4", "B 0-3", "mismatch"))
    print("-" * 132)
    hit = None
    for cfg, va, vb in uniq.values():
        ma = all(close(va[i], CARD_A[i]) for i in range(5))
        mb = all(close(vb[i], CARD_B[i]) for i in range(4))
        if ma and mb:
            hit = (cfg, va, vb)
        changed = [k for k in KEYS if cfg[k] != DEF[k]]
        name = "default" if not changed else ",".join("%s=%s" % (k, cfg[k]) for k in changed)
        bl = "; ".join(BLINE.get("%s=%s" % (k, cfg[k]), "") for k in changed) or "baseline (P2, all natural)"
        diff = "A:" + (",".join("%d" % i for i in range(5) if not close(va[i], CARD_A[i])) or "-")
        diff += " B:" + (",".join("%d" % i for i in range(4) if not close(vb[i], CARD_B[i])) or "-")
        print("%-30s %-52s %-7s %-7s %s" % (name, bl[:52], "Y" if ma else "N", "Y" if mb else "N", diff))

    print("\nfit values:")
    if hit:
        print("  config:", hit[0])
        print("  A:", fmt(hit[1]), " card A:", fmt(CARD_A))
        print("  B:", fmt(hit[2]), " card B:", fmt(CARD_B))
    print("\nrun B with the COMMITTED 98e406bb4 source dirs (placeholders):")
    va, vb = score(dict(DEF, epi='perm4'), ('A', 'B'))
    print("  B:", fmt(vb), " card B:", fmt(CARD_B), "-> no fit (built body was l>>7)")

    # ---- the one-line compensating PLANE change, verified with the map at P2 ----
    print("\none-line fix, P2 map FIXED, plane off -> 2*perm4(rr) (body unchanged):")
    fa = [row_fix_p2('A', r) for r in range(8)]
    print("  run A body (fixed l&1 dirs), rows 0-7:", fmt(fa))
    print("  == CPU reference rows 0-7:", all(close(fa[i], w) for i, w in
          enumerate([484.8125, 1893.125, -537.875, -3316.03125, 483.21875,
                     1745.5625, 1514.5625, -1868.09375])))
    print("  (the h223 l&1 dirs + this plane line = the correct output;")
    print("   run B still carries its own l>>7 dir bug, which h223 already fixed,")
    print("   so card B = perm4 epilogue + WRONG dirs, card A = perm4 epilogue + right dirs)")

    # ---- reachability: correct within-row stages, any folded lane 0..511 ----
    print("\nreachability (default within-row stages, all folded lanes L in 0..511):")
    for run, card in (('A', CARD_A), ('B7', CARD_B)):
        print("  run", run)
        for out in range(len(card)):
            hits = [L for L in range(512) if close(value(L, out, run, DEF), card[out])]
            note = "" if not hits else "  (perm4 lane %d %s)" % (
                perm4_src(out), "present" if perm4_src(out) in hits else "ABSENT")
            print("    row %d %12.5f : %s%s" % (out, card[out],
                  (str(hits[:6]) + (" ..." if len(hits) > 6 else "")) if hits else "NO source lane", note))

    print("\nverdict:", "FIT (stage (f), epilogue row order)" if hit else
          "NO P2-PRESERVING VARIANT MATCHES BOTH RUNS")

if __name__ == "__main__":
    main()
