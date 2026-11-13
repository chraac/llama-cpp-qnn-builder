# q4_blk128_emul.py -- h229: the full-pipeline emulator of the 512-row q4_0
# blk128 body, with the acc16 x2 MAC's operand-position maps as the only
# parameter. Preserved from build_check/h229/emul.py (gitignored scratch).
#
# WHY IT MATTERS: it is the card-free instrument that decides whether the
# blk128 spot-check failure is in the plane or the body.
#   * weight map P2 (2-way) -> the CPU reference column exactly;
#   * weight map P4 (4-way de-interleave) -> the card's feba2ee30 rows 0-4
#     exactly (and the phase-1 98e406bb4 rows with the old dirs, see the
#     scratch emul2/emul3);
#   * P4 would also predict the 256-row acc16probe output rows 0,2,4,6...
#     which CONTRADICTS that body's card PASS -- so P4 is a hypothesis, not a
#     measurement. The decisive next step is the B-port one-hot in
#     x2_zp_probe (operand b/d, A all-ones), one launch.
#
# Run: py -3 -I docker-gaudi/tools/q4_blk128_emul.py
#
# Models kernels/tests/gemv_q4_0_blk128shufprobe_gaudi2.c on the fixture's own
# operands/seed:
#   plane   : per (512-row item, 32-k block, 128-row sub-block bi, chunk cc)
#             8192 B = [bi 0..3][cc 0..7][256 B]; position 2rr -> row (128bi+rr)
#             byte 2cc  (low nibble k 4cc, high 4cc+1);
#             position 2rr+1 -> byte 2cc+1 (low k 4cc+2, high 4cc+3)
#   x plane : 4 x 256 B per 32-k block; byte l of vector j = act[8j + (l&7)]
#   shuffle : out[l] = src[64*(l>>6) + (dir[l]&0x7f)]; dir = 0x80|2*(l&1) (lo),
#             |1 (hi) -> even lanes carry k 4cc/4cc+1, odd lanes 4cc+2/4cc+3.
#             The 64-group term is invisible because (64g+off)&7 == off.
#   MAC     : acc lane L += A_lo(P)[wl(P)-8] + A_hi(P)[wh(P)-8], P = map(L);
#             wl = all LOW nibbles of the 256 loaded bytes, wh = all HIGH
#             (pinned by the shipped q4_0_zp anchor's card PASS).
#   fold    : acc.v1 + acc.v2 = lane L + lane 128+L  (asm: add.i16 V14,V14,V15)
#   epilogue: out[row] += fold[row]*w_d[b,row]*x_d[b], natural row order.
K=14336; NB=448; N=4096
act=[((k*7+11)%61)-30 for k in range(K)]
xd=[0.5+(b%5)*0.25 for b in range(NB)]
wd=lambda b,r: 0.25+((r*13+b*7)%9)*0.125
code=lambda r,k: (r*3+k*5)&15
P2=lambda L:(2*L) if L<128 else (2*(L-128)+1)          # h226, silicon 256/256
P4=lambda L:4*(L&63)+2*((L>>6)&1)+((L>>7)&1)           # located hypothesis

def nib(cc,q,sel):                                      # plane byte q of chunk cc
    return code(q>>1, 4*cc+2*(q&1)+sel)

def rows(pmap,n=8):
    out=[]
    for r in range(n):
        s=0.0
        for b in range(NB):
            f=0
            for cc in range(8):
                for half in (0,1):
                    L=r+128*half; p=pmap(L)
                    aL=act[b*32+4*cc+2*(p&1)]; aH=act[b*32+4*cc+2*(p&1)+1]
                    f += aL*(nib(cc,p,0)-8) + aH*(nib(cc,p,1)-8)
            s += f*wd(b,r)*xd[b]
        out.append(s)
    return out

card=[484.8125,-698.34375,-2283.5625,2646.03125,-2292.28125]
want=[484.8125,1893.125,-537.875,-3316.03125,483.21875]
if __name__=="__main__":
    a,bb=rows(P2),rows(P4)
    fmt=lambda v:" ".join("%11.5f"%x for x in v)
    print("model, weight map 2-way  :",fmt(a))
    print("CPU reference (want)     :",fmt(want),"  <- exact" if all(abs(a[i]-want[i])<6e-3 for i in range(5)) else "")
    print("model, weight map 4-way  :",fmt(bb))
    print("card (feba2ee30, rows 0-4):",fmt(card),"  <- exact" if all(abs(bb[i]-card[i])<6e-3 for i in range(5)) else "")
    print("card rows 5-7 predicted  :",fmt(bb[5:8]))
    # cross-check: the passing 256-row acc16 probe (uniform A, permuted B) needs
    # row(P(L)) == L with row(p) = (p>>1)+128*(p&1):
    rowp=lambda p:(p>>1)+128*(p&1)
    print("acc16probe 2-way rows    :",[rowp(P2(L)) for L in range(8)])
    print("acc16probe 4-way rows    :",[rowp(P4(L)) for L in range(8)],"<- would FAIL; its card PASS contradicts 4-way")

# ---------------------------------------------------------------------------
# Item 1 candidate (emulator-proven, NOT card-proven): the body/fold/scale
# need NO change. Change the PLANE's row permutation from "position 2rr -> row
# rr" to "position P4(rr) -> row rr" (the inverse of the weight port's map):
#   off = base + cc*256 + 4*(rr&63) + 2*((rr>>6)&1)          (+1 for byte 2cc+1)
# in gaudi-q8-repack.cpp's q4_0_blk128_repack_host and the fixture's blk128 arm.
# Do NOT apply it until the B-port one-hot measures P4 on silicon: the 256-row
# acc16probe's PASS contradicts P4. Verified below under the P4 hypothesis only.
def nib_perm(cc,q,sel):
    inv={}
    for rr in range(128):
        inv[P4(rr)]=rr; inv[P4(rr)+1]=rr
    return code(inv[q], 4*cc+2*(q&1)+sel)

def rows_fixed(n=8):
    out=[]
    for r in range(n):
        s=0.0
        for b in range(NB):
            f=0
            for cc in range(8):
                for half in (0,1):
                    L=r+128*half; p=P4(L)
                    f += act[b*32+4*cc+2*(p&1)]*(nib_perm(cc,p,0)-8) + act[b*32+4*cc+2*(p&1)+1]*(nib_perm(cc,p,1)-8)
            s += f*wd(b,r)*xd[b]
        out.append(s)
    return out

if __name__=="__main__":
    print("\nfix (plane row rr -> byte P4(rr)), body unchanged:")
    print("  rows 0-7:", " ".join("%11.5f"%x for x in rows_fixed()))
    print("  all-8 exact vs reference:", all(abs(rows_fixed()[i]-rows(P2)[i])<6e-3 for i in range(8)))
