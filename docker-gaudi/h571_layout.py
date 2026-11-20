#!/usr/bin/env python3
# h571 -- the 27B MME operand layout map (CARD-FREE).
#
# Reads the vendor generator's goldens (h556_mme_goldens/out/desc_27b_*_e?.txt),
# decodes the A/B/C tensor descriptors at their real offsets in the 728-B
# Gaudi2::Mme::Desc, and answers the gate's one question per operand:
# does the backend's own tensor layout feed the generator directly, need a
# (priced) repack, or is it transposed against the descriptor's sense?
#
# Nothing here is inferred from the legacy fixture (createHardcodedDesc). The
# descriptor layout is the struct in
#   intel/Intel_Gaudi3_Software/specs/gaudi2/mme.h   (_MmeTensorDesc)
# and every field printed below is read straight out of the golden words.
#
#   python -I h571_layout.py [--out DIR]
#
# Exit 0 iff every invariant below holds; non-zero on a golden that moved.

import argparse
import os
import re
import sys

# --- Descriptor geometry (specs/gaudi2/mme.h, verified against the goldens) ----
DESC_DW = 182                      # 728 B; §11.105 / mmePatchSyncObjects stride 0x2d8
OFF_A      = 0x010                 # baseAddrA  (8 B: low, high)
OFF_B      = 0x018                 # baseAddrB
OFF_HEADER = 0x028                 # MmeHeader  (dw0 = transA/transB/...)
OFF_TENSA  = 0x038                 # tensorA
OFF_TENSB  = 0x090                 # tensorB
OFF_TENSC  = 0x0E8                 # tensorCOut
TENS_DW    = 22                    # 5 ve + 5 ls + 4 roi + 4 ss + 4 so
FIELD = {"ve": (0, 5), "ls": (5, 5), "roi": (10, 4), "ss": (14, 4), "so": (18, 4)}

FAMILIES = ["q", "kv", "gate", "qkv", "ffn", "down"]

# --- The model's shapes (qwen35-27B, hparams n_embd=5120, n_ff=17408) ----------
# family -> (M, N, K, is a model shape, note)
SHAPES = {
    "q":    (512, 5120,  5120,  True,  "attn q / o proj  (n_embd 5120)"),
    "kv":   (512, 6144,  5120,  True,  "SSM value dim / wqkv_gate (6144)"),
    "gate": (512, 13824, 5120,  False, "h210's other model; not this 27B"),
    "qkv":  (512, 17408, 5120,  True,  "N=17408 is ffn gate/up, not a qkv"),
    "ffn":  (512, 27648, 5120,  False, "2x13824; this 27B issues 17408"),
    "down": (512, 5120,  17408, True,  "ffn down (n_ff=17408, n_embd=5120)"),
}

# --- Backend layouts (llama.cpp MUL_MAT contract; read from the dev tree) ------
#  src0 weights      ne = [k, m]     fcd = k  (K contiguous), row = m
#  src1 activations  ne = [k, n_tok] fcd = k  (K contiguous), row = token
#  dst               ne = [m, n_tok] fcd = m  (N contiguous), row = token
#  MME: A fcd=K (x view {K,M}), B fcd=N for op=ab (w view {N,K}), C fcd=N.
GGML_WEIGHT_FCD = "K"
GGML_ACT_FCD    = "K"
GGML_DST_FCD    = "N"
MME_A_FCD_AB    = "K"              # transA=1 in every golden (d010 byte0 bit0)
MME_B_FCD_AB    = "N"              # transB=0 in every golden (d010 byte0 bit1)
MME_C_FCD       = "N"


def load_golden(path):
    w = {}
    first = ""
    with open(path) as f:
        for line in f:
            if not first:
                first = line
            m = re.match(r"d(\d{3}) ([0-9a-fA-F]{8})", line)
            if m:
                w[int(m.group(1))] = int(m.group(2), 16)
    d = re.search(r"M=(\d+) N=(\d+) K=(\d+)", first)
    if not d:
        raise SystemExit(f"{path}: no M/N/K header")
    return int(d.group(1)), int(d.group(2)), int(d.group(3)), w


def tens(words, base):
    out = {}
    b = base // 4
    for k, (off, n) in FIELD.items():
        out[k] = [words[b + off + i] for i in range(n)]
    return out


def pitch(t, dim1):
    """Row pitch (elements) implied by the descriptor.

    The tensor views are {fcd, sp}: dim1 is the outer dim (M for A, K for B,
    M for C). roiSize[1] = dim1 * pitch. A/C agree with it via ss[0] / ports.
    """
    return t["roi"][1] // dim1


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "h556_mme_goldens", "out"))
    a = ap.parse_args()

    fails = []
    rows = []

    for fam in FAMILIES:
        M, N, K, in_model, note = SHAPES[fam]
        e = {}
        for eng in (0, 1):
            path = os.path.join(a.out, f"desc_27b_{fam}_e{eng}.txt")
            if not os.path.exists(path):
                fails.append(f"missing {path}")
                continue
            gm, gn, gk, w = load_golden(path)
            if (gm, gn, gk) != (M, N, K):
                fails.append(f"{fam} e{eng}: header {gm}x{gn}x{gk} != {M}x{N}x{K}")
            e[eng] = w

        if 0 not in e or 1 not in e:
            continue

        # invariant 1: the engine pair differs ONLY at d032 (0x080) and d076 (0x130)
        diff = [i for i in range(DESC_DW) if e[0].get(i, 0) != e[1].get(i, 0)]
        if diff != [32, 76]:
            fails.append(f"{fam}: engine pair differs at {diff}, expected [32, 76]")

        A = tens(e[0], OFF_TENSA)
        B = tens(e[0], OFF_TENSB)
        C = tens(e[0], OFF_TENSC)

        # invariant 2: the field identities the gate depends on
        if A["ve"][0] != K:
            fails.append(f"{fam}: tensorA.ve[0]={A['ve'][0]} != K={K}")
        if A["ss"][0] != 8 * K:
            fails.append(f"{fam}: tensorA.ss[0]={A['ss'][0]} != 8*K={8*K}")
        if A["roi"][1] != K * M:
            fails.append(f"{fam}: tensorA.roi[1]={A['roi'][1]} != K*M={K*M}")
        if B["ve"][0] != N:
            fails.append(f"{fam}: tensorB.ve[0]={B['ve'][0]} != N={N}")
        if B["ss"][0] != N:
            fails.append(f"{fam}: tensorB.ss[0]={B['ss'][0]} != N={N}")
        if B["roi"][1] != K * N:
            fails.append(f"{fam}: tensorB.roi[1]={B['roi'][1]} != K*N={K*N}")
        if B["roi"][0] != 64 or B["ls"][0] != 256:
            fails.append(f"{fam}: B roi[0]/ls[0]={B['roi'][0]}/{B['ls'][0]} != 64/256")
        if C["ve"][0] != N:
            fails.append(f"{fam}: tensorC.ve[0]={C['ve'][0]} != N={N}")
        if C["ss"][0] != 4 * N:
            fails.append(f"{fam}: tensorC.ss[0]={C['ss'][0]} != 4*N={4*N}")
        if C["roi"][1] != N * M:
            fails.append(f"{fam}: tensorC.roi[1]={C['roi'][1]} != N*M={N*M}")
        # invariant 2b: the row pitch each operand implies (roi[1] / outer dim)
        if pitch(A, M) != K:
            fails.append(f"{fam}: A pitch {pitch(A, M)} != K={K}")
        if pitch(B, K) != N:
            fails.append(f"{fam}: B pitch {pitch(B, K)} != N={N}")
        if pitch(C, M) != N:
            fails.append(f"{fam}: C pitch {pitch(C, M)} != N={N}")
        # invariant 3: engine 1 carries one row of each operand as its phase
        if e[0][32] != 0 or e[1][32] != K:
            fails.append(f"{fam}: 0x080 {e[0][32]:#x}/{e[1][32]:#x} != 0/K")
        if e[0][76] != 0 or e[1][76] != N:
            fails.append(f"{fam}: 0x130 {e[0][76]:#x}/{e[1][76]:#x} != 0/N")

        # header bits that fix the operand senses
        trans_a = e[0][10] & 1
        trans_b = (e[0][10] >> 1) & 1
        dt_in = (e[0][10] >> 24) & 0xF
        dt_out = (e[0][10] >> 28) & 0xF
        if trans_a != 1 or trans_b != 0:
            fails.append(f"{fam}: header transA/transB = {trans_a}/{trans_b}, expected 1/0")

        rows.append(dict(fam=fam, M=M, N=N, K=K, A=A, B=B, C=C,
                         so_e1_A=e[1][32], so_e1_C=e[1][76], note=note,
                         in_model=in_model, dt=(dt_in, dt_out),
                         base_a=e[0][4], base_b=e[0][6]))

    # ------------------------------ the table --------------------------------
    print("h571 -- 27B MME operand map (card-free, from the vendor goldens)")
    print("descriptor: Gaudi2::Mme::Desc, 728 B / 182 dw;  "
          "A@0x038 B@0x090 C@0x0E8; each: ve[5] ls[5] roi[4] ss[4] so[4]\n")
    hdr = ("family  M   N      K      | A: fcd ss0    roi1     so_e1"
           "  | B: fcd ss0    roi1      ls0 | C: fcd ss0    roi1    so_e1")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        A, B, C = r["A"], r["B"], r["C"]
        print(f"{r['fam']:<7} {r['M']:<3} {r['N']:<6} {r['K']:<6} | "
              f"{A['ve'][0]:<3} {A['ss'][0]:<6} {A['roi'][1]:<8} {r['so_e1_A']:<7} | "
              f"{B['ve'][0]:<3} {B['ss'][0]:<6} {B['roi'][1]:<9} {B['ls'][0]:<3} | "
              f"{C['ve'][0]:<3} {C['ss'][0]:<6} {C['roi'][1]:<8} {r['so_e1_C']:<7}")

    print("\n0x080 = tensorA.startOffset[0]      (engine phase: one A row = K elements)")
    print("0x130 = tensorCOut.startOffset[0]   (engine phase: one C row = N elements)")
    print("implied pitches: A = K, B = N (op=ab), C = N; bases 0x010/0x018 are one")
    print("address each, patched at launch -- a slice moves the base, not a stride\n")

    # --------------------------- the verdicts --------------------------------
    print("sense comparison")
    print(f"  backend weights   fcd = {GGML_WEIGHT_FCD}   (GGML ne[0]=k)   "
          f"MME B in the goldens (op=ab) fcd = {MME_B_FCD_AB}")
    print(f"  backend activ.    fcd = {GGML_ACT_FCD}   (GGML ne[0]=k)   "
          f"MME A (transA=1)            fcd = {MME_A_FCD_AB}")
    print(f"  backend dst       fcd = {GGML_DST_FCD}   (GGML ne[0]=m)   "
          f"MME C                       fcd = {MME_C_FCD}")
    print()
    print("  A  activations : MAP      K-contiguous, pitch K; the shipped f16 path")
    print("                            already casts to [k][n_tok] in scratch")
    print("  C  output      : MAP      N-contiguous, pitch N; MUL_MAT dst ne[0]=m")
    print("  B  weights     : TRANSPOSED against the emitted op=ab goldens")
    print("                    (golden B fcd=N; a llama.cpp weight fcd=K).")
    print("                    FIX = the descriptor's own op=abt, w view {K,N}:")
    print("                    config_parser.cpp:1082-1089 pins abt to")
    print("                      commonDim  xSizes[0] == wSizes[0]  (K)")
    print("                      out width  wSizes[1] == ySizes[0]  (N)")
    print("                      out height xSizes[1] == ySizes[1]  (M)")
    print("                    i.e. x{k,n_tok}, w{k,n}, y{n,n_tok} -- exactly the")
    print("                    MUL_MAT operands. gaudi2_agu_config.cpp:314 writes")
    print("                    header.transB from isTransposed(B) (abt => 1).")
    print("                    NO load transform: GGUF/planar q4_K and any fp16")
    print("                    dequant are already [N][K] with K contiguous.")
    print()
    print("  model membership:")
    for r in rows:
        tag = "model" if r["in_model"] else "STUDY"
        print(f"    {r['fam']:<5} {tag:5} {r['note']}")

    # ------------------------- item 1: the Q8_0 price ------------------------
    print("\nitem 1 -- weight-path price (27B = 27e9 params, 17408x5120 = 89,128,960 el)")
    el = 27e9
    gemm_el = 17408 * 5120
    bpp = {"q4_K": 144 / 256, "Q8_0": 34 / 32, "fp16": 2.0}
    gib = lambda b: b / (1 << 30)
    gb = lambda b: b / 1e9
    resident = {k: el * v for k, v in bpp.items()}
    for k in ("q4_K", "Q8_0", "fp16"):
        print(f"  resident {k:<5}: {gb(resident[k]):7.2f} GB = {gib(resident[k]):6.2f} GiB")
    split = resident["q4_K"] + resident["Q8_0"]
    print(f"  both (q4_K+Q8_0): {gb(split):7.2f} GB = {gib(split):6.2f} GiB  "
          f"({100 * gib(split) / 96:.1f} % of 96 GiB)")
    print(f"  budget 96 GiB - 17 GiB KV = 79 GiB; split leaves "
          f"{96 - gib(split) - 17:.1f} GiB free")

    wall = 576e9      # GEMV/TPC HBM wall, §11.117.3
    mme = 170.0 * (1 << 20) / 346.2e-6   # the MME's own B read, §11.114
    print(f"  MME B read rate: {mme / 1e9:.0f} GB/s (170.0 MiB / 346.2 us)")

    def passtime(fmt):
        fin = gemm_el * bpp[fmt]
        fout = gemm_el * 2.0
        return fin + fout, (fin + fout) / wall, (fin + fout) / mme

    print("\n  per-GEMM pass (17408x5120), linear write:")
    for fmt in ("q4_K", "Q8_0"):
        tr, t_wall, t_mme = passtime(fmt)
        print(f"    {fmt:<5} in {tr / (1 << 20) - 170.0:6.1f} MiB + 170.0 MiB out "
              f"= {tr / (1 << 20):6.1f} MiB -> {t_wall * 1e6:5.0f} us @576 / "
              f"{t_mme * 1e6:5.0f} us @MME")

    print("\n  four paths")
    fp16_gib = gib(resident["fp16"])
    split_gib = gib(split)
    print(f"    a  prepack fp16          : {fp16_gib:6.2f} GiB | decode 50.3 GiB/tok |"
          f" pass 0 us | one-time 69.2 GB ~120 s")
    print(f"    b  q4_K->fp16 ring       :   0.33 GiB | decode 14.1 GiB/tok |"
          f" pass ~396 us | needs the TPC->MME chain (h572)")
    print(f"    c  both resident (shipped): 64.44 GiB | decode 14.1 GiB/tok |"
          f" pass 0 us | 31.56 GiB for KV")
    print(f"    d  Q8_0 dense+q4_K decode: {split_gib:6.2f} GiB | decode 14.1 GiB/tok |"
          f" pass ~474-530 us | no hardware Q8 unpack (decEn is fp8-only)")
    print("    -> production stays on (c); the split is the HBM-pressure fallback,")
    print("       and its per-call pass costs 1.37x the GEMM, so it only pays")
    print("       overlapped (h572). No path violates the 79 GiB falsifier.")

    # --------------------- the deferred card criterion -----------------------
    print("\nitem 2 -- what the deferred card shape must prove")
    print("  card-free first: emit desc_27b_<fam>_e{0,1} with")
    print("    goldens --m 512 --n <N> --k <K> --op abt --blay kn --words --engine <e>")
    print("  and require: A and C words unchanged; tensorB.ve[0]=K, ss[0]=K,")
    print("  roi[1]=N*K; d010 byte0 = 0x03 (transA=1, transB=1); both engines differ")
    print("  only at 0x080 (=K) and 0x130 (=N); brain util 1.0.")
    print("  card: one launch, both engines, 512x5120x5120, A = the shipped f16")
    print("  scratch cast, B = the backend's own [N][K] fp16 buffer (no repack),")
    print("  C = a contiguous dst; correct vs CPU; wall <= 1.05x 123.0 us")

    # ------------------------------- the gate -------------------------------
    print()
    if fails:
        print("GATE RED")
        for f in fails:
            print("  - " + f)
        return 1
    print("GATE GREEN: 6/6 families decode; engine pair differs only at 0x080/0x130;")
    print("A and C map directly; B needs op=abt (a descriptor field), not a repack.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
