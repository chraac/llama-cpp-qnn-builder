# h238 worker A -- confirmation that the SW_LINEAR fold-convert (linear lane
# order) reproduces the CPU reference rows 0-7 exactly, while the current
# convert options=0 (hardware swizzle = even/odd de-interleave) is the card's
# perm4 control. Imports the preserved tools; does NOT modify them.
import importlib.util, os

TOOLS = os.path.dirname(os.path.abspath(__file__))

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

SF = load("q4_blk128_stagefit")
EM = load("q4_blk128_emul")

REF8 = [484.8125, 1893.125, -537.875, -3316.03125, 483.21875, 1745.5625,
        1514.5625, -1868.09375]
CARD_A = SF.CARD_A          # run feba2ee30 rows 0-4
CARD_B = SF.CARD_B          # run 98e406bb4 (l>>7 build) rows 0-3

DEF = dict(SF.DEF)          # shuf=l, group=True, poss=False, fold=both, epi=natural, nib=False
TOL = SF.TOL

def close(a, b):
    return abs(a - b) <= TOL

print("=== chosen form: convert_short128_to_float128(.., SW_LINEAR) ===")
print("    model: epilogue row order NATURAL (fold lane r -> output row r), P2 fixed")
nat8 = [SF.value(r, r, 'A', DEF) for r in range(8)]
print("  rows 0-7 :", " ".join("%11.5f" % v for v in nat8))
print("  reference:", " ".join("%11.5f" % v for v in REF8))
ok = all(close(nat8[i], REF8[i]) for i in range(8))
print("  EXACT match all 8:", ok, " (tol %g)" % TOL)

print("\n=== control: current body convert options=0 (perm4 de-interleave) ===")
# same within-row stages, epilogue row order the card measured: perm4
cfg_perm = dict(DEF); cfg_perm['epi'] = 'perm4'
va = [SF.value(SF.epi_src(r, 'perm4'), r, 'A', cfg_perm) for r in range(5)]
vb = [SF.value(SF.epi_src(r, 'perm4'), r, 'B7', cfg_perm) for r in range(4)]
print("  run A rows 0-4:", " ".join("%11.5f" % v for v in va), " card A:", " ".join("%11.5f" % v for v in CARD_A))
print("  run B rows 0-3:", " ".join("%11.5f" % v for v in vb), " card B:", " ".join("%11.5f" % v for v in CARD_B))
print("  reproduces card A:", all(close(va[i], CARD_A[i]) for i in range(5)),
      " card B:", all(close(vb[i], CARD_B[i]) for i in range(4)))
print("  (row 0 is identical under both epilogues: perm4_src(0)=0,")

# direct conserved emulator cross-check (P2 = silicon 256/256)
print("\n=== preserved full-pipeline emulator, weight map P2 (2-way) ===")
e8 = EM.rows(EM.P2, 8)
print("  emul rows 0-7:", " ".join("%11.5f" % v for v in e8))
print("  emul == reference all 8:", all(close(e8[i], REF8[i]) for i in range(8)))
print("  emul 4-way P4 row0-4 == card A (the de-interleave the card shows):",
      all(close(EM.rows(EM.P4)[i], CARD_A[i]) for i in range(5)))
print("\nverdict:", "FIT -- SW_LINEAR (linear fold) reproduces reference rows 0-7 exactly"
      if ok else "NO FIT")
