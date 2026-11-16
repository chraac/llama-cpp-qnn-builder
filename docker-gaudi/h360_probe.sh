#!/bin/bash
# h360 -- the blk128 OPERAND-SPLIT readback (plan Item 0.2 / Item 1) on the card.
#
# Run inside the device container (cd /mnt/build_gaudi). The dev tree is DIRTY
# by construction (the diagnostic is docker-gaudi/h360_operand_split.patch
# applied to ggml/src/ggml-gaudi/kernels/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c),
# so build_rev.txt is the TIP (27c28b6d7), not the edit.
#
# TRANSPORT (h347/h348 paid for this): run_device.sh ships build_gaudi/ plus
# three files out of docker-gaudi/; a driver is NOT among them. Copy first:
#   cp docker-gaudi/h360_probe.sh build_gaudi/h360_probe.sh
# then, from the builder repo:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h360_probe.sh arm
#
# WHAT IT RUNS: `smoke` (canary, rc must be 0), then ONE q4t_perrow submit at
# rows=4096, n_tok=4, k=256. The kernel selects the readback by descriptor
# SHAPE (rb_pad == 4096 && n_tok == 4 && B == 8 -- the production arms are
# 512/1024); the env seam is the rung's own GAUDI_PERROW_ROWS/_NTOK.
#
# THE TABLE (32 bytes): block 1 (bi=1, the w1 cursor), b = B-1 = 7, col 0,
# r = 0 (row 128 of the item). The acc16 x2 MAC map is
# lane = 128*(p&1) + (p>>1) (h226): position 2r -> lane r, 2r+1 -> lane 128+r,
# so r=0's four-operand group sits at position 0. Rows 64*cc + k carry, for
# chunk cc (k = 0..3):
#   k=0 lo[0]    = x[4cc]            (the even-lane activation byte)
#   k=1 u.v1[0]  = code(128, e+0)    (low nibble of weight byte 0,  pre-ZP)
#   k=2 hi[0]    = x[4cc+1]          (the odd-lane activation byte)
#   k=3 u.v2[0]  = code(128, e+1)    (high nibble of weight byte 0, pre-ZP)
# with e = 7*32 + 4*cc. Every stored f32 ORs 0x70000000 into the top bits
# (h352's non-vacuity tag) so the rung's MAC reference is never "close" and
# every slot prints. Payload = got_bits & 0xFF.
#
# PASS = smoke rc 0, rung rc 0, all 32 rows printed with the marker, and the
# 32 payloads classified against the host expansion (h328_stage/h328_fold_half
# arithmetic, re-derived here in Python): the model anchors 526 / -517 / 162 /
# -88 at b=7 r=0 and the block-1 split v1=-285 / v2=-232 are the pre-card
# control. A fault closes the session.
set -u
cd /mnt/build_gaudi

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
OUT=/mnt/run_logs/gaudi/device
LOG=$OUT/h360_operand_split.log
RBLOG=$OUT/h360_perrow.log
TAB=$OUT/h360_operands.txt
mkdir -p "$OUT"
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GAUDI_PERROW_KERNEL=$KERNEL

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python

echo "=== h360 rev=$REV: blk128 operand split (rows=4096 n_tok=4 k=256, ONE submit) ==="
echo "--- spent artifact (the operand-split body) ---"
ls -l "kernels/${KERNEL}_gaudi2.o" 2>&1
md5sum "kernels/${KERNEL}_gaudi2.o" 2>&1
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt" 2>&1

if [ "${1:-arm}" = "gate" ]; then
    echo "--- gate arm: pre-card model only (no smoke, no submit) ---"
    "$PY" -I - <<'PY'
def code(row, kk):
    h = (row * 2654435761 + kk * 40503) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 2246822519) & 0xFFFFFFFF
    h ^= h >> 15
    return h & 15
NT, NB = 4, 8
q = [[((kk*7 + c*13 + 11) % 61) - 30 for c in range(NT)] for kk in range(256)]
def be(row, b, bi, cc, i):
    r, qi = divmod(i, 2); e = b*32 + 4*cc
    return code(row, e + 2*qi) | (code(row, e + 2*qi + 1) << 4)
ok = True
for bi in range(4):
    a1 = a2 = 0
    row = bi*128
    for cc in range(8):
        wk = 4*(7*8 + cc); w0, w1, w2, w3 = [q[wk+j][0] for j in range(4)]
        b0 = be(row, 7, bi, cc, 0); b1 = be(row, 7, bi, cc, 1)
        a1 += w0*((b0 & 15)-8) + w1*((b0 >> 4)-8)
        a2 += w2*((b1 & 15)-8) + w3*((b1 >> 4)-8)
    print("h360 fold[block %d r=0 b=7 col=0] v1=%d v2=%d sum=%d" % (bi, a1, a2, a1+a2))
    want = {0: (-22, 548), 1: (-285, -232), 2: (156, 6), 3: (45, -133)}[bi]
    ok = ok and (a1, a2) == want
print("h360_gate_model=%s (h342 DRY anchors 526/-517/162/-88; block1 split -285/-232)"
      % ("PASS" if ok else "FAIL"))
PY
    exit $?
fi

echo "=== h360 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h360] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h360] smoke failed - not spending the submit"
    echo "h360_verdict=FAIL(smoke)"
    exit "$rc"
fi

echo "=== h360 submit: rows=4096 n_tok=4 k=256, block1 b=7 r=0 col=0, 8 chunks ==="
GAUDI_PERROW_ROWS=4096 GAUDI_PERROW_NTOK=4 ./gaudi-bringup q4t_perrow > "$RBLOG" 2>&1
rc=$?
echo "[h360] q4t_perrow rc=$rc (log $RBLOG)"
if [ "$rc" -ne 0 ]; then
    echo "--- tail of the rung log ---"
    tail -40 "$RBLOG"
    echo "h360_verdict=FAIL(submit rc=$rc)"
    exit "$rc"
fi

echo "--- parsed rung header ---"
grep -E '^\[H328 (shape|launch|elf|done|blocks)\]' "$RBLOG" 2>&1

"$PY" -I - "$RBLOG" "$TAB" <<'PY'
import re, struct, sys

RB, TAB = sys.argv[1], sys.argv[2]
N = 4096

def code(row, kk):
    h = (row * 2654435761 + kk * 40503) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 2246822519) & 0xFFFFFFFF
    h ^= h >> 15
    return h & 15

NT = 4
q = [[((kk*7 + c*13 + 11) % 61) - 30 for c in range(NT)] for kk in range(256)]

def expected():
    exp = {}
    for cc in range(8):
        kk = 224 + 4*cc
        lo = q[kk][0] & 0xFF            # x[4cc]
        v1 = code(128, kk)              # low nibble of weight byte 0
        hi = q[kk+1][0] & 0xFF          # x[4cc+1]
        v2 = code(128, kk+1)            # high nibble of weight byte 0
        base = 64*cc
        exp[base+0] = ('lo',   cc, lo, q[kk][0])
        exp[base+1] = ('u.v1', cc, v1, v1)
        exp[base+2] = ('hi',   cc, hi, q[kk+1][0])
        exp[base+3] = ('u.v2', cc, v2, v2)
    return exp

pat = re.compile(r'\[H328 row\] m=4096 row=(\d+) bad=(\d+) col=(\d+) got=(\S+)')
rows, lines, badcol, badmarker = {}, 0, set(), set()
for ln in open(RB, encoding='utf-8', errors='replace'):
    m = pat.search(ln)
    if not m:
        continue
    lines += 1
    row, bad, col, gs = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    if bad != 1:
        continue
    if col != 0:
        badcol.add(row)
        continue
    try:
        bits = struct.unpack('<I', struct.pack('<f', float(gs)))[0]
    except (ValueError, OverflowError):
        continue
    if (bits & 0x70000000) != 0x70000000:
        badmarker.add(row)
    rows[row] = bits

exp = expected()
out = open(TAB, 'w', encoding='utf-8')
out.write('# h360 operand table: row chunk operand expected device_word payload\n')
mism, missing, wrongcol, marker_bad = [], [], [], []
for r in sorted(exp):
    name, cc, e, raw = exp[r]
    g = rows.get(r)
    if g is None:
        out.write('row=%4d chunk=%d operand=%-4s exp=%3d got=MISSING\n' % (r, cc, name, e))
        missing.append(r)
        continue
    p = g & 0xFF
    ok = (p == e)
    if not ok:
        mism.append(r)
    if r in badcol:
        wrongcol.append(r)
    if r in badmarker:
        marker_bad.append(r)
    out.write('row=%4d chunk=%d operand=%-4s exp=%3d got=0x%08x payload=%3d %s\n'
              % (r, cc, name, e, g, p, 'OK' if ok else 'MISMATCH'))
out.close()

print('h360 rows_printed=%d table_rows=32 missing=%d wrong_col=%d marker_missing=%d payload_mismatches=%d'
      % (lines, len(missing), len(wrongcol), len(marker_bad), len(mism)))
if missing[:8]:
    print('h360 first missing rows:', ' '.join(map(str, missing[:8])))
if wrongcol[:8]:
    print('h360 first wrong-col rows:', ' '.join(map(str, wrongcol[:8])))
if marker_bad[:8]:
    print('h360 first marker-missing rows:', ' '.join(map(str, marker_bad[:8])))

# the per-chunk v1-half product implied by the DEVICE operands
print('h360 per-chunk v1-half product (device operands, ZP -8 on the weight):')
tot = 0
for cc in range(8):
    base = 64*cc
    def pay(r):
        g = rows.get(r)
        return None if g is None else g & 0xFF
    a, b, c, d = pay(base), pay(base+1), pay(base+2), pay(base+3)
    if None in (a, b, c, d):
        print('  cc=%d MISSING' % cc); continue
    sa = a - 256 if a >= 128 else a
    hi_s = c - 256 if c >= 128 else c
    pr = sa*(b-8) + hi_s*(d-8)
    tot += pr
    print('  cc=%d lo=%d(%d) u.v1=%d hi=%d(%d) u.v2=%d product=%d'
          % (cc, a, sa, b, c, hi_s, d, pr))
print('h360 device-operand v1-half b=7 sum = %d (model -285; h342 card v1 = model+40 = -245)' % tot)

ok = (len(missing) == 0 and len(wrongcol) == 0 and len(marker_bad) == 0
      and len(rows) >= 1 and all(r in rows for r in exp))
print('h360_parse=%s' % ('PASS' if ok else 'FAIL'))
print('h360_operand_mismatches=%d' % len(mism))
print('h360_compare_dump=%s' % TAB)
sys.exit(0 if ok else 1)
PY
rc=$?
echo "[h360] compare rc=$rc"

echo "--- the 32-byte table ---"
cat "$TAB" 2>/dev/null

echo "--- post: hl-smi (a fault would show here) ---"
hl-smi 2>/dev/null | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
echo "--- files ---"
md5sum "kernels/${KERNEL}_gaudi2.o" "$RBLOG" "$TAB" 2>/dev/null
echo "h360_verdict_rc=$rc"
exit "$rc"
