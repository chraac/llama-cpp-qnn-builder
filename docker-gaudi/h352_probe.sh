#!/bin/bash
# h352 -- the SEGMENT-1 READBACK instrument (plan Item 1) on the card.
#
# Run inside the device container (cd /mnt/build_gaudi). Build rev printed
# below; the dev tree is DIRTY by construction (the instrument is
# docker-gaudi/h352_readback.patch applied to
# ggml/src/ggml-gaudi/kernels/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c),
# so build_rev.txt is the TIP (2f770f19b), not the edit.
#
# TRANSPORT (h347/h348 paid for this): run_device.sh ships build_gaudi/ plus
# three files out of docker-gaudi/; a driver is NOT among them. Copy first:
#   cp docker-gaudi/h352_probe.sh build_gaudi/h352_probe.sh
# then, from the builder repo:
#   bash docker-gaudi/run_device.sh --host chraac@192.168.1.115 -- bash h352_probe.sh
#
# WHAT IT RUNS: `smoke` (canary, rc must be 0), then ONE q4t_perrow submit at
# rows=4096, n_tok=4, k=256. The mode knob is GAUDI_PERROW_READBACK=1 (below),
# a DRIVER-level knob that selects the readback descriptor; the kernel cannot
# read env and the host rung is frozen, so the kernel itself gates on the shape
# (rb_pad == 4096 && n_tok == 4 && B == 8 -- production arms are 512/1024):
#   GAUDI_PERROW_READBACK=1 GAUDI_PERROW_ROWS=4096 GAUDI_PERROW_NTOK=4 \
#       ./gaudi-bringup q4t_perrow
#
# WHY rows=4096 AND NOT 2048: the kernel instrument is shape-gated (the kernel
# cannot read env and the host rung is frozen), and q4t_perrow prints only the
# FIRST BAD COLUMN per row. The instrument writes its payload to output column
# 0, and four (role, b) pairs x 1024 packed u32 slots need 4096 output rows.
# At rows=2048 only half the payload is exposed by the rung's per-row dump.
# Eight 512-row bands -> (pair, half):
#   rb=0 (rows    0- 511) pair0 half0   pair0 = (role 0, b=0)
#   rb=1 (rows  512-1023) pair0 half1
#   rb=2 (rows 1024-1535) pair1 half0   pair1 = (role 0, b=7)
#   rb=3 (rows 1536-2047) pair1 half1
#   rb=4 (rows 2048-2559) pair2 half0   pair2 = (role 1, b=0)
#   rb=5 (rows 2560-3071) pair2 half1
#   rb=6 (rows 3072-3583) pair3 half0   pair3 = (role 1, b=7)
#   rb=7 (rows 3584-4095) pair3 half1
# role = weight block bi (0 or 1, the defect's segment-1 map is bi=1);
# half h covers 32-k chunks cc=4h..4h+3 of the role's 2048-B segment.
#
# WHAT THE HOST COMPARES: for each row, the raw v_convert_u4_to_u8_all_b
# output for its band's (item, role, b, cc) against a Python reconstruction of
# h328_stage's weight plane (h328_code). The kernel stores 4 unpacked bytes per
# f32 (little-endian); each unpacked byte is 0..15, so the kernel ORs 0x70 into
# the top byte's free high bits (0x70000000) to make every stored f32 ~1e29+ --
# the rung's MAC reference can then never be "close", so all rows are printed.
# Payload = got_bits & 0x0FFFFFFF.
#
# PASS = smoke rc 0, rung rc 0, exactly 4096 row lines all with bad=1 col=0,
# every payload equal, and every stored word carrying the 0x70000000 marker.
# Budget: ONE container, ONE submit, ZERO model loads. A wedge is fatal.
set -u
cd /mnt/build_gaudi

REV=$(cat build_rev.txt 2>/dev/null || echo unknown)
KERNEL=${GAUDI_PERROW_KERNEL:-gemv_q4_0_lanes_tok_blk128probe}
OUT=/mnt/run_logs/gaudi/device
LOG=$OUT/h352_readback.log
RBLOG=$OUT/h352_perrow.log
CMP=$OUT/h352_compare.txt
mkdir -p "$OUT"
exec > >(tee "$LOG") 2>&1

export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GAUDI_PERROW_KERNEL=$KERNEL
export GAUDI_PERROW_READBACK=1   # the mode knob (selects the readback descriptor)

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python

echo "=== h352 rev=$REV: segment-1 readback (rows=4096 n_tok=4 k=256, ONE submit) ==="
echo "--- spent artifact (the readback body) ---"
ls -l "kernels/${KERNEL}_gaudi2.o" 2>&1
md5sum "kernels/${KERNEL}_gaudi2.o" 2>&1
grep -E "Spill VLM used|VRF registers used" "kernels/${KERNEL}_gaudi2.spill.txt" 2>&1

echo "=== h352 smoke (canary) ==="
./gaudi-bringup smoke
rc=$?
echo "[h352] smoke rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "[h352] smoke failed - not spending the submit"
    echo "h352_verdict=FAIL(smoke)"
    exit "$rc"
fi

echo "=== h352 submit: rows=4096 n_tok=4 k=256, four (role,b) pairs in eight bands ==="
GAUDI_PERROW_READBACK=1 GAUDI_PERROW_ROWS=4096 GAUDI_PERROW_NTOK=4 ./gaudi-bringup q4t_perrow > "$RBLOG" 2>&1
rc=$?
echo "[h352] q4t_perrow rc=$rc (log $RBLOG)"
if [ "$rc" -ne 0 ]; then
    echo "--- tail of the rung log ---"
    tail -40 "$RBLOG"
    echo "h352_verdict=FAIL(submit rc=$rc)"
    exit "$rc"
fi

echo "--- parsed row summary ---"
grep -E '^\[H328 (shape|launch|elf|done|blocks)\]' "$RBLOG" 2>&1

"$PY" -I - "$RBLOG" "$CMP" <<'PY'
import re, struct, sys

RB, CMP = sys.argv[1], sys.argv[2]
NB, NT, N = 8, 4, 4096

# h328_code / h328_stage's blk128 plane, exactly (gaudi-bringup.cpp).
def code(row, kk):
    h = (row * 2654435761 + kk * 40503) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 2246822519) & 0xFFFFFFFF
    h ^= h >> 15
    return h & 15

def plane_byte(item, b, bi, cc, i):
    # input byte i of the 256-B chunk: 2r+q -> low/high nibbles e+2q / e+2q+1
    r, q = divmod(i, 2)
    grow = item * 512 + bi * 128 + r
    e = b * 32 + 4 * cc
    return code(grow, e + 2 * q) | (code(grow, e + 2 * q + 1) << 4)

def expected():
    exp = {}
    # pair p = (role = p>>1, b = 0 or 7); band rb = 2p+h, half h = chunks 4h..4h+3
    for p in range(4):
        role = p >> 1
        b = (NB - 1) if (p & 1) else 0
        for h in range(2):
            rb = 2 * p + h
            row0 = rb * 512
            for k in range(4):
                cc = 4 * h + k
                lows = [(plane_byte(rb, b, role, cc, i) & 15) for i in range(256)]
                highs = [(plane_byte(rb, b, role, cc, i) >> 4) & 15 for i in range(256)]
                vals = lows + highs                      # u.v1 then u.v2
                for s in range(128):
                    u = (vals[4 * s] | (vals[4 * s + 1] << 8) |
                         (vals[4 * s + 2] << 16) | (vals[4 * s + 3] << 24))
                    exp[row0 + k * 128 + s] = u
    return exp

pat = re.compile(r'\[H328 row\] m=4096 row=(\d+) bad=(\d+) col=(\d+) got=(\S+)')
rows, missing, wrongcol, marker_bad, mism = {}, [], [], [], []
lines = 0
for ln in open(RB, encoding='utf-8', errors='replace'):
    m = pat.search(ln)
    if not m:
        continue
    lines += 1
    row, bad, col, gs = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    if bad != 1:
        missing.append(row)          # the MAC reference was "close": row not printed
        continue
    if col != 0:
        wrongcol.append(row)
        continue
    try:
        bits = struct.unpack('<I', struct.pack('<f', float(gs)))[0]
    except (ValueError, OverflowError):
        missing.append(row)
        continue
    if (bits & 0x70000000) != 0x70000000:
        marker_bad.append(row)
    rows[row] = bits

exp = expected()
out = open(CMP, 'w', encoding='utf-8')
out.write('# h352 readback compare: row, expected 4-nibble u32, device word, payload\n')
for r in range(N):
    e = exp[r]
    g = rows.get(r)
    if g is None:
        out.write('row=%4d exp=0x%08x got=MISSING\n' % (r, e))
        continue
    p = g & 0x0FFFFFFF
    ok = (p == e)
    if not ok:
        mism.append(r)
    out.write('row=%4d exp=0x%08x got=0x%08x payload=0x%08x %s\n' %
              (r, e, g, p, 'OK' if ok else 'MISMATCH'))
out.close()

print('h352 rows_printed=%d expected_rows=%d payload_mismatches=%d' %
      (lines, N, len(mism)))
print('h352 missing_bad0=%d wrong_col=%d marker_missing=%d' %
      (len(missing), len(wrongcol), len(marker_bad)))
if missing[:8]:
    print('h352 first missing rows:', ' '.join(map(str, missing[:8])))
if wrongcol[:8]:
    print('h352 first wrong-col rows:', ' '.join(map(str, wrongcol[:8])))
if marker_bad[:8]:
    print('h352 first marker-missing rows:', ' '.join(map(str, marker_bad[:8])))
for p in range(4):
    role = p >> 1
    b = (NB - 1) if (p & 1) else 0
    lo, hi = (2 * p) * 512, (2 * p + 1) * 512 + 512
    nbad = sum(1 for r in mism if lo <= r < hi)
    print('h352 pair%d role=%d b=%d rows=%d..%d mismatches=%d' %
          (p, role, b, lo, hi - 1, nbad))
print('h352 compare dump: %s' % CMP)

ok = (lines == N and not missing and not wrongcol and not marker_bad
      and len(rows) == N and not mism)
print('h352_verdict=%s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
PY
rc=$?
echo "[h352] compare rc=$rc"

echo "--- first 12 compare lines ---"
head -12 "$CMP" 2>/dev/null
echo "--- per-pair tails ---"
grep -E '^row=( 511|1023|1535|2047|2559|3071|3583|4095) ' "$CMP" 2>/dev/null

echo "--- post: hl-smi (a fault would show here) ---"
hl-smi 2>/dev/null | grep -E 'HL-225|Uncor|AIP  Name|=====' || true
echo "--- files ---"
md5sum "kernels/${KERNEL}_gaudi2.o" "$RBLOG" "$CMP" 2>/dev/null
echo "h352_verdict_rc=$rc"
exit "$rc"
