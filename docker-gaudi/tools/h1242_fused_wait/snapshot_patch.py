# h1242: the ONE change the scratch snapshot carries vs the dev tree (dev fbc873694).
# MSVC rejects `packet_wreg_bulk pkt = {};` (C2466: a local holding a zero-sized
# array member cannot be value-initialized). 8 = the packet's header bytes
# (size64, ctl, reg_offset), i.e. exactly what `= {}` zeroed. The emitted
# bytes are unaffected: the emitters set every header field before append().
import sys, hashlib
p = sys.argv[1]
b = open(p, 'rb').read()
old = b"    packet_wreg_bulk pkt = {};"
new = (b"    packet_wreg_bulk pkt; memset(&pkt, 0, 8);  "
       b"// h1242 snapshot: MSVC cannot value-init a zero-sized array member; 8 = the header bytes")
assert b.count(old) == 1, b.count(old)
open(p, 'wb').write(b.replace(old, new))
print("patched", p, hashlib.sha256(b).hexdigest()[:12], "->", hashlib.sha256(b.replace(old, new)).hexdigest()[:12])
