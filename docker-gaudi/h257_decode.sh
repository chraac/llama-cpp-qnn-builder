#!/bin/bash
# h257 -- card-free decode of the captured MME recipe region (plan h257, Items 1-3).
#
# Classifies every nonzero dword of <builder>/tmp_h220/prod_region.bin (md5
# 6effb49ee81af49912586375e59d87a5) against the vendored vendor headers, maps
# each engine group to its dynamic/static ECB list, and prints the
# production-vs-probe static-descriptor delta. No card, no build tree, host
# python only.
#
#   ./h257_decode.sh [capture.bin]
#
# Sources (all under <dev>/intel/Intel_Gaudi3_Software unless noted):
#   qman_fw/engines-arc/include/gaudi2_arc_eng_packets.h   ECB command set
#   qman_fw/engines-arc/include/gaudi2_arc_sched_packets.h dispatch / recipe base
#   qman_fw/engines-arc/include/gaudi2_arc_host_packets.h  arc_fw_recipe_indices_t
#   qman_fw/engines-arc/include/gaudi2_arc_common_packets.h CPU_ID_*, qman_engine_type_t
#   scal/src/platform/gaudi2/gaudi2_nop.cpp                the GC TPC NOP kernel
#   scal/src/infra/packets/common/sched_pkts.cpp           static_ecb_list_off semantics
#   synapse/src/runtime/scal/common/recipe_launcher/recipe_launcher.cpp  the 4 bases
#   <builder>/docker-gaudi/m6_ecb_hbm.c                    the probe's static list
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
IMG="${1:-$HERE/../tmp_h220/prod_region.bin}"

exec python -I - "$IMG" <<'PY'
import hashlib, struct, sys

IMG = sys.argv[1]
EXPECT_MD5 = "6effb49ee81af49912586375e59d87a5"

d = open(IMG, "rb").read()
md5 = hashlib.md5(d).hexdigest()
print("capture   : %s (%d B)" % (IMG, len(d)))
print("md5       : %s  expected %s  %s" % (
    md5, EXPECT_MD5, "MATCH" if md5 == EXPECT_MD5 else "MISMATCH -- STOP"))
if md5 != EXPECT_MD5:
    sys.exit(1)

w = list(struct.unpack("<%dI" % (len(d) // 4), d))

# ---------------------------------------------------------------------------
# ECB command decode (gaudi2_arc_eng_packets.h)
#   eng_arc_cmd_t : LIST_SIZE 0, NOP 1, WD_FENCE_AND_EXE 2, SCHED_DMA 3,
#                   STATIC_DESC_V2 4, SFG 5, RESET_SOSET 6        (:39-48)
# ---------------------------------------------------------------------------
CMD = {0: "LIST_SIZE", 1: "NOP", 2: "WD_FENCE_AND_EXE", 3: "SCHED_DMA",
       4: "STATIC_DESC_V2", 5: "SFG", 6: "RESET_SOSET"}
SRC = {0: "eng:1150 eng_arc_cmd_list_size_t",
       1: "eng:938 eng_arc_cmd_nop_t",
       2: "eng:1016 eng_arc_cmd_wd_fence_and_exec_t",
       3: "eng:1051 eng_arc_cmd_sched_dma_t",
       4: "eng:975 eng_arc_cmd_static_desc_v2_t",
       5: "eng:1087 eng_arc_cmd_sfg_t",
       6: "eng:1116 eng_arc_cmd_reset_soset_t"}

def bits(v, sh, width):
    return (v >> sh) & ((1 << width) - 1)

def decode(w0):
    c = bits(w0, 0, 4)
    y = bits(w0, 4, 1)
    if c == 0:
        return dict(cmd=c, yield_=y, topology_start=bits(w0, 5, 1),
                    reserved=bits(w0, 6, 2), list_size=bits(w0, 8, 24), size=4)
    if c == 1:
        return dict(cmd=c, yield_=y, dma_completion=bits(w0, 5, 3),
                    switch_cq=bits(w0, 8, 1), padding=bits(w0, 9, 23),
                    size=4 + 4 * bits(w0, 9, 23))
    if c == 2:
        return dict(cmd=c, yield_=y, dma_completion=bits(w0, 5, 3),
                    reserved=bits(w0, 8, 19), wd_ctxt_id=bits(w0, 27, 3), size=4)
    if c == 3:
        return dict(cmd=c, yield_=y, addr_index=bits(w0, 5, 3),
                    size_bytes=bits(w0, 8, 10), gc_ctxt_offset=bits(w0, 18, 14),
                    size=8)
    if c == 4:
        return dict(cmd=c, yield_=y, reserved=bits(w0, 5, 3),
                    cpu_index=bits(w0, 8, 8), size_bytes=bits(w0, 16, 13),
                    addr_index=bits(w0, 29, 3), size=8)
    if c == 5:
        return dict(cmd=c, yield_=y, switch_cq=bits(w0, 5, 1),
                    reserved=bits(w0, 6, 11), sob_inc_value=bits(w0, 17, 15),
                    size=4)
    return dict(cmd=c, yield_=y, size=8)

def show(off, w0, extra=""):
    x = decode(w0)
    c = x["cmd"]
    fields = ", ".join("%s=%s" % (k, x[k]) for k in x
                       if k not in ("cmd", "size") and k != "yield_")
    print("  0x%03X  %08x  %-18s yield=%d %s%s" % (
        off, w0, CMD.get(c, "UNDEFINED(%d)" % c), x["yield_"], fields, extra))
    return x

def parse_dynamic(base, end, name):
    print("\n[%s] dynamic ECB at 0x%03X..0x%03X (DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE=256)"
          % (name, base, end - 1))
    off = base
    first = True
    while off < end:
        w0 = w[off // 4]
        if w0 == 0:
            print("  0x%03X  %08x  ZERO (padding)" % (off, w0))
            off += 4
            continue
        marker = " (first word)" if first else ""
        x = show(off, w0, marker)
        first = False
        step = x["size"]
        if x["cmd"] == 3:                      # SCHED_DMA second dword
            print("  0x%03X  %08x  sched_dma.addr_offset (recipe base + offset)"
                  % (off + 4, w[off // 4 + 1]))
        off += step
    assert off == end, "list did not end on the chunk boundary: 0x%X vs 0x%X" % (off, end)
    print("  -> chunk closes exactly at 0x%X (%d B)" % (end - 1, end - base))
    return first

def parse_static(base, name, n_entries, missing_align_nop):
    """Static ECB chunk. The captured entries are STATIC_DESC_V2-shaped but
    carry cmd_type = 5, so decode them with BOTH layouts and report both."""
    print("\n[%s] static ECB at 0x%03X (chunk %d B)" % (name, base, 256))
    off = base
    hdr = show(off, w[off // 4])
    assert hdr["cmd"] == 0 and hdr["list_size"] == 256, "static chunk header?"
    off += 4
    if missing_align_nop:
        print("  note: NO nopForListSizeAlignment at +0x%X (production's graph-"
              "compiler list; the eager template writes one here)" % (off - base))
    entries = []
    for i in range(n_entries):
        w0, w1 = w[off // 4], w[off // 4 + 1]
        x = decode(w0)
        # STATIC_DESC_V2 field layout applied regardless of the cmd nibble
        sd = dict(cmd=bits(w0, 0, 4), yield_=bits(w0, 4, 1),
                  cpu_index=bits(w0, 8, 8), size_bytes=bits(w0, 16, 13),
                  addr_index=bits(w0, 29, 3))
        print("  0x%03X  %08x %08x  entry[%d] cmd_type=%d"
              % (off, w0, w1, i, sd["cmd"]))
        print("           static-desc layout: cpu_index=%d size=%d "
              "(0x%X) addr_index=%d addr_offset=0x%X"
              % (sd["cpu_index"], sd["size_bytes"], sd["size_bytes"],
                 sd["addr_index"], w1))
        if sd["cmd"] == 5:
            print("           literal header decode: cmd 5 = SFG "
                  "(gaudi2_arc_eng_packets.h:43); switch_cq=%d reserved=%d "
                  "sob_inc_value=%d  <- not a descriptor"
                  % (x["switch_cq"], x["reserved"], x["sob_inc_value"]))
        entries.append((off, sd, w1))
        off += 8
    sw = show(off, w[off // 4])
    assert sw["cmd"] == 1, "expected NOP switch after static entries"
    off += 4
    pad = show(off, w[off // 4])
    assert pad["cmd"] == 1
    off += pad["size"]
    assert off == base + 256, "static chunk does not close at +0x100: 0x%X" % off
    print("  -> chunk closes exactly at 0x%X (%d B)" % (off - 1, off - base))
    return entries

# ---------------------------------------------------------------------------
# Item 1 -- region layout and every nonzero word
# ---------------------------------------------------------------------------
print("\n=== Item 1: capture layout ===")
print("  0x000..0x0FF  GC TPC NOP kernel code (recipe base idx 7, PRG-DATA)")
print("  0x100..0x1FF  MME dynamic ECB list (group 0)")
print("  0x200..0x2FF  MME static ECB, engine 0")
print("  0x300..0x3FF  MME static ECB, engine 1")
print("  0x400..0x4FF  TPC dynamic ECB list (group 1)")
print("  0x500..0x5FF  TPC static ECB")
tail = [(i * 4, v) for i, v in enumerate(w) if i * 4 >= 0x600 and v]
print("  0x600..0xFFF  %s" % ("all zero" if not tail else "NONZERO: %r" % tail))

# the scal G2 NOP kernel (scal/src/platform/gaudi2/gaudi2_nop.cpp), 4-dword bundles
SCAL_NOP = [
    (0x007c0003, 0xa0000000, 0x00001002, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x00000080, 0x00040000, 0x00000000, 0x00000000),
    (0x007c0000, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
    (0x007c0003, 0xe0000000, 0x00000003, 0x00000000),
]
print("\n[GC TPC NOP kernel] 0x000..0x0FF, 16 TPC VLIW bundles of 4 dwords")
print("  source: scal/src/platform/gaudi2/gaudi2_nop.cpp tpc_nop_kernel[] "
      "(llvm-objdump --triple tpc --mcpu=gaudi2)")
scal_hits = 0
for b in range(16):
    t = tuple(w[4 * b:4 * b + 4])
    hit = t in SCAL_NOP
    scal_hits += hit
    print("  bundle %2d @0x%03X  %s  %s" % (
        b, 4 * b * 4, " ".join("%08x" % v for v in t),
        "== scal NOP bundle" if hit else "(variant bundle, same kernel class)"))
print("  %d/16 bundles identical to scal's copy; all 64 dwords are TPC VLIW"
      " instruction fields, not ARC/QMAN packets" % scal_hits)

# ---------------------------------------------------------------------------
# Item 2 -- dynamic lists (both groups) and the pointer test
# ---------------------------------------------------------------------------
print("\n=== Item 2: group -> list -> first opcode ===")
parse_dynamic(0x100, 0x200, "group 0 MME")
parse_dynamic(0x400, 0x500, "group 1 TPC")

g0_dyn = w[0x100 // 4]
g1_dyn = w[0x400 // 4]
print("""
  SCHED_GROUP_MME_COMPUTE = 0 (scal gaudi2_stream_pkts.h:191, qman_engine_type_t
    gaudi2_arc_common_packets.h:118) -> dynamic core+0x8100 (capture 0x100),
    static = dynamic + 1 chunk = 0x8200 (capture 0x200), static_ecb_list_eng_offset
    = 1 chunk -> engine-specific chunk 0x8300 (capture 0x300).
  SCHED_GROUP_TPC_COMPUTE = 1 -> dynamic core+0x8400 (capture 0x400),
    static = 0x8500 (capture 0x500), eng_offset 0.
  The faulted CPs are DCORE0_TPC0..5 = CPU_ID_TPC_QMAN_ARC0..5 = 6..11
    (gaudi2_arc_common_packets.h:30-35): group 1 (TPC).
  group 1 first word 0x%08x = ECB_CMD_LIST_SIZE (list_size=%d,
  topology_start=%d) -- a VALID engine-ARC command; the chunk is a complete
  empty list (NOP switch + NOP pad 61) closing exactly at 0x500.
  VERDICT: the group-pointer hypothesis (0x400 is a bad list) is DEAD.""" % (
    g1_dyn, bits(g1_dyn, 8, 24), bits(g1_dyn, 5, 1)))

# ---------------------------------------------------------------------------
# Item 3 -- static lists, production vs probe
# ---------------------------------------------------------------------------
print("\n=== Item 3: static ECB lists (production) ===")
mme0 = parse_static(0x200, "group 0 MME engine 0", 3, True)
mme1 = parse_static(0x300, "group 0 MME engine 1", 3, True)
tpc = parse_static(0x500, "group 1 TPC", 1, True)

print("""
  cross-checks:
   - engine 1's engine-desc addr_offset 0x%X == engine 0's 0x%X + size 0x%X
     -> the engine-desc blob size is %d (0x%X), and the blob base is +0x10.
   - all 7 static entries (3+3 MME + 1 TPC) carry cmd_type 5; every vendored
     header defines ECB_CMD_STATIC_DESC_V2 = 4 and ECB_CMD_SFG = 5
     (gaudi2_arc_eng_packets.h:43-44); the older reference-FW header
     (hl-thunk-open/tests/engines-arc/common/include/arc_eng_packets.h:18-25)
     defines 5 = ECB_CMD_ARM_MON. No vendored header puts STATIC_DESC at 5.
   - field-for-field the entries are eng_arc_cmd_static_desc_v2_t
     (cpu_index/size:13/addr_index:3/addr_offset); read literally as SFG the
     reserved field is non-zero (0x20100005 -> 1024) and the following dword
     decodes as a second LIST_SIZE(0), i.e. an invalid list. The static-desc
     layout is the only coherent reading; only the cmd nibble is off.""" % (
    mme1[2][2], mme0[2][2], mme1[2][2] - 0x10, mme1[2][2] - 0x10,
    mme1[2][2] - 0x10))

print("""
  production vs probe static descriptor (m6_ecb_hbm.c:470-481 full arm):
  field                production capture              probe
  cmd_type             5 (all 7 entries)               4 STATIC_DESC_V2
  list-size align NOP  absent (desc[0] at +0x04)       present (desc[0] at +0x08)
  patching desc        cpu 0/1, size 32, idx 0, off 0  size 32, idx 0, off 0
  latency-WA desc      size 16, idx 1, off 0           size 16, idx 1, off 0x580
  engine-desc desc     size %d, idx 1, off 0x10/0x%X   size 704, idx 1, off 0/704
  list_size            256                             256
  NOP switch / pad     switch 1 / pad 55               switch 1 / pad 54 (extra NOP)

  NOTE (correction to h253 Item 3): the engine-desc size is %d (0x%X), not 232
  -- h253 masked the 13-bit size field (bits 16..28) to 8 bits; 0x%X is also
  the engine-1 stride (0x%X - 0x10). The semantic delta is the cmd_type field.""" % (
    mme1[2][2] - 0x10, mme1[2][2], mme1[2][2] - 0x10, mme1[2][2] - 0x10,
    mme1[2][2] - 0x10, mme1[2][2]))

print("\n=== recipe bases (production semantics, recipe_launcher.cpp addBaseAddresses) ===")
print("""  {PATCHABLE, NON_PATCHABLE, DYNAMIC, tpcNopKernelBaseAddress}
  indices {PATCHING=0, EXECUTE=1, DYNAMIC=2, NOP_KERNEL=7}
    (arc_fw_recipe_indices_t, gaudi2_arc_host_packets.h:107-113)
  production addresses: dcore+0x600, dcore+0x000, hbm_shared+0x0, hbm_shared+0x8000
  The captured window is hbm_shared+0x8000: it holds the GC TPC NOP kernel
  (0x000) and the ECB lists (0x100+). It does NOT hold the patching blob,
  latency-WA blob or engine-desc blob those descriptors address (they live in
  the dcore pool at recipe idx 0/1).
  h255's launch program registered the 4 bases with indices {0,1,2,3}, not
  {0,1,2,7}: recipe_base_index3 must be 7 (NOP_KERNEL_ADDR_BASE) for the TPC
  dispatch's use_gc_nop=1 path (sched_pkts.cpp:82 "use the address set for the
  GC's NOP-Kernel ... instead of SCAL's SRAM supplied address").""")
PY
