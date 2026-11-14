#!/usr/bin/env bash
# h284 -- the h277 minimal launch carrier + a synthetic QMAN instruction stream
#         at the descriptor target, image offset 0x8020.
#
# The h277 image's descriptor target is the static ECB descriptor
# {cmd=5 cpu=254(ALL) size=128 addr_index=0 offset=0x20} -> region+0x8020.
# addr_index 0 is PATCHING_ADDR_BASE (Intel_Gaudi3_Software
# synapse/include/internal/define_synapse_common.hpp:111-117: PATCHING=0,
# EXECUTE=1, DYNAMIC=2, NOP_KERNEL=7), so the 128-B chunk at +0x20 is that
# base's CB.  The
# captured bytes there are TPC VLIW whose packet-id field is 0, which the QMAN CP
# rejects (h277).  This driver patches ONLY the target bytes and leaves every
# other byte of h277_min_image.8020.bin intact:
#
#   --stream nop16   PRIMARY.  16 x PACKET_NOP from the vendor struct
#                    struct packet_nop { __u32 reserved; __u32 ctl; } with the
#                    opcode at ctl bits 24-28 (PACKET_HEADER_PACKET_ID_SHIFT=56
#                    of the 64-bit word) -> dwords {0x00000000, 0x0A000000},
#                    filling the full 128-B descriptor chunk 0x8020..0x809F.
#                    Nothing of the captured VLIW survives inside the chunk.
#                    NOTE: this overwrites 128 B of the GC NOP TPC kernel bundle
#                    (0x8000..0x80FF).  With use_gc_nop=1 the ring also
#                    registers index 7 = NOP_KERNEL_ADDR_BASE at the same
#                    region+0x8000, so that combination corrupts the kernel the
#                    TPCs would run -- keep it card-free ("not for submission").
#                    The card arm is: --use-gc-nop 0 --stream nop16 (index 7
#                    unregistered; only the patching base is registered).
#   --stream nop1    CONTROL (never passes).  One PACKET_NOP at 0x8020; the
#                    captured bytes are untouched from 0x8028.  If the CP took
#                    the write it should fault at 0x8028 on the captured VLIW;
#                    if it never took the write it faults at 0x8020 with the old
#                    word.  Do not submit it first.
#   --stream wregbulk  SECONDARY, prepared not submitted.  The vendor's
#                    patching chunk is exactly ONE PACKET_WREG_BULK (id 2), not a
#                    NOP stream: PatchingBlobsBuffer (gaudi2 recipe/
#                    template_structs.h:42-56) is WrRegBulk<cacheBaseRegBase,
#                    tensorsNr*8>; cacheBaseRegBase = offsetof(block_qman,
#                    qman_wr64_base_addr0) + QMAN_BLOCK_BASE = 0x900 + 0xA000 =
#                    0xA900 (verified by compiling the vendor qman_regs.h).  A
#                    128-B chunk = 8-B header + 15 x 8-B values (size64=15,
#                    = maxTpcTensorsNr); ctl = pred 0, reg_offset 0xA900,
#                    opcode 2, eng_barrier 0, swtc 0 (init(false)), msg_barrier 1
#                    (wreg_bulk::init) -> 0x82a90000.  The VALUES are the one
#                    thing not sourceable (production's patching blob was never
#                    dumped): 15 zero u64s, a stated placeholder.
#   --stream cblist  NOT BUILT.  struct packet_cb_list has two u64 address
#                    fields (index_addr, table_addr) whose values are runtime
#                    device VAs; they cannot be sourced at assemble time, and
#                    the static TPC list at image+0x8500 is a
#                    LIST_SIZE+STATIC_DESC list, not a CB_LIST index+16-B-entry
#                    table.  The driver names both fields and exits non-zero.
#
# The launch ring is h277's, unchanged: the target content is not carried in the
# ring, so no arm needs a new ring byte.  pi is 132 (0x84) with use_gc_nop=0
# (the card arm; dispatch word 0x0000c407) and 140 (0x8c) with use_gc_nop=1
# (dispatch word 0x0000c607; not for submission), both matching the h277
# gcnop0/gcnop1 references byte for byte.
#
# Modes (none of them open /dev/accel):
#   build     write and compile h284_assemble.c + h284_ring.c
#   assemble  emit h284_base.bin (gated byte-identical to h277's 0x8020 image),
#             patch the selected arm, print the packet-id bit proof and the
#             byte-diff proof, print every image md5
#   simulate  build the minimal launch ring in host memory, print pi + windows,
#             and compare the output to h277's gcnop reference
#   all       build; assemble; simulate
#
# Usage: ./h284_qman.sh <mode> <capdir> [outdir]
#            [--stream nop16|nop1|wregbulk|cblist] [--use-gc-nop 0|1]
#   capdir  holds manifest.txt, program_data.bin, g1_1_dynamic.bin, g1_1_static.bin
#   outdir  defaults to <capdir>/h284out
#
# Records (standing rule 1, already-tested arms are cited, not re-run):
#   - mme-code-research.md banner table: h277 decoded the target as TPC VLIW
#     with packet id 0 and recorded "no genuine QMAN NOP stream exists anywhere
#     in the capture"; h267/h274 delivered the list (the minimal image reaches
#     the CP, pi=140) and h277's use_gc_nop=0 arm reproduced the identical fault.
#   - mme-code-research.md section 11.34: "a QMAN NOP {0, 0x0A000000} is the
#     plumbing test", and the scal_test_compute_ecblist equivalence rows: the CB
#     is a separate buffer of QMAN NOP packets {0, 0x0A000000}.  That is the
#     vendor-legal content class used here; its placement at the descriptor
#     target is the new variable.
#   - h220: packet-id 0 is rejected; this arm tests the fix, not the decode.
#   - vendor structs: intel/hl-thunk-open/include/specs/gaudi2/gaudi2_packets.h
#     (packet_nop, packet_cb_list); CB_LIST size_desc=0 (ENTRY_SIZE_16B is the
#     only supported size) from hl-thunk-open tests/gaudi2/hlthunk_tests_gaudi2.c.
set -u

STREAM=nop16
USE_GC_NOP=0
H277_BASE=${H277_BASE:-}
POS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --stream)      STREAM=${2:-}; shift 2 ;;
        --stream=*)    STREAM=${1#*=}; shift ;;
        --use-gc-nop)  USE_GC_NOP=${2:-}; shift 2 ;;
        --use-gc-nop=*) USE_GC_NOP=${1#*=}; shift ;;
        --desc-base|--desc-base=*)
            echo "STOP: h284 fixes the target at 0x8020 (the descriptor's addr_index 0 / offset 0x20)"
            exit 2 ;;
        -*) echo "unknown option $1"; exit 2 ;;
        *)  POS+=("$1"); shift ;;
    esac
done
MODE=${POS[0]:-all}
CAPDIR=${POS[1]:-}
OUTDIR=${POS[2]:-}

case "$USE_GC_NOP" in 0|1) ;; *) echo "STOP: --use-gc-nop must be 0 or 1"; exit 2 ;; esac
case "$STREAM" in
    nop16)    PATCH_LEN=128 ;;
    nop1)     PATCH_LEN=8 ;;
    nop2)     echo "STOP: --stream nop2 was dropped (h284-A: nop16 fills the 128-B descriptor chunk)"; exit 2 ;;
    wregbulk) PATCH_LEN=128 ;;
    cblist)   PATCH_LEN=0 ;;
    *)        echo "STOP: --stream must be nop16|nop1|wregbulk|cblist"; exit 2 ;;
esac

[ -n "$CAPDIR" ] || { echo "usage: $0 build|assemble|simulate|all <capdir> [outdir] [--stream nop16|nop1|wregbulk|cblist] [--use-gc-nop 0|1]"; exit 2; }
[ -d "$CAPDIR" ] || { echo "STOP: capdir $CAPDIR not found"; exit 2; }
[ -n "$OUTDIR" ] || OUTDIR=$CAPDIR/h284out
mkdir -p "$OUTDIR"
DIR=$(cd "$(dirname "$0")" && pwd)
H277DIR=${H277DIR:-$(cd "$OUTDIR/../h277out" 2>/dev/null && pwd || true)}
H277_BASE=${H277_BASE:-$H277DIR/h277_min_image.8020.bin}

write_assemble()
{
    cat > "$OUTDIR/h284_assemble.c" <<'ASM'
/* h284 -- assemble the minimal one-group launch image from a capture manifest.
 *
 * This is h277's assembler, unchanged in behavior: only three captured regions
 * land, at the production-relative offsets the capture itself reports:
 *   program-data            -> 0x8000 (the GC NOP kernel bundle, 256 B)
 *   list-dynamic, group 1   -> 0x8400 (TPC dynamic ECB list)
 *   list-static,  group 1   -> 0x8500 (TPC static ECB list)
 * A missing source is a hard stop (the pre-card falsifier: name the byte).
 * The 4-byte static-descriptor addr_offset is the only byte this tool writes:
 * it is the captured 0x20 (h284 always writes 0x20; the stream patch happens
 * afterwards, in the shell driver).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define IMGSZ     (64u * 1024u)
#define NOP_OFF   0x8000u
#define DYN_OFF   0x8400u
#define STA_OFF   0x8500u

static unsigned char img[IMGSZ];

static int place(const char *dir, const char *file, unsigned off, unsigned size)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    if ((uint64_t)off + size > IMGSZ) {
        fprintf(stderr, "[min] %s at 0x%x size %u out of image\n", file, off, size);
        return -1;
    }
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    if (fread(img + off, 1, size, f) != size) {
        fprintf(stderr, "[min] short read %s\n", path);
        fclose(f);
        return -1;
    }
    fclose(f);
    printf("[min] %-24s -> 0x%05x (%u B)\n", file, off, size);
    return 0;
}

static void dump_words(const char *tag, unsigned off, unsigned n)
{
    printf("[min] %s @0x%05x:", tag, off);
    for (unsigned i = 0; i < n; i++) {
        uint32_t w;
        memcpy(&w, img + off + 4u * i, 4);
        printf(" %08x", w);
    }
    printf("\n");
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s capdir out.bin [layout.txt] [desc_off]\n", argv[0]); return 2; }
    const char *dir = argv[1];
    /* the descriptor target offset: h284 always uses the captured 0x20 */
    unsigned desc_off = 0x20u;
    if (argc > 4) {
        char *end = NULL;
        unsigned long v = strtoul(argv[4], &end, 0);
        if (!end || *end || (v != 0u && v != 0x20u)) {
            fprintf(stderr, "[min] desc_off '%s' is not 0 or 0x20\n", argv[4]);
            return 2;
        }
        desc_off = (unsigned)v;
    }
    char mpath[1024];
    snprintf(mpath, sizeof(mpath), "%s/manifest.txt", dir);
    FILE *m = fopen(mpath, "r");
    if (!m) { perror(mpath); return 2; }

    int have_prog = 0, have_dyn = 0, have_sta = 0;
    char line[1024];
    while (fgets(line, sizeof(line), m)) {
        char kind[64], file[512];
        unsigned long long dev;
        unsigned size;
        int idx, grp;
        unsigned off;
        if (line[0] == '#') continue;
        if (sscanf(line, "REGION\t%63s\t%511s\t%llx\t%u\t%d\t%x\t%d",
                   kind, file, &dev, &size, &idx, &off, &grp) != 7) continue;
        if (!strcmp(kind, "program-data")) {
            if (size != 256) { fprintf(stderr, "[min] program-data is %u B, expected 256\n", size); return 3; }
            if (place(dir, file, NOP_OFF, size)) return 3;
            have_prog = 1;
        } else if (!strcmp(kind, "list-dynamic") && grp == 1) {
            if (off != DYN_OFF) { fprintf(stderr, "[min] group 1 dynamic at rel 0x%x, expected 0x%x\n", off, DYN_OFF); return 3; }
            if (place(dir, file, DYN_OFF, size)) return 3;
            have_dyn = 1;
        } else if (!strcmp(kind, "list-static") && grp == 1) {
            if (off != STA_OFF) { fprintf(stderr, "[min] group 1 static at rel 0x%x, expected 0x%x\n", off, STA_OFF); return 3; }
            if (place(dir, file, STA_OFF, size)) return 3;
            have_sta = 1;
        }
    }
    fclose(m);
    if (!have_prog) { fprintf(stderr, "[min] MISSING BYTE: manifest has no program-data (NOP kernel bundle)\n"); return 4; }
    if (!have_dyn)  { fprintf(stderr, "[min] MISSING BYTE: manifest has no group 1 dynamic list\n"); return 4; }
    if (!have_sta)  { fprintf(stderr, "[min] MISSING BYTE: manifest has no group 1 static list\n"); return 4; }

    /* --- decode the two lists to prove they are the already-decoded shapes --- */
    {
        uint32_t w;
        memcpy(&w, img + DYN_OFF, 4);
        unsigned cmd = w & 0xf, topo = (w >> 5) & 1, lsz = w >> 8;
        memcpy(&w, img + DYN_OFF + 4, 4);
        unsigned nop_cmd = w & 0xf, sw = (w >> 8) & 1;
        memcpy(&w, img + DYN_OFF + 8, 4);
        unsigned pad_cmd = w & 0xf, pad = w >> 9;
        printf("[min] dynamic: LIST_SIZE cmd=%u topology_start=%u list_size=%u; "
               "NOP cmd=%u switch_cq=%u; NOP pad cmd=%u count=%u -> closes at 0x%x\n",
               cmd, topo, lsz, nop_cmd, sw, pad_cmd, pad, 8u + 4u + 4u * pad);

        uint32_t sd, so;
        memcpy(&w, img + STA_OFF, 4);
        cmd = w & 0xf; topo = (w >> 5) & 1; lsz = w >> 8;
        memcpy(&sd, img + STA_OFF + 4, 4);
        memcpy(&so, img + STA_OFF + 8, 4);
        unsigned scmd = sd & 0xf, cpu = (sd >> 8) & 0xff, sz = (sd >> 16) & 0x1fff, idx = sd >> 29;
        unsigned last;
        memcpy(&w, img + STA_OFF + 12, 4);
        unsigned sw2 = (w >> 8) & 1, c2 = w & 0xf;
        memcpy(&w, img + STA_OFF + 16, 4);
        last = (w & 0xf) == 1 ? (w >> 9) : 0;
        printf("[min] static : LIST_SIZE cmd=%u topology_start=%u list_size=%u; "
               "STATIC_DESC cmd=%u cpu=%u size=%u addr_index=%u offset=0x%x; "
               "NOP cmd=%u switch_cq=%u; NOP pad count=%u\n",
               cmd, topo, lsz, scmd, cpu, sz, idx, so, c2, sw2, last);
        if (scmd != 5 || cpu != 254 || sz != 128 || idx != 0 || so != 0x20) {
            fprintf(stderr, "[min] static descriptor is not the captured shape\n");
            return 5;
        }
        /* the one selected byte: the descriptor's 4-byte addr_offset */
        memcpy(img + STA_OFF + 8, &desc_off, 4);
        printf("[min] descriptor addr_offset = captured 0x20 -> written 0x%x (target base[0]+0x%x)\n",
               desc_off, desc_off);
        if ((unsigned)(NOP_OFF + desc_off) + sz > NOP_OFF + 256u) {
            fprintf(stderr, "[min] descriptor target runs past the NOP bundle\n");
            return 5;
        }
        printf("[min] descriptor target = base[0]+0x%x, %u B = image+0x%x..0x%x (inside the NOP bundle)\n",
               desc_off, sz, NOP_OFF + desc_off, NOP_OFF + desc_off + sz);
        dump_words("static-desc", STA_OFF, 4);
        dump_words("nop-kernel", NOP_OFF, 4);
    }

    FILE *o = fopen(argv[2], "wb");
    if (!o) { perror(argv[2]); return 2; }
    if (fwrite(img, 1, IMGSZ, o) != IMGSZ) { perror("write"); return 2; }
    fclose(o);
    printf("[min] wrote %s (%u B)\n", argv[2], IMGSZ);

    if (argc > 3) {
        FILE *l = fopen(argv[3], "w");
        if (!l) { perror(argv[3]); return 2; }
        fprintf(l, "# h284 minimal launch image layout (h277 assembler)\n");
        fprintf(l, "offset\tsize\tcontent\tsource\n");
        fprintf(l, "0x00000\t0x8000\tzero\t(none)\n");
        fprintf(l, "0x08000\t256\tGC NOP kernel bundle\tmanifest program-data\n");
        fprintf(l, "0x08100\t0x300\tzero\t(none)\n");
        fprintf(l, "0x08400\t256\tTPC group dynamic ECB list (LIST_SIZE+NOP switch+NOP pad 61)\tmanifest list-dynamic grp=1\n");
        fprintf(l, "0x08500\t256\tTPC group static ECB list (LIST_SIZE+STATIC_DESC cpu254/128/+0x20+NOP+NOP pad 59)\tmanifest list-static grp=1\n");
        fprintf(l, "0x08600\t0x7A00\tzero\t(none)\n");
        fclose(l);
        printf("[min] layout -> %s\n", argv[3]);
    }
    return 0;
}
ASM
}

write_ring()
{
    cat > "$OUTDIR/h284_ring.c" <<'RING'
/* h277 -- simulate the minimal launch ring card-free.
 *
 * h274's ring plus one switch: use_gc_nop.  When 1 (h274's shot stream) the
 * dispatch sets use_gc_nop and the recipe block registers indices {0,7}; when
 * 0 the dispatch clears use_gc_nop and the recipe block registers index 0
 * only (index 7 is the ARC_FW_IDX_NOP_KERNEL_ADDR_BASE and is not forced).
 *
 * Mirrors m6_ecb_replay.c's ring_place/ring_pad_to and launch program with the
 * MME group removed, so the printed cursor is the pi the replay would submit.
 * The packet structs are copied verbatim from the captured
 * gaudi2_arc_sched_packets.h; layout is checked at run time (the card host's
 * gcc puts update_recipe.recipe_base_addr at offset 8 -- the value that makes
 * the h264 arm's log line "program 1412 bytes" reproduce exactly; clang puts
 * it at 10, which would print 1414).
 *
 * No device access, no scal: the core address is a placeholder (pi does not
 * depend on it).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

#define SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER          3
#define SCHED_COMPUTE_ARC_CMD_FENCE_INC_IMMEDIATE       4
#define SCHED_COMPUTE_ARC_CMD_NOP                       5
#define SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2          6
#define SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 7
#define SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER       8
#define SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2     9

struct sched_arc_cmd_nop_t {
    uint32_t opcode:5;
    uint32_t padding_count:27;
    uint32_t padding[0];
} __attribute__ ((aligned(4), __packed__));

struct sched_arc_cmd_update_recipe_base_v2_t {
    uint32_t opcode:5;
    uint32_t num_recipe_addrs:3;
    uint32_t num_engine_group_type:8;
    union {
        struct {
            uint16_t recipe_base_index0:4;
            uint16_t recipe_base_index1:4;
            uint16_t recipe_base_index2:4;
            uint16_t recipe_base_index3:4;
        };
        uint16_t recipe_base_indices;
    };
    uint8_t engine_group_type[4];
    uint64_t recipe_base_addr[0];
} __attribute__ ((aligned(4), __packed__));

struct sched_arc_cmd_alloc_barrier_v2_t {
    uint32_t opcode:5;
    uint32_t comp_group_index:4;
    uint32_t target_value:14;
    uint32_t rel_so_set:1;
    uint32_t allocate_so_set:1;
    uint32_t b2b_exec_with_no_fence:1;
    uint32_t reserved:2;
    uint32_t num_engine_group_type:4;
    uint8_t engine_group_type[4];
} __attribute__ ((aligned(4), __packed__));

struct sched_arc_cmd_dispatch_compute_ecb_list_t {
    uint32_t opcode:5;
    uint32_t reserved:2;
    uint32_t cmpt_stream_index:2;
    uint32_t use_gc_nop:1;
    uint32_t engine_group_type:4;
    uint32_t single_static_chunk:1;
    uint32_t single_dynamic_chunk:1;
    uint32_t reserved1:16;
    struct { uint32_t static_ecb_list_offset:16; uint32_t static_ecb_list_eng_offset:16; } __attribute__ ((aligned(4), __packed__));
    struct { uint32_t reserved2:8; uint32_t dynamic_ecb_list_addr_256:24; } __attribute__ ((aligned(4), __packed__));
} __attribute__ ((aligned(4), __packed__));

struct sched_arc_cmd_dispatch_barrier_t {
    uint32_t opcode:5;
    uint32_t watch_dog_sig_value:15;
    uint32_t reserved:4;
    uint32_t num_engine_group_type:8;
    uint8_t engine_group_type[4];
} __attribute__ ((aligned(4), __packed__));

struct sched_arc_cmd_pdma_batch_transfer_t {
    struct {
        uint32_t opcode:5;
        uint32_t engine_group_type:4;
        uint32_t watch_dog_sig_value:1;
        uint32_t signal_to_cg:1;
        uint32_t :21;
    };
    struct {
        uint32_t workload_type:4;
        uint32_t stream_ctxt_id:8;
        uint32_t api_id:5;
        uint32_t has_payload:1;
        uint32_t batch_count:3;
        uint32_t memset:1;
        uint32_t reduction_ind:1;
        uint32_t reduction_op:2;
        uint32_t reduction_dtype:4;
        uint32_t :3;
    };
    uint32_t pay_data;
    uint32_t pay_addr;
    struct { uint64_t src_addr; uint64_t dst_addr; uint32_t transfer_size; } __attribute__ ((aligned(4), __packed__)) batch_params[0];
} __attribute__ ((aligned(4), __packed__));

static uint8_t ring[262144];
static unsigned off;

static void put32(unsigned o, uint32_t v) { memcpy(ring + o, &v, 4); }

static void ring_pad_to(unsigned align)
{
    unsigned pos = off % align;
    if (pos == 0) return;
    unsigned rem = align - pos;
    if (rem < sizeof(struct sched_arc_cmd_nop_t)) { off += rem; return; }
    struct sched_arc_cmd_nop_t *n = (struct sched_arc_cmd_nop_t *)(ring + off);
    memset(n, 0, sizeof(*n));
    n->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
    n->padding_count = (rem - sizeof(*n)) / sizeof(uint32_t);
    printf("[sim] pad    @0x%05x  %u B  (NOP window fill)\n", off, rem);
    off += rem;
}

static void ring_place(unsigned align, unsigned pkt)
{
    if ((off % align) + pkt > align) ring_pad_to(align);
}

static void note(const char *what, unsigned start, unsigned size)
{
    printf("[sim] %-6s @0x%05x  %3u B  window %2u..%3u of %u\n",
           what, start, size, start % 256u, start % 256u + size, 256u);
    if ((start % 256u) + size > 256u) {
        printf("[sim] FAIL: %s crosses the 256-B command window\n", what);
        exit(9);
    }
}

/* The minimal publish: ONE 2 KB chunk (the replay's CHUNK = 2048) at 0x8000.
 * It covers 0x8000..0x87FF, i.e. the NOP bundle (0x8000), the TPC dynamic list
 * (0x8400) and the TPC static list (0x8500) in a single submit -- one PDMA
 * transfer + one cg-signal packet (the pair the pinned replay uses).  The h274
 * card run used exactly this and printed pi=72 after the publish. */
static void publish(unsigned align, uint64_t region_dev)
{
    for (unsigned dst = 0x8000; dst < 0x8800; dst += 0x800) {
        for (int p = 0; p < 2; p++) {
            unsigned sz = sizeof(struct sched_arc_cmd_pdma_batch_transfer_t) +
                          sizeof(((struct sched_arc_cmd_pdma_batch_transfer_t *)0)->batch_params[0]);
            ring_place(align, sz);
            unsigned s = off;
            struct sched_arc_cmd_pdma_batch_transfer_t *t = (struct sched_arc_cmd_pdma_batch_transfer_t *)(ring + off);
            memset(t, 0, sz);
            t->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
            t->engine_group_type = 1;               /* SCAL_PDMA_TX_DATA_GROUP */
            t->batch_count = 1;
            if (p == 0) {
                t->batch_params[0].transfer_size = 0x800;
                t->batch_params[0].dst_addr = region_dev + dst;
            } else {
                t->signal_to_cg = 1;
                t->pay_addr = 0;
            }
            off += sz;
            note(p == 0 ? "pdma" : "pdma-cg", s, sz);
        }
    }
}

int main(int argc, char **argv)
{
    const unsigned align = 256u;              /* command_alignment = dccm/2 */
    const uint64_t region_dev = 0x52000000ull;/* placeholder: pi is offset-only */
    int use_gc_nop = (argc > 1) ? atoi(argv[1]) : 1;
    if (use_gc_nop != 0 && use_gc_nop != 1) {
        printf("[sim] STOP: use_gc_nop must be 0 or 1\n");
        return 2;
    }
    printf("[sim] arm use_gc_nop=%d\n", use_gc_nop);

    printf("[sim] gcc layout: update_recipe size=%zu recipe_base_addr off=%zu\n",
           sizeof(struct sched_arc_cmd_update_recipe_base_v2_t),
           offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr));
    if (offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr) != 8) {
        printf("[sim] STOP: this toolchain's layout does not match the replay's (expect 8)\n");
        return 8;
    }

    memset(ring, 0, sizeof(ring));
    off = 0;
    publish(align, region_dev);
    unsigned publish_end = off;
    printf("[sim] publish end = 0x%05x (%u B)\n", off, off);

    /* 1. recipe bases.  With use_gc_nop=1 (h274's shot stream) index 0 (the
     *    static descriptor's target) and index 7 (ARC_FW_IDX_NOP_KERNEL_ADDR_
     *    BASE) both point at the captured NOP kernel bundle.  With
     *    use_gc_nop=0 index 7 is not registered, so only index 0 lands.  One
     *    engine group type: TPC = 1. */
    {
        const size_t ao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        unsigned nbase = use_gc_nop ? 2u : 1u;
        unsigned sz = (unsigned)(ao + 8 * nbase);
        ring_place(align, sz);
        unsigned s = off;
        struct sched_arc_cmd_update_recipe_base_v2_t *u = (struct sched_arc_cmd_update_recipe_base_v2_t *)(ring + off);
        memset(u, 0, sz);
        u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        u->num_recipe_addrs = nbase;
        u->num_engine_group_type = 1;
        u->recipe_base_index0 = 0;
        if (use_gc_nop) u->recipe_base_index1 = 7;
        u->engine_group_type[0] = 1;           /* SCHED_GROUP_TPC_COMPUTE */
        uint64_t bases[2] = { region_dev + 0x8000ull, region_dev + 0x8000ull };
        memcpy(ring + off + ao, bases, 8u * nbase);
        off += sz;
        note("base", s, sz);
        if (use_gc_nop)
            printf("[sim] recipe bases: index{0,7}=0x%llx (NOP kernel bundle)\n",
                   (unsigned long long)(region_dev + 0x8000ull));
        else
            printf("[sim] recipe bases: index{0}=0x%llx (index 7 not forced)\n",
                   (unsigned long long)(region_dev + 0x8000ull));
    }
    {
        /* production's NOP padding pair (the 0x25 dword + one pad dword) */
        ring_place(align, 8);
        unsigned s = off;
        put32(off, 0x00000025u); off += 8;
        note("nop", s, 8);
    }
    {
        unsigned sz = (unsigned)(sizeof(struct sched_arc_cmd_alloc_barrier_v2_t) + 4);
        ring_place(align, sz);
        unsigned s = off;
        struct sched_arc_cmd_alloc_barrier_v2_t *a = (struct sched_arc_cmd_alloc_barrier_v2_t *)(ring + off);
        memset(a, 0, sizeof(*a));
        a->opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
        a->comp_group_index = 0;
        a->target_value = 36;                  /* production's value, carried */
        a->rel_so_set = 1;
        a->allocate_so_set = 1;
        a->num_engine_group_type = 1;
        a->engine_group_type[0] = 1;           /* TPC only */
        off += (unsigned)sizeof(*a);
        put32(off, 0x00000001u); off += 4;     /* production's tail dword */
        note("abor", s, sz);
    }
    {
        /* one dispatch, the TPC group exactly as production encodes it:
         * static list = dynamic + 1 chunk (0x8500), eng offset 0, the selected
         * use_gc_nop, dynamic list at its production-relative 0x8400. */
        unsigned sz = (unsigned)sizeof(struct sched_arc_cmd_dispatch_compute_ecb_list_t);
        ring_place(align, sz);
        unsigned s = off;
        struct sched_arc_cmd_dispatch_compute_ecb_list_t *d = (struct sched_arc_cmd_dispatch_compute_ecb_list_t *)(ring + off);
        memset(d, 0, sizeof(*d));
        d->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        d->engine_group_type = 1;              /* SCHED_GROUP_TPC_COMPUTE */
        d->single_static_chunk = 1;
        d->single_dynamic_chunk = 1;
        d->static_ecb_list_offset = 1;
        d->static_ecb_list_eng_offset = 0;
        d->use_gc_nop = (uint32_t)use_gc_nop;
        d->dynamic_ecb_list_addr_256 = (uint32_t)((region_dev + 0x8400ull) >> 8);
        {
            uint32_t w0, w1, w2;
            memcpy(&w0, ring + s, 4);
            memcpy(&w1, ring + s + 4, 4);
            memcpy(&w2, ring + s + 8, 4);
            printf("[sim] dispatch words: 0x%08x 0x%08x 0x%08x "
                   "(opcode=%u use_gc_nop=%u group=%u static_off=%u dyn_256=0x%06x)\n",
                   w0, w1, w2, w0 & 0x1fu, (w0 >> 9) & 1u, (w0 >> 10) & 0xfu,
                   w1 & 0xffffu, (w2 >> 8) & 0xffffffu);
        }
        off += sz;
        note("disp", s, sz);
        printf("[sim] dispatch dyn list = 0x%x (region+0x8400), static = region+0x8500\n",
               (unsigned)((region_dev + 0x8400ull) >> 8));
    }
    {
        unsigned sz = (unsigned)sizeof(struct sched_arc_cmd_dispatch_barrier_t);
        ring_place(align, sz);
        unsigned s = off;
        struct sched_arc_cmd_dispatch_barrier_t *b = (struct sched_arc_cmd_dispatch_barrier_t *)(ring + off);
        memset(b, 0, sizeof(*b));
        b->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
        b->num_engine_group_type = 1;
        b->engine_group_type[0] = 1;
        off += sz;
        note("bar", s, sz);
    }
    {
        ring_place(align, 4);
        unsigned s = off;
        put32(off, 0x00000004u); off += 4;     /* FENCE_INC_IMMEDIATE, fence 0 */
        note("fence", s, 4);
    }

    printf("[sim] launch program = %u B (publish end 0x%x -> pi 0x%x)\n",
           off - publish_end, publish_end, off);
    printf("[sim] PI=%u (0x%x)\n", off, off);
    return 0;
}
RING
}

build()
{
    echo "--- build h284_assemble ---"
    gcc -O2 -Wall -Wextra -o "$OUTDIR/h284_assemble" "$OUTDIR/h284_assemble.c"
    local rc=$?
    echo "assemble_compile_exit=$rc"
    [ "$rc" -eq 0 ] || { echo "RESULT=H284_COMPILE_FAIL"; exit 15; }
    echo "--- build h284_ring ---"
    gcc -O2 -Wall -Wextra -o "$OUTDIR/h284_ring" "$OUTDIR/h284_ring.c"
    rc=$?
    echo "ring_compile_exit=$rc"
    [ "$rc" -eq 0 ] || { echo "RESULT=H284_COMPILE_FAIL"; exit 15; }
    echo "RESULT=H284_BUILD_OK"
}

# print the 64-bit little-endian word at 0x8020 and extract the packet id by
# arithmetic: id = (word >> 56) & 0x1F  (the header's PACKET_HEADER_PACKET_ID_*
# fields, gaudi2_packets.h).  $1 = label, $2 = image.
bit_proof()
{
    local tag=$1 f=$2 lo hi
    lo=$(od -An -tu4 -j 32800 -N4 "$f" | tr -d ' \n')
    hi=$(od -An -tu4 -j 32804 -N4 "$f" | tr -d ' \n')
    printf '[h284] %-9s word@0x8020=0x%08x%08x  word>>56=0x%02x  (word>>56)&0x1f=0x%02x\n' \
        "$tag" "$hi" "$lo" "$((hi >> 24))" "$(((hi >> 24) & 31))"
}

# a second word, to show what the nop1 control leaves in place at 0x8028
bit_proof_8028()
{
    local tag=$1 f=$2 lo hi
    lo=$(od -An -tu4 -j 32808 -N4 "$f" | tr -d ' \n')
    hi=$(od -An -tu4 -j 32812 -N4 "$f" | tr -d ' \n')
    printf '[h284] %-9s word@0x8028=0x%08x%08x  (word>>56)&0x1f=0x%02x\n' \
        "$tag" "$hi" "$lo" "$(((hi >> 24) & 31))"
}

# Patch the selected stream into $2 (a copy of $1) at 0x8020.  Every field is
# written from the vendor structs; nothing outside [0x8020, 0x8020+PATCH_LEN)
# is touched.
patch_stream()
{
    local base=$1 arm=$2 i off lo hi groups size64 reg_off opcode eb swtc mb
    cp -- "$base" "$arm" || return 1
    case "$STREAM" in
      nop16|nop1)
        # packet_nop { u32 reserved; u32 ctl }, ctl.opcode = PACKET_NOP (0xA) at
        # bits 24-28 -> little-endian bytes 00 00 00 00 00 00 00 0a.
        [ "$STREAM" = nop16 ] && groups=16 || groups=1
        for ((i = 0; i < groups; i++)); do
            printf '\x00\x00\x00\x00\x00\x00\x00\x0a' | \
                dd of="$arm" bs=1 seek=$((0x8020 + 8 * i)) conv=notrunc status=none || return 1
        done
        for ((i = 0; i < groups; i++)); do
            off=$((0x8020 + 8 * i))
            lo=$(od -An -tu4 -j "$off" -N4 "$arm" | tr -d ' \n')
            hi=$(od -An -tu4 -j $((off + 4)) -N4 "$arm" | tr -d ' \n')
            if [ "$lo" != "0" ] || [ "$hi" != "167772160" ]; then  # 0x0A000000
                echo "[h284] FAIL: NOP at 0x$(printf '%x' "$off") reads lo=$lo hi=$hi"
                return 1
            fi
        done
        echo "[h284] patched $((8 * groups)) B at 0x8020: $groups X packet_nop {0x00000000,0x0a000000}"
        ;;
      wregbulk)
        # packet_wreg_bulk { u32 size64:16; u32:16; u32 ctl; u64 values[] }.
        # size64 = 15 (8-B header + 15 x 8 B = the 128-B descriptor chunk; also
        # maxTpcTensorsNr).  ctl = pred 0 | reg_offset 0xA900 << 8 |
        # opcode 2 << 24 | eng_barrier 0 | swtc 0 | msg_barrier 1 = 0x82a90000.
        printf '\x0f\x00\x00\x00\x00\x00\xa9\x82' | \
            dd of="$arm" bs=1 seek=$((0x8020)) conv=notrunc status=none || return 1
        # 15 x u64 values: PLACEHOLDER zeros (production's patching blob was
        # never dumped; the values are the one unsourceable item).
        dd if=/dev/zero of="$arm" bs=1 seek=$((0x8028)) count=120 conv=notrunc status=none || return 1
        lo=$(od -An -tu4 -j 32800 -N4 "$arm" | tr -d ' \n')
        hi=$(od -An -tu4 -j 32804 -N4 "$arm" | tr -d ' \n')
        size64=$((lo & 0xffff))
        reg_off=$(((hi >> 8) & 0xffff))
        opcode=$(((hi >> 24) & 0x1f))
        eb=$(((hi >> 29) & 1)); swtc=$(((hi >> 30) & 1)); mb=$(((hi >> 31) & 1))
        if [ "$size64" != "15" ] || [ "$hi" != "$((0x82A90000))" ]; then
            echo "[h284] FAIL: wregbulk header reads size64=$size64 ctl=0x$(printf '%08x' "$hi")"
            return 1
        fi
        echo "[h284] patched 128 B at 0x8020: packet_wreg_bulk size64=$size64 reg_offset=0x$(printf '%x' "$reg_off") opcode=$opcode eng_barrier=$eb swtc=$swtc msg_barrier=$mb ctl=0x$(printf '%08x' "$hi")"
        echo "[h284] wregbulk values: 15 x 0x0000000000000000 (PLACEHOLDER: production's patching blob was never dumped)"
        ;;
      *)
        echo "[h284] internal: no patch for $STREAM"
        return 1
        ;;
    esac
    return 0
}

# every differing byte must lie in [0x8020, 0x8020+len); print the exact ranges
diff_proof()
{
    local base=$1 arm=$2 len=$3
    local lo=32800 hi=$((32800 + len)) n bad ranges
    n=$(cmp -l "$base" "$arm" | wc -l | tr -d ' ')
    bad=$(cmp -l "$base" "$arm" | awk -v lo="$lo" -v hi="$hi" '$1-1 < lo || $1-1 >= hi {print $1-1; exit}')
    if [ -n "$bad" ]; then
        echo "[h284] FAIL: differing byte at 0x$(printf '%x' "$bad") is outside [0x8020,0x$(printf '%x' "$hi"))"
        echo "RESULT=H284_DIFF_OUTSIDE_PATCH"
        return 1
    fi
    ranges=$(cmp -l "$base" "$arm" | awk '
        { o=$1-1
          if (n==0) { s=o; p=o; n=1 }
          else if (o==p+1) { p=o }
          else { printf " 0x%x..0x%x", s, p; s=o; p=o } }
        END { if (n>0) printf " 0x%x..0x%x", s, p }')
    echo "[h284] byte-diff vs baseline: differing_bytes=$n ranges:$ranges"
    echo "[h284] every differing offset is inside the patched range [0x8020,0x$(printf '%x' "$hi"))"
    return 0
}

assemble()
{
    local base=$OUTDIR/h284_base.bin
    "$OUTDIR/h284_assemble" "$CAPDIR" "$base" "$OUTDIR/h284_layout.txt" 0x20
    local rc=$?
    [ "$rc" -eq 0 ] || { echo "RESULT=H284_ASSEMBLE_FAIL"; exit 23; }
    local sz
    sz=$(stat -c%s "$base")
    echo "image_size=$sz"
    [ "$sz" -eq 65536 ] || { echo "RESULT=H284_BAD_SIZE"; exit 23; }
    if cmp -s "$base" <(head -c 65536 /dev/zero); then
        echo "image is all zero"
        echo "RESULT=H284_ALL_ZERO"
        exit 23
    fi
    if [ -f "$H277_BASE" ]; then
        if cmp -s "$base" "$H277_BASE"; then
            echo "[h284] baseline is byte-identical to $H277_BASE"
        else
            echo "[h284] STOP: baseline is NOT byte-identical to $H277_BASE -- refusing to patch"
            echo "RESULT=H284_BASELINE_MISMATCH"
            exit 23
        fi
    else
        echo "[h284] WARN: h277 baseline not found ($H277_BASE); baseline check skipped"
    fi
    md5sum "$base"
    bit_proof baseline "$base"

    if [ "$STREAM" = cblist ]; then
        echo "[h284] cblist arm: NOT BUILT -- a required struct field value cannot be sourced."
        echo "[h284]   sourceable, from the vendor header + hl-thunk test:"
        echo "[h284]     ctl: pred=0, size_desc=0 (ENTRY_SIZE_16B is the only supported size,"
        echo "[h284]          hl-thunk-open/tests/gaudi2/hlthunk_tests_gaudi2.c:1057),"
        echo "[h284]          opcode=PACKET_CB_LIST=0xE -> ctl=0x0e000000"
        echo "[h284]   MISSING FIELD: struct packet_cb_list.index_addr (u64) -- the runtime"
        echo "[h284]     device VA of the CB-list index dword.  The image is assembled offline;"
        echo "[h284]     the region VA is allocated at submit time, and the capture has no index"
        echo "[h284]     dword to point at."
        echo "[h284]   MISSING FIELD: struct packet_cb_list.table_addr (u64) -- the runtime"
        echo "[h284]     device VA of a table of 16-B CP_DMA entries.  image+0x8500 is a TPC"
        echo "[h284]     LIST_SIZE+STATIC_DESC list (bytes 20 00 01 00 05 fe 80 00 ...),"
        echo "[h284]     not a CB_LIST index+table pair."
        echo "RESULT=H284_CBLIST_UNBUILT"
        exit 24
    fi

    local arm=$OUTDIR/h284_$STREAM.bin off
    patch_stream "$base" "$arm" || {
        echo "RESULT=H284_PATCH_FAIL"; exit 23; }
    bit_proof "$STREAM" "$arm"
    if [ "$STREAM" = nop1 ]; then
        bit_proof_8028 "captured" "$arm"
    fi
    if [ "$STREAM" = wregbulk ]; then
        printf '[h284] wregbulk first 4 dwords @0x8020:'
        for off in 0x8020 0x8024 0x8028 0x802c; do
            printf ' 0x%08x' "$(od -An -tu4 -j $((off)) -N4 "$arm" | tr -d ' \n')"
        done
        printf '\n'
    fi
    diff_proof "$base" "$arm" "$PATCH_LEN" || exit 25
    md5sum "$arm"
    echo "RESULT=H284_ASSEMBLE_OK"
}

simulate()
{
    local sim=$OUTDIR/h284_ring_sim.$STREAM.gcnop$USE_GC_NOP.txt
    if [ "$STREAM" = wregbulk ]; then
        echo "[h284] wregbulk is the SECONDARY deliverable: prepared, NOT FOR SUBMISSION.  The card arm remains --stream nop16."
    fi
    if [ "$USE_GC_NOP" -eq 0 ]; then
        echo "[h284] submission config: use_gc_nop=0 -> index 7 (NOP_KERNEL_ADDR_BASE) NOT registered; only index 0 (PATCHING_ADDR_BASE).  THE CARD ARM."
    else
        echo "[h284] NOT FOR SUBMISSION: use_gc_nop=1 also registers index 7 = NOP_KERNEL_ADDR_BASE at region+0x8000; the target patch overwrites part of that GC NOP TPC kernel, which would confound a pass with a second failure class."
    fi
    "$OUTDIR/h284_ring" "$USE_GC_NOP" | tee "$sim"
    local rc=${PIPESTATUS[0]}
    echo "ring_sim_exit=$rc"
    [ "$rc" -eq 0 ] || { echo "RESULT=H284_SIM_FAIL"; exit 26; }

    if [ -f "$H277DIR/h277_ring.c" ]; then
        if cmp -s "$OUTDIR/h284_ring.c" "$H277DIR/h277_ring.c"; then
            echo "[h284] ring source is byte-identical to $H277DIR/h277_ring.c -> no new ring byte"
        else
            echo "[h284] STOP: the ring source differs from h277's -- name the byte"
            echo "RESULT=H284_RING_CHANGED"
            exit 26
        fi
    fi

    local ref_sim=$H277DIR/h277_ring_sim.gcnop$USE_GC_NOP.desc8020.txt
    if [ -f "$ref_sim" ]; then
        if cmp -s "$sim" "$ref_sim"; then
            echo "[h284] simulator output is byte-identical to $ref_sim"
        else
            echo "[h284] STOP: simulator output differs from the h277 reference:"
            diff -u "$ref_sim" "$sim" || true
            echo "RESULT=H284_SIM_DIFFERS"
            exit 26
        fi
    else
        echo "[h284] WARN: h277 reference not found ($ref_sim); output check skipped"
    fi

    local expect_pi expect_disp
    if [ "$USE_GC_NOP" -eq 1 ]; then expect_pi=140; expect_disp=c607
    else                          expect_pi=132; expect_disp=c407; fi
    if grep -qF "[sim] PI=$expect_pi (0x" "$sim"; then
        echo "[h284] PI=$expect_pi confirmed"
    else
        echo "[h284] STOP: PI is not $expect_pi"
        echo "RESULT=H284_PI_MOVED"
        exit 26
    fi
    if grep -qF "dispatch words: 0x0000$expect_disp" "$sim"; then
        echo "[h284] dispatch word 0x0000$expect_disp confirmed (index 7 $([ "$USE_GC_NOP" -eq 1 ] && echo registered || echo NOT-registered))"
    else
        echo "[h284] STOP: dispatch word is not 0x0000$expect_disp"
        echo "RESULT=H284_DISPATCH_MOVED"
        exit 26
    fi
    echo "RESULT=H284_SIM_OK"
}

echo "=== H284 qman mode=$MODE capdir=$CAPDIR outdir=$OUTDIR stream=$STREAM use_gc_nop=$USE_GC_NOP @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
case "$MODE" in
    build)    write_assemble; write_ring; build ;;
    assemble) write_assemble; assemble ;;
    simulate) write_ring
              gcc -O2 -Wall -Wextra -o "$OUTDIR/h284_ring" "$OUTDIR/h284_ring.c" || {
                  echo "RESULT=H284_COMPILE_FAIL"; exit 15; }
              simulate ;;
    all)      write_assemble; write_ring; build; assemble; simulate ;;
    *) echo "usage: $0 build|assemble|simulate|all <capdir> [outdir] [--stream nop16|nop1|wregbulk|cblist] [--use-gc-nop 0|1]"; exit 2 ;;
esac
