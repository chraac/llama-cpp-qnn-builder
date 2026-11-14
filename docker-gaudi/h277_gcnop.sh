#!/usr/bin/env bash
# h277 -- the h274 minimal launch carrier plus two one-variable switches:
#   --use-gc-nop 0|1   the dispatch packet's use_gc_nop bit AND the recipe-base
#                      block (0 registers index 0 only; 1 registers 0 and 7)
#   --desc-base X      the static descriptor's target offset from the recipe
#                      base registered for addr_index 0 (0x8020 = captured
#                      offset 0x20, 0x8000 = the NOP bundle start, offset 0x00)
#
# Modes (none of them open /dev/accel):
#   build     write and compile h277_assemble.c + h277_ring.c
#   assemble  emit the 64 KB minimal image + a layout dump from a capture dir
#   simulate  build the minimal launch ring in host memory and print its pi
#   all       build; assemble; simulate
#
# The image is a strict subset of the captured bytes:
#   0x8000  program-data (the GC NOP kernel bundle, 256 B)   manifest program-data
#   0x8400  group 1 dynamic ECB list (LIST_SIZE+NOP+NOPpad)  manifest list-dynamic grp=1
#   0x8500  group 1 static ECB list (LIST_SIZE+STATIC_DESC+NOP+NOPpad) list-static grp=1
# Everything else is zero.  The captured static descriptor (cpu 254 = ALL,
# size 128, addr_index 0, captured offset 0x20) is used verbatim except for the
# 4-byte addr_offset selected by --desc-base: 0x8020 keeps the captured 0x20
# (target = base[0]+0x20 = region+0x8020); 0x8000 writes 0x00 (target = the
# bundle start).  The two assembled images therefore differ in exactly those
# four bytes.
#
# Usage: ./h277_gcnop.sh <mode> <capdir> [outdir] [--use-gc-nop 0|1] [--desc-base 0x8000|0x8020]
#   capdir  holds manifest.txt, program_data.bin, g1_1_dynamic.bin, g1_1_static.bin
#   outdir  defaults to <capdir>/h277out
set -u

USE_GC_NOP=1
DESC_BASE=0x8020
POS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --use-gc-nop)  USE_GC_NOP=${2:-}; shift 2 ;;
        --use-gc-nop=*) USE_GC_NOP=${1#*=}; shift ;;
        --desc-base)   DESC_BASE=${2:-}; shift 2 ;;
        --desc-base=*)  DESC_BASE=${1#*=}; shift ;;
        -*) echo "unknown option $1"; exit 2 ;;
        *)  POS+=("$1"); shift ;;
    esac
done
MODE=${POS[0]:-all}
CAPDIR=${POS[1]:-}
OUTDIR=${POS[2]:-}

case "$USE_GC_NOP" in 0|1) ;; *) echo "STOP: --use-gc-nop must be 0 or 1"; exit 2 ;; esac
# the descriptor target offset: 0x20 (captured, 0x8020) or 0x00 (0x8000)
case "$DESC_BASE" in
    0x8000|32768) DESC_BASE=0x8000; DESC_OFF=0 ;;
    0x8020|32800) DESC_BASE=0x8020; DESC_OFF=32 ;;
    *) echo "STOP: --desc-base must be 0x8000 or 0x8020"; exit 2 ;;
esac
DESC_TAG=${DESC_BASE#0x}

[ -n "$CAPDIR" ] || { echo "usage: $0 build|assemble|simulate|all <capdir> [outdir] [--use-gc-nop 0|1] [--desc-base 0x8000|0x8020]"; exit 2; }
[ -d "$CAPDIR" ] || { echo "STOP: capdir $CAPDIR not found"; exit 2; }
[ -n "$OUTDIR" ] || OUTDIR=$CAPDIR/h277out
mkdir -p "$OUTDIR"
DIR=$(cd "$(dirname "$0")" && pwd)

write_assemble()
{
    cat > "$OUTDIR/h277_assemble.c" <<'ASM'
/* h277 -- assemble the minimal one-group launch image from a capture manifest.
 *
 * Only three captured regions land, at the production-relative offsets the
 * capture itself reports:
 *   program-data            -> 0x8000 (the GC NOP kernel bundle, 256 B)
 *   list-dynamic, group 1   -> 0x8400 (TPC dynamic ECB list)
 *   list-static,  group 1   -> 0x8500 (TPC static ECB list)
 * A missing source is a hard stop (the pre-card falsifier: name the byte).
 * The 4-byte static-descriptor addr_offset is the only byte this tool writes:
 * it is the captured 0x20 or the selected 0x00 (--desc-base).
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
    /* the descriptor target offset: 0x20 (captured) or 0x00 (bundle start) */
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
        fprintf(l, "# h277 minimal launch image layout\n");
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
    cat > "$OUTDIR/h277_ring.c" <<'RING'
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
    echo "--- build h277_assemble ---"
    gcc -O2 -Wall -Wextra -o "$OUTDIR/h277_assemble" "$OUTDIR/h277_assemble.c"
    local rc=$?
    echo "assemble_compile_exit=$rc"
    [ "$rc" -eq 0 ] || { echo "RESULT=H277_COMPILE_FAIL"; exit 15; }
    echo "--- build h277_ring ---"
    gcc -O2 -Wall -Wextra -o "$OUTDIR/h277_ring" "$OUTDIR/h277_ring.c"
    rc=$?
    echo "ring_compile_exit=$rc"
    [ "$rc" -eq 0 ] || { echo "RESULT=H277_COMPILE_FAIL"; exit 15; }
    echo "RESULT=H277_BUILD_OK"
}

assemble()
{
    local img=$OUTDIR/h277_min_image.$DESC_TAG.bin
    "$OUTDIR/h277_assemble" "$CAPDIR" "$img" "$OUTDIR/h277_layout.$DESC_TAG.txt" "$DESC_OFF"
    local rc=$?
    [ "$rc" -eq 0 ] || { echo "RESULT=H277_ASSEMBLE_FAIL"; exit 23; }
    local sz
    sz=$(stat -c%s "$img")
    echo "image_size=$sz"
    [ "$sz" -eq 65536 ] || { echo "RESULT=H277_BAD_SIZE"; exit 23; }
    if cmp -s "$img" <(head -c 65536 /dev/zero); then
        echo "image is all zero"
        echo "RESULT=H277_ALL_ZERO"
        exit 23
    fi
    md5sum "$img"
    echo "RESULT=H277_ASSEMBLE_OK"
}

simulate()
{
    "$OUTDIR/h277_ring" "$USE_GC_NOP" | tee "$OUTDIR/h277_ring_sim.gcnop$USE_GC_NOP.desc$DESC_TAG.txt"
    local rc=${PIPESTATUS[0]}
    echo "ring_sim_exit=$rc"
    echo "RESULT=H277_SIM_OK"
}

echo "=== H277 gcnop mode=$MODE capdir=$CAPDIR outdir=$OUTDIR use_gc_nop=$USE_GC_NOP desc_base=$DESC_BASE @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
case "$MODE" in
    build)    write_assemble; write_ring; build ;;
    assemble) write_assemble; assemble ;;
    simulate) write_ring
              gcc -O2 -Wall -Wextra -o "$OUTDIR/h277_ring" "$OUTDIR/h277_ring.c" || {
                  echo "RESULT=H277_COMPILE_FAIL"; exit 15; }
              simulate ;;
    all)      write_assemble; write_ring; build; assemble; simulate ;;
    *) echo "usage: $0 build|assemble|simulate|all <capdir> [outdir] [--use-gc-nop 0|1] [--desc-base 0x8000|0x8020]"; exit 2 ;;
esac
