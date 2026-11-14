/* h255/h264 -- verbatim replay of production's captured MME recipe region.
 *
 * H264_EXT: the extended arm.  A 64 KB image (h264_replay.sh assemble) is
 * published region by region -- one PDMA transfer per submit, staging refilled
 * at its base each time (§11.51) -- and production's four recipe bases are
 * registered under production's indices {0,1,2,7}:
 *   0 = image + 0x4600 (PATCHING targets), 1 = image + 0x4000 (EXECUTE),
 *   2 = image + 0x0000 (DYNAMIC), 3rd slot -> index 7 = image + 0x8000 (NOP).
 * The 16 KB image keeps the h255 control arm byte for byte (indices {0,1,2,3},
 * bases {+0, +0x600, +0, +0x8000}, one 2 KB publish at +0x8000).
 * cmd_type is NOT touched here (the 5 -> STATIC_DESC_V2=4 delta is the next
 * one-variable probe, not this arm).
 *
 * Derived from the pinned <builder>/tmp_h220/ecb_replay.c (md5
 * 77d3689fed81b318a6e7f196b7653e72). The region is the pinned capture
 * <builder>/tmp_h220/prod_region.bin (md5 6effb49ee81af49912586375e59d87a5,
 * 16 384 B, data only in the first 0x512 B).
 *
 * What this arm does, in order:
 *   1. publish the capture at hbm_shared + 0x8000 with ONE 2 KB PDMA batch
 *      transfer per submit (the capture has data only in the first 2 KB), then
 *      read the 2 KB back and memcmp it against the file image. The publish is
 *      PDMA-only: nothing writes the region's host mapping, so a failed
 *      transfer cannot be masked by a host-side copy.
 *   2. witness the MME QMAN window at +0xA000: one snapshot after the publish
 *      (before the launch submit), one at ~1 s and one at ~5 s, WITHOUT any
 *      polling in between.
 *   3. submit production's launch program -- copied from the pinned replay
 *      source, not reconstructed: 4 recipe bases, the target-36 alloc barrier
 *      over 2 engine groups, 2 dispatches (MME group 0 / TPC group 1), the
 *      4-group dispatch barrier and the trailing FENCE_INC -- and report the
 *      completion wait only as a second datum, never as the witness.
 *
 * The single-2 KB PDMA and the launch program are the pinned replay's own
 * bytes: m6_ecb_hbm.c's reconstruction is deliberately NOT used here.
 *
 * argv[1] = PCI bus id (default 0000:01:00.0)
 * argv[2] = capture path  (default /tmp/m6probe/prod_region.bin)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <unistd.h>
#include <stdbool.h>
#include "scal.h"
#include "habanalabs/hlthunk.h"
#include "habanalabs/drm/habanalabs_accel.h"
#include "gaudi2_arc_sched_packets.h"

#define CCB_SIZE 65536u
#define REGION   65536u
#define IMG      16384u
#define EXT_IMG  65536u
#define CHUNK    2048u

/* The MME QMAN register window: the h244/h250 probe base + 0xA000.
 * Offsets are the ones h250 read cleanly (rc=0) with no poll; this arm reads
 * a SUBSET of that set. Labels follow m6_ecb_hbm.c's win_regs[] table, which
 * is the tracked source of truth:
 *   0xA1B0 CQ_TSZ  0xA1C4 CQ_PTR
 *   0xA378 CP_STS4 0xA38C CINST_L  0xA3A0 CINST_H
 *   0xA404 CDATA_L 0xA418 CDATA_H
 *   0xB000 MME_CTRL 0xB004 MME_CMD
 * (The h255 brief calls 0xA378 "CP_CURRENT_INST", 0xA38C "CP_IN_DATA" and
 *  0xB000 "MME_CMD"; the tracked table above is the corrected naming. Both
 *  MME dwords are read so the verdict does not hinge on the label.)
 * NEVER read the alias 0x1000007FFCA01490 (h225 reset). */
#define QMAN_BASE 0x1000007FFC0C0000ull

static int g_fd;

static int rd(uint64_t a, void *d, uint32_t n)
{
    struct hl_debug_params_read_block p = { a, (uint64_t)(uintptr_t)d, n, 0 };
    struct hl_debug_args g;
    memset(&g, 0, sizeof(g));
    g.input_ptr = (uint64_t)(uintptr_t)&p;
    g.input_size = sizeof(p);
    g.op = HL_DEBUG_OP_READBLOCK;
    return hlthunk_debug(g_fd, &g);
}

static void put32(uint8_t *b, unsigned o, uint32_t v) { memcpy(b + o, &v, 4); }

/* The stream's command window: scal_stream_info_t.command_alignment
 * (Gaudi2 dccm_buffer_size 512 -> 512/2 = 256; production asserts the CCB size
 * is a multiple of it, scal_stream_copy_scheduler_mode.cpp:564-574).  A packet
 * may never cross the boundary; fill the tail of a window with a padding NOP
 * (sched_arc_cmd_nop_t.padding_count is the count of trailing dwords).
 * h264 measured the failure this prevents: chunk 3's barrier straddled the
 * 256-B boundary and the PDMA engine raised HBW RRESP/BRESP, resetting the
 * card before any launch program was submitted. */
static void ring_pad_to(uint8_t *P, unsigned *off, unsigned align)
{
    unsigned pos = *off % align;
    if (pos == 0) return;
    unsigned rem = align - pos;
    if (rem < sizeof(struct sched_arc_cmd_nop_t)) {
        *off += rem;
        return;
    }
    struct sched_arc_cmd_nop_t *n = (struct sched_arc_cmd_nop_t *)(P + *off);
    memset(n, 0, sizeof(*n));
    n->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
    n->padding_count = (rem - sizeof(*n)) / sizeof(uint32_t);
    *off += rem;
}

static void ring_place(uint8_t *P, unsigned *off, unsigned align, unsigned pkt)
{
    if (align == 0) align = 256u;
    if ((*off % align) + pkt > align) ring_pad_to(P, off, align);
}

static const struct { uint32_t off; const char *name; } wit[] = {
    { 0xA1B0, "CQ_TSZ"   },
    { 0xA1C4, "CQ_PTR"   },
    { 0xA378, "CP_STS4"  },
    { 0xA38C, "CINST_L"  },
    { 0xA3A0, "CINST_H"  },
    { 0xA404, "CDATA_L"  },
    { 0xA418, "CDATA_H"  },
    { 0xB000, "MME_CTRL" },
    { 0xB004, "MME_CMD"  },
};
#define NWIT (sizeof(wit) / sizeof(wit[0]))

static uint32_t g_wit[4][NWIT];   /* [0]=before [1]=1 s [2]=5 s */
static int g_wit_valid[4];

static int witness(int slot, const char *tag)
{
    int bad = 0;
    for (unsigned i = 0; i < NWIT; i++) {
        uint32_t v = 0;
        const int rc = rd(QMAN_BASE + wit[i].off, &v, 4);
        g_wit[slot][i] = v;
        printf("[wit] %-6s %-9s +0x%03X=0x%08x rc=%d\n", tag, wit[i].name,
               wit[i].off, v, rc);
        if (rc) bad++;
    }
    g_wit_valid[slot] = (bad == 0);
    printf("[wit] %-6s bad_reads=%d\n", tag, bad);
    fflush(stdout);
    return bad;
}

/* H264_EXT: publish one region chunk with ONE PDMA transfer per submit.
 * Packets are appended at the ring cursor (*off) and the cumulative cursor is
 * passed as pi, so each submit advances the ring exactly like the scal test
 * does.  The host source is always the staging buffer base -- refilled here --
 * because §11.51 measured that any source at host_shared + n*2KB is rejected
 * with an HBW RRESP.  The chunk is read back and memcmp'd; 0 on MATCH. */
static int pdma_chunk(scal_stream_handle_t st, scal_comp_group_handle_t cg,
                      unsigned cg_index, scal_stream_info_t *si,
                      scal_buffer_info_t *bic, scal_buffer_info_t *bis,
                      scal_buffer_info_t *bir, unsigned *off,
                      const uint8_t *src, uint64_t dst_off, unsigned len,
                      int *target, const char *tag, int *nr)
{
    uint8_t *P = (uint8_t *)bic->host_address;
    const unsigned align = si->command_alignment ? si->command_alignment : 256u;

    memset(bis->host_address, 0, len);
    memcpy(bis->host_address, src, len);

    ring_place(P, off, align, (unsigned)(sizeof(struct sched_arc_cmd_pdma_batch_transfer_t) +
                                        sizeof(((struct sched_arc_cmd_pdma_batch_transfer_t *)0)->batch_params[0])));
    struct sched_arc_cmd_pdma_batch_transfer_t *t =
        (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + *off);
    memset(t, 0, sizeof(*t) + sizeof(t->batch_params[0]));
    t->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    t->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
    t->workload_type = 0;
    t->batch_count = 1;
    t->batch_params[0].transfer_size = len;
    t->batch_params[0].src_addr = bis->device_address;
    t->batch_params[0].dst_addr = bir->device_address + dst_off;
    *off += (unsigned)(sizeof(*t) + sizeof(t->batch_params[0]));

    ring_place(P, off, align, (unsigned)(sizeof(struct sched_arc_cmd_pdma_batch_transfer_t) +
                                        sizeof(((struct sched_arc_cmd_pdma_batch_transfer_t *)0)->batch_params[0])));
    struct sched_arc_cmd_pdma_batch_transfer_t *b =
        (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + *off);
    memset(b, 0, sizeof(*b) + sizeof(b->batch_params[0]));
    b->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    b->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
    b->signal_to_cg = 1;
    b->workload_type = 0;
    b->batch_count = 1;
    b->batch_params[0].transfer_size = 0;
    b->pay_addr = cg_index;
    *off += (unsigned)(sizeof(*b) + sizeof(b->batch_params[0]));

    int rc = scal_stream_submit(st, *off, si->submission_alignment);
    (*target)++;
    int w = (rc == 0) ? scal_completion_group_wait(cg, *target, 5000000) : -99;

    int ok = (rc == 0);
    unsigned o;
    for (o = 0; o < len && ok; o += 256u) {
        unsigned c = (len - o < 256u) ? (len - o) : 256u;
        uint8_t full[256];
        const int r = rd(bir->device_address + dst_off + o, full, c);
        if (r || memcmp(full, src + o, c) != 0) ok = 0;
    }
    printf("[rpy] %-11s #%d dst=+0x%05llx len=%u submit=%d wait=%d cmp=%s\n",
           tag, *nr, (unsigned long long)dst_off, len, rc, w,
           ok ? "MATCH" : "MISMATCH");
    fflush(stdout);
    (*nr)++;
    return ok ? 0 : -1;
}

int main(int argc, char **argv)
{
    const char *busid = (argc > 1) ? argv[1] : "0000:01:00.0";
    const char *img = (argc > 2) ? argv[2] : "/tmp/m6probe/prod_region.bin";
    g_fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, busid);
    printf("[rpy] fd=%d\n", g_fd);
    if (g_fd < 0) return 1;
    struct hl_debug_args m;
    memset(&m, 0, sizeof(m));
    m.op = HL_DEBUG_OP_SET_MODE;
    m.enable = 1;
    printf("[rpy] setmode %d\n", hlthunk_debug(g_fd, &m));
    fflush(stdout);

    scal_handle_t s = NULL;
    int rc = scal_init(g_fd, ":/default.json", &s, NULL);
    printf("[rpy] scal_init %d\n", rc);
    if (rc) return 2;

    scal_pool_handle_t ph = NULL, pd = NULL;
    scal_buffer_handle_t ccb = NULL, reg = NULL, stage = NULL;
    scal_buffer_info_t bic, bir, bis;
    memset(&bic, 0, sizeof(bic));
    memset(&bir, 0, sizeof(bir));
    memset(&bis, 0, sizeof(bis));
    scal_get_pool_handle_by_name(s, "host_shared", &ph);
    scal_get_pool_handle_by_name(s, "hbm_shared", &pd);
    scal_allocate_buffer(ph, CCB_SIZE, &ccb);
    scal_allocate_buffer(pd, REGION, &reg);
    scal_allocate_buffer(ph, IMG, &stage);
    scal_buffer_get_info(ccb, &bic);
    scal_buffer_get_info(reg, &bir);
    scal_buffer_get_info(stage, &bis);
    printf("[rpy] ccb core=0x%x  region core=0x%x dev=0x%llx host=%p  stage host=%p dev=0x%llx\n",
           bic.core_address, bir.core_address,
           (unsigned long long)bir.device_address, bir.host_address,
           bis.host_address, (unsigned long long)bis.device_address);
    if (!bis.host_address || !bic.host_address) {
        printf("[rpy] unexpected layout, aborting\n");
        return 3;
    }

    FILE *f = fopen(img, "rb");
    if (!f) { printf("[rpy] cannot open %s\n", img); return 4; }
    long fsz;
    fseek(f, 0, SEEK_END);
    fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    const int ext = (fsz == (long)EXT_IMG);
    if (fsz != (long)IMG && !ext) {
        printf("[rpy] image %ld bytes: expected %u (h255) or %u (H264_EXT)\n",
               fsz, IMG, EXT_IMG);
        fclose(f);
        return 4;
    }
    unsigned char *image = calloc(1, (size_t)fsz);
    size_t got = fread(image, 1, (size_t)fsz, f);
    fclose(f);
    printf("[rpy] image %zu bytes arm=%s; first words 0x%08x 0x%08x 0x%08x 0x%08x\n",
           got, ext ? "H264_EXT" : "h255",
           *(uint32_t *)(image + 0), *(uint32_t *)(image + 4),
           *(uint32_t *)(image + 8), *(uint32_t *)(image + 12));
    if (got < CHUNK) { printf("[rpy] short image, aborting\n"); return 4; }
    /* NB: the region's host mapping is deliberately NOT written. The publish is
     * the PDMA below, and it is read back and compared. */

    scal_cluster_handle_t cl = NULL;
    scal_cluster_info_t ci;
    memset(&ci, 0, sizeof(ci));
    scal_get_cluster_handle_by_name(s, "mme", &cl);
    scal_cluster_get_info(cl, &ci);
    scal_comp_group_handle_t cg = NULL;
    scal_completion_group_info_t cgi;
    memset(&cgi, 0, sizeof(cgi));
    scal_get_completion_group_handle_by_name(s, "compute_completion_queue0", &cg);
    scal_completion_group_get_info(cg, &cgi);
    scal_stream_handle_t st = NULL;
    scal_stream_info_t si;
    memset(&si, 0, sizeof(si));
    scal_get_stream_handle_by_name(s, "compute0", &st);
    scal_stream_set_priority(st, SCAL_HIGH_PRIORITY_STREAM);
    scal_stream_set_commands_buffer(st, ccb);
    scal_stream_get_info(st, &si);
    printf("[rpy] mme completions=%u cg idx=%u sub_align=%u\n", ci.numCompletions,
           cgi.index_in_scheduler, si.submission_alignment);
    fflush(stdout);

    /* ---- publish ----------------------------------------------------------
     * One PDMA transfer per submit: a batch of them lands only the first
     * (the pinned replay's lesson).  The h255 arm keeps the single 2 KB
     * publish at +0x8000; the H264_EXT arm publishes the 64 KB image region
     * by region (§11.51: 2 KB per submit, staging refilled at its base). */
    uint8_t *P = (uint8_t *)bic.host_address;
    memset(P, 0, 32768);
    unsigned off = 0;
    int target = 0;
    int nr = 0;
    if (!ext) {
        if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bis, &bir,
                       &off, image, 0x8000, CHUNK, &target, "legacy-2k", &nr)) {
            printf("[rpy] STOP: the capture did not land verbatim at hbm+0x8000\n");
            scal_destroy(s);
            hlthunk_close(g_fd);
            return 5;
        }
    } else {
        /* DYNAMIC section [0,0x8000): one 2 KB transfer per submit. */
        for (unsigned c = 0; c < 0x8000u; c += CHUNK) {
            if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bis, &bir,
                           &off, image + c, c, CHUNK, &target, "dynamic", &nr)) {
                printf("[rpy] STOP: DYNAMIC chunk 0x%x did not land\n", c);
                scal_destroy(s);
                hlthunk_close(g_fd);
                return 5;
            }
        }
        /* NOP kernel + ECB lists at production's +0x8000. */
        if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bis, &bir,
                       &off, image + 0x8000, 0x8000, CHUNK, &target, "nop+lists", &nr)) {
            printf("[rpy] STOP: NOP/lists did not land\n");
            scal_destroy(s);
            hlthunk_close(g_fd);
            return 5;
        }
        /* PATCHING/EXECUTE targets relocated to +0x4000. */
        if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bis, &bir,
                       &off, image + 0x4000, 0x4000, CHUNK, &target, "exec+patch", &nr)) {
            printf("[rpy] STOP: PATCHING/EXECUTE blobs did not land\n");
            scal_destroy(s);
            hlthunk_close(g_fd);
            return 5;
        }
    }

    /* ---- witness, before the launch submit (the publish is settled) ---- */
    witness(0, "before");

    /* ---- production's launch program (copied from the pinned replay) ----
     * Every command is placed inside one 256-B command window (ring_place);
     * the padding NOPs are part of the published ring, so pi includes them. */
    const unsigned calign = si.command_alignment ? si.command_alignment : 256u;
    {
        const size_t ao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        ring_place(P, &off, calign, (unsigned)(ao + 8 * 4));
        struct sched_arc_cmd_update_recipe_base_v2_t *u =
            (struct sched_arc_cmd_update_recipe_base_v2_t *)(P + off);
        memset(u, 0, 16);
        u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        u->num_recipe_addrs = 4;
        u->num_engine_group_type = 2;
        u->recipe_base_index0 = 0; u->recipe_base_index1 = 1;
        u->recipe_base_index2 = 2;
        u->recipe_base_index3 = ext ? 7 : 3;   /* production: NOP_KERNEL_ADDR_BASE=7 */
        u->engine_group_type[0] = 0; u->engine_group_type[1] = 1;
        uint64_t bases[4];
        if (ext) {
            /* production's semantic map, relocated into this one 64 KB region:
             * 0 PATCHING -> +0x4600, 1 EXECUTE -> +0x4000, 2 DYNAMIC -> +0x0000,
             * index 7 NOP kernel -> +0x8000. */
            bases[0] = bir.device_address + 0x4600;
            bases[1] = bir.device_address + 0x4000;
            bases[2] = bir.device_address + 0x0000;
            bases[3] = bir.device_address + 0x8000;
        } else {
            /* h255 control arm, byte for byte */
            bases[0] = bir.device_address + 0x0000;
            bases[1] = bir.device_address + 0x0600;
            bases[2] = bir.device_address + 0x0000;
            bases[3] = bir.device_address + 0x8000;
        }
        printf("[rpy] arm=%s indices {0,1,2,%d} bases 0x%llx 0x%llx 0x%llx 0x%llx\n",
               ext ? "H264_EXT" : "h255", ext ? 7 : 3,
               (unsigned long long)bases[0], (unsigned long long)bases[1],
               (unsigned long long)bases[2], (unsigned long long)bases[3]);
        memcpy(P + off + ao, bases, sizeof(bases));
        off += (unsigned)(ao + 8 * 4);
        ring_place(P, &off, calign, 8);
        put32(P, off, 0x00000025u); off += 8;      /* NOP padding 1 (production byte pair) */
    }
    {
        ring_place(P, &off, calign, (unsigned)(sizeof(struct sched_arc_cmd_alloc_barrier_v2_t) + 4));
        struct sched_arc_cmd_alloc_barrier_v2_t *a =
            (struct sched_arc_cmd_alloc_barrier_v2_t *)(P + off);
        memset(a, 0, sizeof(*a));
        a->opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
        a->comp_group_index = cgi.index_in_scheduler;
        a->target_value = 36;                       /* production's value */
        a->rel_so_set = 1; a->allocate_so_set = 1;
        a->num_engine_group_type = 4;
        a->engine_group_type[0] = 0; a->engine_group_type[1] = 1;
        a->engine_group_type[2] = 2; a->engine_group_type[3] = 3;
        off += (unsigned)sizeof(*a);
        put32(P, off, 0x00000001u); off += 4;       /* production's tail dword */
    }
    for (int g = 0; g < 2; g++) {
        ring_place(P, &off, calign, (unsigned)sizeof(struct sched_arc_cmd_dispatch_compute_ecb_list_t));
        struct sched_arc_cmd_dispatch_compute_ecb_list_t *d =
            (struct sched_arc_cmd_dispatch_compute_ecb_list_t *)(P + off);
        memset(d, 0, sizeof(*d));
        d->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        d->engine_group_type = (uint32_t)g;
        d->single_static_chunk = 1; d->single_dynamic_chunk = 1;
        d->static_ecb_list_offset = 1;
        d->static_ecb_list_eng_offset = (g == 0) ? 1 : 0;
        d->use_gc_nop = (g == 1) ? 1 : 0;
        d->dynamic_ecb_list_addr_256 = (bir.core_address + (g == 0 ? 0x8100u : 0x8400u)) >> 8;
        off += (unsigned)sizeof(*d);
    }
    {
        ring_place(P, &off, calign, (unsigned)sizeof(struct sched_arc_cmd_dispatch_barrier_t));
        struct sched_arc_cmd_dispatch_barrier_t *b =
            (struct sched_arc_cmd_dispatch_barrier_t *)(P + off);
        memset(b, 0, sizeof(*b));
        b->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
        b->num_engine_group_type = 4;
        b->engine_group_type[0] = 0; b->engine_group_type[1] = 1;
        b->engine_group_type[2] = 2; b->engine_group_type[3] = 3;
        off += (unsigned)sizeof(*b);
        ring_place(P, &off, calign, 4);
        put32(P, off, 0x00000004u); off += 4;       /* FENCE_INC_IMMEDIATE, fence 0 */
    }
    printf("[rpy] program %u bytes; dyn lists 0x%x / 0x%x\n", off,
           bir.core_address + 0x8100u, bir.core_address + 0x8400u);
    fflush(stdout);

    rc = scal_stream_submit(st, off, si.submission_alignment);
    printf("[rpy] launch submit %d (pi=%u)\n", rc, off);
    fflush(stdout);

    /* ---- witness at ~1 s and ~5 s, no polling in between ---- */
    usleep(1000000);
    witness(1, "t=1s");
    usleep(4000000);
    witness(2, "t=5s");

    /* the completion wait is a second datum, not the witness */
    int w = (rc == 0) ? scal_completion_group_wait(cg, target + 1, 5000000) : -99;
    printf("[rpy] launch wait rc=%d (target %d)\n", w, target + 1);

    /* ---- derived verdict: did ANY witnessed dword move? ---- */
    {
        unsigned moved = 0;
        for (unsigned i = 0; i < NWIT; i++) {
            if (g_wit[1][i] != g_wit[0][i] || g_wit[2][i] != g_wit[0][i]) {
                printf("[rpy] moved %-9s before=0x%08x t1=0x%08x t5=0x%08x\n",
                       wit[i].name, g_wit[0][i], g_wit[1][i], g_wit[2][i]);
                moved++;
            }
        }
        printf("[rpy] witness: moved_dwords=%u wait=%d -> %s\n", moved, w,
               moved ? "EXECUTION WITNESSED" : "NOT SELF-SUFFICIENT");
        fflush(stdout);
    }

    sleep(1);
    scal_destroy(s);
    hlthunk_close(g_fd);
    return 0;
}
