/* h255 -- verbatim replay of production's captured MME recipe region.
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
    unsigned char *image = calloc(1, IMG);
    size_t got = fread(image, 1, IMG, f);
    fclose(f);
    printf("[rpy] image %zu bytes; first words 0x%08x 0x%08x 0x%08x 0x%08x\n", got,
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

    /* ---- publish the captured region at hbm_shared + 0x8000 ---------------
     * One PDMA transfer per submit: a batch of them lands only the first
     * (the pinned replay's lesson). The capture has data only in its first
     * 2 KB. Then read the 2 KB back and memcmp it against the file image. */
    uint8_t *P = (uint8_t *)bic.host_address;
    memset(P, 0, 32768);
    unsigned off = 0;
    int target = 0;
    uint8_t *rb = calloc(1, CHUNK);
    for (unsigned c = 0; c < 1u; c++) {
        memset(bis.host_address, 0, CHUNK);
        memcpy(bis.host_address, image + c * CHUNK, CHUNK);
        struct sched_arc_cmd_pdma_batch_transfer_t *t =
            (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + off);
        memset(t, 0, sizeof(*t) + sizeof(t->batch_params[0]));
        t->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        t->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        t->workload_type = 0;
        t->batch_count = 1;
        t->batch_params[0].transfer_size = CHUNK;
        t->batch_params[0].src_addr = bis.device_address;
        t->batch_params[0].dst_addr = bir.device_address + 0x8000 + c * CHUNK;
        off += (unsigned)(sizeof(*t) + sizeof(t->batch_params[0]));

        struct sched_arc_cmd_pdma_batch_transfer_t *b =
            (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + off);
        memset(b, 0, sizeof(*b) + sizeof(b->batch_params[0]));
        b->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        b->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        b->signal_to_cg = 1;
        b->workload_type = 0;
        b->batch_count = 1;
        b->batch_params[0].transfer_size = 0;
        b->pay_addr = cgi.index_in_scheduler;
        off += (unsigned)(sizeof(*b) + sizeof(b->batch_params[0]));

        rc = scal_stream_submit(st, off, si.submission_alignment);
        target++;
        int w = (rc == 0) ? scal_completion_group_wait(cg, target, 5000000) : -99;
        /* read the 2 KB back in 256-B chunks, every rc printed */
        int badrc = 0;
        for (unsigned o = 0; o < CHUNK; o += 256u) {
            const int r = rd(bir.device_address + 0x8000 + c * CHUNK + o, rb + o, 256u);
            printf("[rpy] chunk %u: read back +0x%03x rc=%d\n", c, o, r);
            if (r) badrc++;
        }
        const int same = (badrc == 0) && (memcmp(rb, image + c * CHUNK, CHUNK) == 0);
        printf("[rpy] chunk %u: submit %d wait %d read %d -> 0x%08x 0x%08x 0x%08x 0x%08x cmp=%s\n",
               c, rc, w, badrc,
               *(uint32_t *)(rb + 0), *(uint32_t *)(rb + 4),
               *(uint32_t *)(rb + 8), *(uint32_t *)(rb + 12),
               same ? "MATCH" : "MISMATCH");
        fflush(stdout);
        if (!same) {
            /* a failed publish makes the launch meaningless: stop here */
            printf("[rpy] STOP: the capture did not land verbatim at hbm+0x8000\n");
            scal_destroy(s);
            hlthunk_close(g_fd);
            return 5;
        }
    }

    /* ---- witness, before the launch submit (the publish is settled) ---- */
    witness(0, "before");

    /* ---- production's launch program (copied from the pinned replay) ---- */
    {
        struct sched_arc_cmd_update_recipe_base_v2_t *u =
            (struct sched_arc_cmd_update_recipe_base_v2_t *)(P + off);
        memset(u, 0, 16);
        u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        u->num_recipe_addrs = 4;
        u->num_engine_group_type = 2;
        u->recipe_base_index0 = 0; u->recipe_base_index1 = 1;
        u->recipe_base_index2 = 2; u->recipe_base_index3 = 3;
        u->engine_group_type[0] = 0; u->engine_group_type[1] = 1;
        size_t ao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        uint64_t bases[4] = { bir.device_address + 0x0000, bir.device_address + 0x0600,
                              bir.device_address + 0x0000, bir.device_address + 0x8000 };
        memcpy(P + off + ao, bases, sizeof(bases));
        off += (unsigned)(ao + 8 * 4);
        put32(P, off, 0x00000025u); off += 8;      /* NOP padding 1 (production byte pair) */
    }
    {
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
        struct sched_arc_cmd_dispatch_barrier_t *b =
            (struct sched_arc_cmd_dispatch_barrier_t *)(P + off);
        memset(b, 0, sizeof(*b));
        b->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
        b->num_engine_group_type = 4;
        b->engine_group_type[0] = 0; b->engine_group_type[1] = 1;
        b->engine_group_type[2] = 2; b->engine_group_type[3] = 3;
        off += (unsigned)sizeof(*b);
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
