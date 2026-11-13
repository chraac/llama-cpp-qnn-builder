/* h225 -- M6 context probe: where do the four recipe bases land, and what is in
 * the engine ARC's CQ at 0x1490?
 *
 * Authored card-free in h225 (Items 0-1). The card arm (Item 2) is a later
 * session's slot; this file is NOT run and NOT built by h225.
 *
 * BUILD (card host, the h217 stage of mme-code-research.md §11.41(e)):
 *   mkdir -p /tmp/h225 && cp /tmp/scalcfg/scal.h /tmp/scalcfg/gaudi2_arc_*.h /tmp/h225/
 *   gcc -O2 -include stdbool.h -I/tmp/h225 -I/usr/include/habanalabs \
 *       -I/usr/include/drm -L/usr/lib/habanalabs -o /tmp/h225/h225_probe \
 *       h225_probe.c -lscal -lhl-thunk -lhl_logger
 * /tmp/scalcfg is a READ-ONLY input; do not modify it or rebuild ecb_replay.
 *
 * WHAT IT DOES NOT DO: it never submits DISPATCH_COMPUTE_ECB_LIST_V3, any
 * engine-group barrier, or any other engine work. There is no TPC/MME
 * dispatch in either mode (the h217 fault cannot recur from this binary).
 *
 * Modes:
 *   (default) read   : open + SET_MODE + scal_init, then read the candidate
 *                      locations. This is the control: what the FW leaves in
 *                      them after init, with no UPDATE_RECIPE_BASE.
 *   --stage          : additionally submit production's own PDMA publish and
 *                      the replay's OWN UPDATE_RECIPE_BASE_V2 packet
 *                      (ecb_replay.c:141-155, bases dev+{0,0x600,0,0x8000}),
 *                      with a PDMA completion (known-good, h217 chunk 0), then
 *                      run the same reads. The submit carries no dispatch.
 *
 * WHY the read list has no "recipe-base register" line: no source names one.
 * The vendor ASIC map (specs/gaudi2/asic_reg/, dev vendor/asic_reg) has no
 * recipe register; gaudi2_arc_sched_packets.h:870-874 only says "recipe base
 * address registers" abstractly, and the engine-side twin
 * (ENG_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2 = 0x3, gaudi2_arc_eng_packets.h:64)
 * is documented firmware-internal. The registers live in ARC FW state, so the
 * probe searches the host-readable ARC DCCMs for the u64 values instead.
 *
 * Cited addresses:
 *   MME_CTRL_LO        0x1000007FFC0CB000  (gaudi-bringup.cpp: "MME_CTRL_LO
 *                      block base 0x1000007FFC0CB000 (mmDCORE0_MME_CTRL_LO_BASE)";
 *                      +0x004 is MME_CMD, 12897-12899)
 *   QMAN_LOCAL_ADDRESS 0x1000007FFCA00000  (ggml/src/ggml-gaudi/gaudi-scal-init.h:226)
 *   CQ entry           QMAN_LOCAL + 0x1490, 8 B (h217 dmesg: "CQ: {ptr
 *                      0x1000007ffca01490, size 8}", §11.51)
 *   DCCMs              gaudi2_blocks.h:23-42 (ARC_FARM_ARC0_DCCM0,
 *                      DCORE0/2_MME_QM_ARC_DCCM, DCORE0_TPC0_QM_DCCM)
 *   engine config      alloc + 0x1800 (the §11.41 scal log line
 *                      "scratchpad 1 ... 0x1001600152001800", 0xfc bytes)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include "scal.h"
#include "habanalabs/hlthunk.h"
#include "habanalabs/drm/habanalabs_accel.h"
#include "gaudi2_arc_sched_packets.h"

#define CCB_SIZE 65536u
#define REGION   65536u
#define IMG      16384u
#define STAGE    2048u

/* recipe-base candidate values, from ecb_replay.c:151-152 and §11.50 */
#define PROD_BASE_0 0x100160015a000000ull
#define PROD_BASE_1 0x100160015a000600ull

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

/* single dword, rc printed -- never a window over unproven register space
 * (§11.44: a 0x300-byte window at 0x...e89000 hit an unmapped reg and reset) */
static void word(const char *tag, uint64_t addr)
{
    uint32_t v = 0;
    int rc = rd(addr, &v, 4);
    printf("[h225] %-22s 0x%011llx rc=%d = 0x%08x\n",
           tag, (unsigned long long)addr, rc, v);
    fflush(stdout);
}

/* scan a host-readable RAM range for the candidate u64s, 4 KB per read */
static void scan(const char *tag, uint64_t base, uint32_t len,
                 uint64_t v0, uint64_t v1, uint64_t v2)
{
    uint8_t *buf = (uint8_t *)calloc(1, 4096);
    printf("[h225] scan %-18s base=0x%011llx len=0x%x\n",
           tag, (unsigned long long)base, len);
    for (uint32_t off = 0; off < len; off += 4096) {
        uint32_t n = (len - off < 4096) ? (len - off) : 4096;
        int rc = rd(base + off, buf, n);
        if (rc) {
            printf("[h225]   read failed at +0x%05x rc=%d -- stop (do not sweep)\n", off, rc);
            break;
        }
        for (uint32_t i = 0; i + 8 <= n; i += 8) {
            uint64_t v;
            memcpy(&v, buf + i, 8);
            if (v == v0 || v == v1 || (v2 && v == v2))
                printf("[h225]   HIT +0x%05x = 0x%016llx\n",
                       off + i, (unsigned long long)v);
        }
    }
    free(buf);
}

int main(int argc, char **argv)
{
    int stage = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--stage")) stage = 1;
        else if (!strcmp(argv[i], "--read")) stage = 0;
        else { printf("[h225] unknown arg %s (use --read|--stage)\n", argv[i]); return 2; }
    }
    const char *busid = "0000:01:00.0";
    const char *img = "/tmp/scalcfg/prod_region.bin";

    g_fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, busid);
    printf("[h225] fd=%d mode=%s\n", g_fd, stage ? "stage" : "read");
    if (g_fd < 0) return 1;
    struct hl_debug_args m; memset(&m, 0, sizeof(m));
    m.op = HL_DEBUG_OP_SET_MODE; m.enable = 1;
    printf("[h225] setmode %d\n", hlthunk_debug(g_fd, &m));

    scal_handle_t s = NULL;
    int rc = scal_init(g_fd, ":/default.json", &s, NULL);
    printf("[h225] scal_init %d\n", rc);
    if (rc) return 2;

    scal_pool_handle_t ph = NULL, pd = NULL;
    scal_buffer_handle_t ccb = NULL, reg = NULL, stg = NULL;
    scal_buffer_info_t bic, bir, bis;
    memset(&bic, 0, sizeof(bic)); memset(&bir, 0, sizeof(bir)); memset(&bis, 0, sizeof(bis));
    scal_get_pool_handle_by_name(s, "host_shared", &ph);
    scal_get_pool_handle_by_name(s, "hbm_shared", &pd);
    scal_allocate_buffer(ph, CCB_SIZE, &ccb);
    scal_allocate_buffer(pd, REGION, &reg);
    scal_allocate_buffer(ph, STAGE, &stg);
    scal_buffer_get_info(ccb, &bic);
    scal_buffer_get_info(reg, &bir);
    scal_buffer_get_info(stg, &bis);
    uint64_t dev = bir.device_address;
    printf("[h225] region core=0x%x dev=0x%011llx  ccb core=0x%x  cq=0x%011llx\n",
           bir.core_address, (unsigned long long)dev, bic.core_address,
           (unsigned long long)(0x1000007FFCA00000ull + 0x1490u));

    scal_cluster_handle_t cl = NULL;
    scal_cluster_info_t ci; memset(&ci, 0, sizeof(ci));
    scal_get_cluster_handle_by_name(s, "mme", &cl);
    scal_cluster_get_info(cl, &ci);
    scal_comp_group_handle_t cg = NULL;
    scal_completion_group_info_t cgi; memset(&cgi, 0, sizeof(cgi));
    scal_get_completion_group_handle_by_name(s, "compute_completion_queue0", &cg);
    scal_completion_group_get_info(cg, &cgi);
    scal_stream_handle_t st = NULL;
    scal_stream_info_t si; memset(&si, 0, sizeof(si));
    scal_get_stream_handle_by_name(s, "compute0", &st);
    scal_stream_set_priority(st, SCAL_HIGH_PRIORITY_STREAM);
    scal_stream_set_commands_buffer(st, ccb);

    if (stage) {
        /* one 2 KB staging copy, the only form that works (§11.51) */
        memset(bis.host_address, 0, STAGE);
        FILE *f = fopen(img, "rb");
        if (f) { fread(bis.host_address, 1, STAGE, f); fclose(f); }

        uint8_t *P = (uint8_t *)bic.host_address;
        memset(P, 0, 32768);
        unsigned off = 0;
        uint32_t chk[4] = { 0, 0, 0, 0 };
        int target = 0;

        /* --- submit 1: publish the capture (h217's known-good chunk 0) --- */
        struct sched_arc_cmd_pdma_batch_transfer_t *t =
            (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + off);
        memset(t, 0, sizeof(*t) + sizeof(t->batch_params[0]));
        t->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        t->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        t->batch_count = 1; t->batch_params[0].transfer_size = STAGE;
        t->batch_params[0].src_addr = bis.device_address;
        t->batch_params[0].dst_addr = dev + 0x8000;
        off += (unsigned)(sizeof(*t) + sizeof(t->batch_params[0]));
        struct sched_arc_cmd_pdma_batch_transfer_t *b =
            (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + off);
        memset(b, 0, sizeof(*b) + sizeof(b->batch_params[0]));
        b->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        b->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        b->signal_to_cg = 1; b->batch_count = 1;
        b->pay_addr = cgi.index_in_scheduler;
        off += (unsigned)(sizeof(*b) + sizeof(b->batch_params[0]));
        rc = scal_stream_submit(st, off, si.submission_alignment);
        target++;
        printf("[h225] publish submit %d wait %d read %d\n", rc,
               (rc == 0) ? scal_completion_group_wait(cg, target, 5000000) : -99,
               rd(dev + 0x8000, chk, sizeof(chk)));
        printf("[h225] capture +0x8000 = 0x%08x 0x%08x (expect 0x007c0003)\n",
               chk[0], chk[1]);

        /* --- submit 2: the replay's own UPDATE_RECIPE_BASE_V2, no dispatch --- */
        memset(P, 0, 32768);
        unsigned po = 0;
        struct sched_arc_cmd_update_recipe_base_v2_t *u =
            (struct sched_arc_cmd_update_recipe_base_v2_t *)(P + po);
        memset(u, 0, 16);
        u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        u->num_recipe_addrs = 4;
        u->num_engine_group_type = 2;
        u->recipe_base_index0 = 0; u->recipe_base_index1 = 1;
        u->recipe_base_index2 = 2; u->recipe_base_index3 = 3;
        u->engine_group_type[0] = 0; u->engine_group_type[1] = 1;
        size_t ao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        uint64_t bases[4] = { dev + 0x0000, dev + 0x0600, dev + 0x0000, dev + 0x8000 };
        memcpy(P + po + ao, bases, sizeof(bases));
        po += (unsigned)(ao + 8 * 4);
        printf("[h225] update pkt off=%u ao=%zu bases %016llx %016llx %016llx %016llx\n",
               po - (unsigned)(ao + 32), ao,
               (unsigned long long)bases[0], (unsigned long long)bases[1],
               (unsigned long long)bases[2], (unsigned long long)bases[3]);
        struct sched_arc_cmd_pdma_batch_transfer_t *c =
            (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + po);
        memset(c, 0, sizeof(*c) + sizeof(c->batch_params[0]));
        c->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        c->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        c->signal_to_cg = 1; c->batch_count = 1;
        c->pay_addr = cgi.index_in_scheduler;
        po += (unsigned)(sizeof(*c) + sizeof(c->batch_params[0]));
        rc = scal_stream_submit(st, po, si.submission_alignment);
        target++;
        printf("[h225] update submit %d wait %d\n", rc,
               (rc == 0) ? scal_completion_group_wait(cg, target, 5000000) : -99);
        fflush(stdout);
    }

    /* ---- the reads: same in both modes, after the (optional) write ---- */
    uint32_t ctl[2] = { 0, 0 };
    printf("[h225] mme ctrl read rc=%d  status=0x%08x cmd=0x%08x\n",
           rd(0x1000007FFC0CB000ull, ctl, 8), ctl[0], ctl[1]);

    /* the CQ entry the CP rejected, then a bounded neighbourhood, one dword at
     * a time (the ring extent is not derivable from source: only ptr + size 8
     * are in the dmesg line) */
    word("cq +0x1490 lo", 0x1000007FFCA01490ull);
    word("cq +0x1494 hi", 0x1000007FFCA01494ull);
    word("cq +0x1480",    0x1000007FFCA01480ull);
    word("cq +0x1484",    0x1000007FFCA01484ull);
    word("cq +0x1488",    0x1000007FFCA01488ull);
    word("cq +0x148c",    0x1000007FFCA0148Cull);
    word("cq +0x1498",    0x1000007FFCA01498ull);
    word("cq +0x149c",    0x1000007FFCA0149Cull);
    word("cq +0x14a0",    0x1000007FFCA014A0ull);

    /* FW state that could hold the bases. `ours` = dev+{0,0x600,0x8000};
     * production's = 0x5a000000/0x5a000600 (§11.50). */
    scan("sched ARC0 dccm",   0x1000007FFCE90000ull, 0x10000u, dev, dev + 0x600, dev + 0x8000);
    scan("dcore0 MME dccm",   0x1000007FFC0C0000ull, 0x08000u, dev, dev + 0x600, dev + 0x8000);
    scan("dcore2 MME dccm",   0x1000007FFC4C0000ull, 0x08000u, dev, dev + 0x600, dev + 0x8000);
    scan("dcore0 TPC0 dccm",  0x1000007FFC000000ull, 0x08000u, dev, dev + 0x600, dev + 0x8000);
    /* production's values, so a stale/forwarded copy is distinguishable */
    scan("sched ARC0 (prod)", 0x1000007FFCE90000ull, 0x10000u,
         PROD_BASE_0, PROD_BASE_1, 0);

    /* the engine-config blob scal publishes (252 B at region+0x1800 if the
     * allocation reproduces 0x...52000000, §11.41) */
    scan("engine config",     dev + 0x1800, 0x100u, dev, dev + 0x600, dev + 0x8000);

    sleep(1);
    scal_destroy(s);
    hlthunk_close(g_fd);
    return 0;
}
