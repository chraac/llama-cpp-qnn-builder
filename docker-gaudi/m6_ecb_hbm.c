/* MME ECB dispatch with the ECB lists in HBM (the §11.39 / §11.45 arm).
 * Reference shape kept, but the dynamic list is published at an hbm_shared core
 * address, as production Synapse does (0x5200_xxxx), instead of host_shared.
 *
 * argv[2] == "full" (h245 arm): the vendor's three static descriptors and their
 * blobs (recipe/mme_template_gen.h:32-45 + template_structs.h), laid out in the
 * same HBM list buffer. Anything else = the previous behaviour, unchanged. */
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

#define CCB_SIZE   65536u
#define LIST_SIZE  4096u
#define CB_SIZE    4096u
#define CHUNK      256u

/* "full" arm layout inside the HBM list buffer (listD).
 * The vendor has one 0x100 static chunk per MME engine
 * (mme_template_gen.h:269, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE = 256). */
#define NR_ENGINES   2u
#define STATIC_OFF   0x100u                    /* static ECB list */
#define STATIC_LEN   (NR_ENGINES * CHUNK)      /* 0x200 */
#define WDCTXT_OFF   0x300u                    /* 36-byte mme_wd_ctxt_t */
#define PATCH_OFF    0x400u                    /* 32-byte PatchingBlobsBuffer */
#define EXEC_OFF     0x500u                    /* ExecBlobForMme */
#define ENG_DESC_SZ  0x2C0u                    /* sizeof(MmeEngineDescBlob) = 704 */
#define LAT_OFF      0x580u                    /* offsetof(ExecBlobForMme, baseRegLatencyWaBlob) */

static int g_fd;
static scal_core_handle_t g_sched_core;
static uint32_t g_sched_regs_a[256];
static int g_sched_regs_a_valid;

static int dbg_memcpy_to_dev(uint64_t dstDev, const void *src, uint32_t n)
{
    struct hl_debug_params_mem_access p;
    memset(&p, 0, sizeof(p));
    p.cfg_address = dstDev;
    p.user_address = (uint64_t)(uintptr_t)src;
    p.size = n;
    struct hl_debug_args a;
    memset(&a, 0, sizeof(a));
    a.input_ptr = (uint64_t)(uintptr_t)&p;
    a.input_size = sizeof(p);
    a.op = HL_DEBUG_OP_MEMCPY;
    return hlthunk_debug(g_fd, &a);
}

static int dbg_read_block(uint64_t addr, void *dst, uint32_t n)
{
    struct hl_debug_params_read_block p = { addr, (uint64_t)(uintptr_t)dst, n, 0 };
    struct hl_debug_args a;
    memset(&a, 0, sizeof(a));
    a.input_ptr = (uint64_t)(uintptr_t)&p;
    a.input_size = sizeof(p);
    a.op = HL_DEBUG_OP_READBLOCK;
    return hlthunk_debug(g_fd, &a);
}

/* h244: the QMAN register window, sampled at each step of the dispatch. */
static const struct { uint32_t off; const char * name; } win_regs[] = {
    { 0xA080, "PQ_PI" },   { 0xA090, "PQ_CI" },
    { 0xA1B0, "CQ_TSZ" },  { 0xA1C4, "CQ_PTR" },
    { 0xA368, "CP_STS0" }, { 0xA378, "CP_STS4" },
    { 0xA38C, "CINST_L" }, { 0xA3A0, "CINST_H" },
    { 0xA404, "CDATA_L" }, { 0xA418, "CDATA_H" },
    { 0xA860, "CQI_0" },   { 0xA878, "CQC_0" },
    { 0xB000, "MME_CTRL" }, { 0xB004, "MME_CMD" },
};

static void sample(const char * tag, uint64_t base)
{
    printf("[win] %-18s:", tag);
    for (unsigned i = 0; i < sizeof(win_regs)/sizeof(win_regs[0]); i++) {
        uint32_t v = 0;
        int rc = dbg_read_block(base + win_regs[i].off, &v, 4);
        printf(" %s=0x%08x/rc%d", win_regs[i].name, v, rc);
    }
    printf("\n");
    fflush(stdout);
}

/* h245: the dcore3 MON_ARM window. 0x1000007FFC70E500 = CFG_BASE + 0x470E500
 * = DCORE3_SYNC_MNGR_OBJS (base 0x4700000) + 0xE500 = MON_ARM[320]
 * (§11.72; sob_objs_regs.h: mon_arm[2048] @0xE000, 4 B each, so MON_ARM[20]
 * = +0xE050). The block base is 0x1000007FFC700000.
 *
 * h250: the extent is DERIVED from the intended window, not read off the
 * array label. Intended window 0xE000..0xE5FF:
 *     0xE5FF - 0xE000 + 1 = 0x600 bytes = 6 x 256-B chunks.
 * h245 used MON_ARM_LEN = 0xE600 (a digit slip) and read to block+0x1C5FF,
 * 0x6BFF past DCORE3_SYNC_MNGR_OBJS's declared max 0x15A00; the reset
 * (PCIE_ADDR_DEC_ERR / LBW) followed that read. Never derive a byte count
 * from an endpoint label. */
#define MON_ARM_BASE  0x1000007FFC70E000ull
#define MON_ARM_LEN   0x600u

/* Returns the number of chunks whose READBLOCK failed (0 = clean). */
static unsigned monarm_dump(const char * tag)
{
    static uint8_t buf[CHUNK];
    unsigned nonzero = 0, badrc = 0;
    /* strictly clamped: block+0xE000..block+0xE5FF only */
    printf("[mon] ===== %s: MON_ARM window 0x%llx..0x%llx "
           "(0x%llx-0x%llx+1 = %u bytes, %u x %u B chunks) =====\n",
           tag, (unsigned long long) MON_ARM_BASE,
           (unsigned long long) (MON_ARM_BASE + MON_ARM_LEN - 1),
           (unsigned long long) (MON_ARM_BASE + MON_ARM_LEN - 1),
           (unsigned long long) MON_ARM_BASE, MON_ARM_LEN,
           MON_ARM_LEN / CHUNK, CHUNK);
    fflush(stdout);
    for (unsigned off = 0; off < MON_ARM_LEN; off += CHUNK) {
        memset(buf, 0, sizeof(buf));
        const int rc = dbg_read_block(MON_ARM_BASE + off, buf, CHUNK);
        printf("[mon] chunk off=0x%03x addr=0x%llx rc=%d\n", off,
               (unsigned long long) (MON_ARM_BASE + off), rc);
        if (rc) { badrc++; continue; }
        for (unsigned i = 0; i < CHUNK / 4; i++) {
            uint32_t v;
            memcpy(&v, buf + 4 * i, 4);
            if (v != 0) {
                printf("[mon]   addr=0x%llx value=0x%08x\n",
                       (unsigned long long) (MON_ARM_BASE + off + 4 * i), v);
                nonzero++;
            }
        }
    }
    /* the two flag words the plan names; both lie inside the clamped window.
     * MON_ARM_BASE is block_base + 0xE000, so the array offsets are
     * MON_ARM[20] = +0x50 and MON_ARM[320] = +0x500 (block +0xE050 / +0xE500). */
    uint32_t a20 = 0, a320 = 0;
    const int rc20 = dbg_read_block(MON_ARM_BASE + 0x50, &a20, 4);
    const int rc320 = dbg_read_block(MON_ARM_BASE + 0x500, &a320, 4);
    printf("[mon] MON_ARM[20]  addr=0x%llx value=0x%08x rc=%d\n",
           (unsigned long long) (MON_ARM_BASE + 0x50), a20, rc20);
    printf("[mon] MON_ARM[320] addr=0x%llx value=0x%08x rc=%d\n",
           (unsigned long long) (MON_ARM_BASE + 0x500), a320, rc320);
    printf("[mon] ===== %s: nonzero_dwords=%u badrc_chunks=%u =====\n", tag, nonzero, badrc);
    fflush(stdout);
    return badrc;
}

/* raw dword sweep, for addresses whose names we do not have */
static void sweep(const char * tag, uint64_t addr, unsigned n)
{
    printf("[raw] %-18s @0x%llx:", tag, (unsigned long long) addr);
    for (unsigned i = 0; i < n; i++) {
        uint32_t v = 0;
        int rc = dbg_read_block(addr + 4 * i, &v, 4);
        printf(" %08x%s", v, rc ? "!" : "");
    }
    printf("\n");
    fflush(stdout);
}

static void eng_nop(uint8_t *base, unsigned off, unsigned padDwords, bool switchCq)
{
    struct eng_arc_cmd_nop_t *n = (struct eng_arc_cmd_nop_t *)(base + off);
    memset(n, 0, sizeof(*n));
    n->cmd_type = ECB_CMD_NOP;
    n->padding = padDwords;
    n->switch_cq = switchCq ? 1 : 0;
}

static void eng_list_size(uint8_t *base, unsigned off, uint32_t sz, bool topologyStart)
{
    struct eng_arc_cmd_list_size_t *c = (struct eng_arc_cmd_list_size_t *)(base + off);
    memset(c, 0, sizeof(*c));
    c->cmd_type = ECB_CMD_LIST_SIZE;
    c->topology_start = topologyStart ? 1 : 0;
    c->list_size = sz;
}

/* the dynamic list's GC-context DMA (ECB_CMD_SCHED_DMA) */
static void eng_sched_dma(uint8_t *base, unsigned off, uint32_t addrIndex, uint32_t size,
                          uint32_t gcCtxtOffset, uint32_t addrOffset)
{
    struct eng_arc_cmd_sched_dma_t *d = (struct eng_arc_cmd_sched_dma_t *)(base + off);
    memset(d, 0, sizeof(*d));
    d->cmd_type = ECB_CMD_SCHED_DMA;
    d->yield = 1;
    d->addr_index = addrIndex;
    d->size = size;
    d->gc_ctxt_offset = gcCtxtOffset;
    d->addr_offset = addrOffset;
}

/* the dynamic list's execution command (ECB_CMD_WD_FENCE_AND_EXE) */
static void eng_wd_fence_and_exec(uint8_t *base, unsigned off, uint32_t dmaCompletion,
                                  uint32_t wdCtxtId)
{
    struct eng_arc_cmd_wd_fence_and_exec_t *w =
        (struct eng_arc_cmd_wd_fence_and_exec_t *)(base + off);
    memset(w, 0, sizeof(*w));
    w->cmd_type = ECB_CMD_WD_FENCE_AND_EXE;
    w->yield = 1;
    w->dma_completion = dmaCompletion;
    w->wd_ctxt_id = wdCtxtId;
}

static void eng_static_desc(uint8_t *base, unsigned off, uint32_t cpu, uint32_t size,
                            uint32_t addrOffset, uint32_t addrIndex, bool yield)
{
    struct eng_arc_cmd_static_desc_v2_t *d = (struct eng_arc_cmd_static_desc_v2_t *)(base + off);
    memset(d, 0, sizeof(*d));
    d->cmd_type = ECB_CMD_STATIC_DESC_V2;
    d->yield = yield ? 1 : 0;
    d->cpu_index = cpu;
    d->size = size;
    d->addr_index = addrIndex;
    d->addr_offset = addrOffset;
}

/* ---- "full" arm: the vendor's static blobs -------------------------------
 * All words little-endian. QMAN packet bit layouts (specs/gaudi2/gaudi2_packets.h):
 *   wreg32        {value, ctl: pred:5 reg:1 :2 reg_offset:16 opcode:5 eng_barrier:1
 *                         swtc:1 msg_barrier:1}
 *   wreg_bulk     {size64:16 :16, ctl: pred:5 :3 reg_offset:16 opcode:5 ... }
 *   fence         {cfg: dec_val:4 :12 target_val:8 :6 id:2, ctl: ... opcode:5 ...}
 *   wreg64_long   {dw_enable:2 :30, ctl: pred:5 base:4 rel:1 dreg_offset:14 opcode:5 ...,
 *                  u64 offset}
 * packet_id: WREG_32=1, WREG_BULK=2, FENCE=8, WREG_64_LONG=0x13 (gaudi2_packets.h:16-34).
 */
static void wr32(uint8_t *base, unsigned off, uint32_t v) { memcpy(base + off, &v, 4); }
static void wr64(uint8_t *base, unsigned off, uint64_t v) { memcpy(base + off, &v, 8); }

/* PatchingBlobsBuffer (template_structs.h:39-53):
 * one WREG_BULK to qman_wr64_base_addr0 = 0xA000 + 0x900 (recipe_hal_defs.h:18),
 * size64 = 3 duplets (maxMmeTensorsNr = 3, recipe_hal_base.h:28), payload = A/B/COut. */
static void build_patching_blob(uint8_t *base, unsigned off, const uint64_t addr[3])
{
    wr32(base, off + 0, 3u);                                        /* size64 = 3 */
    wr32(base, off + 4, (0xA900u << 8) | (2u << 24) | (1u << 31));  /* reg 0xA900, WREG_BULK */
    for (unsigned i = 0; i < 3; i++) wr64(base, off + 8 + 8 * i, addr[i]);
}

/* BaseRegLatencyWaBlob (template_structs.h:156-171):
 * wreg32 val=1 to QMAN_BLOCK_BASE + offsetof(cp_fence2_rdata) + 4*sizeof(...) =
 * 0xA000 + 0x2B8 + 0x10 = 0xA2C8, then a fence (dec=1, target=1, id=ID_2). */
static void build_latency_wa_blob(uint8_t *base, unsigned off)
{
    wr32(base, off + 0, 1u);                                          /* wreg32 value */
    wr32(base, off + 4, (0xA2C8u << 8) | (1u << 24) | (1u << 31));    /* reg 0xA2C8, WREG_32 */
    wr32(base, off + 8, 0x80010001u);                                 /* fence dec=1 target=1 id=2 */
    wr32(base, off + 12, 0x08000000u);                                /* fence ctl: opcode FENCE(8) */
}

/* MmeEngineDescBlob (mme_template_gen.h:32-45):
 * 3x WREG64_LONG to the tensor regs starting at firstTensorAddr =
 * 0xB000 + offsetof(arch_base_addr) + offsetof(cout0_low) = 0xB010, /4 = 0x2C04,
 * +2 dwords per tensor; then WrRegBulk_WrReg32<0xB028, 644>:
 * WREG_BULK of 640 B (the non-tensor descriptor; zeros = null descriptor) and a
 * WREG_32 tail (reg 0xB2A8, swtc=1). Total 0x2C0 bytes. */
static void build_engine_desc_blob(uint8_t *base, unsigned off, const uint64_t addr[3])
{
    for (unsigned i = 0; i < 3; i++) {
        uint32_t dreg = 0x2C04u + 2u * i;
        wr32(base, off + 16 * i + 0, 3u);   /* dw_enable = 0x3 */
        wr32(base, off + 16 * i + 4,
             (dreg << 10) | (1u << 9) | (0x13u << 24) | (1u << 31));
        wr64(base, off + 16 * i + 8, addr[i]);
    }
    wr32(base, off + 0x30, 640u / 8u);                                  /* size64 = 80 */
    wr32(base, off + 0x34, (0xB028u << 8) | (2u << 24) | (1u << 31));   /* 0xB028, WREG_BULK */
    /* off + 0x38 .. off + 0x2B8: 640 B null non-tensor descriptor (memset zero) */
    wr32(base, off + 0x2B8, 0u);                                        /* wreg32 value */
    wr32(base, off + 0x2BC, (0xB2A8u << 8) | (1u << 24) | (1u << 30) | (1u << 31));
}

int main(int argc, char **argv)
{
    const char *busid = (argc > 1) ? argv[1] : "0000:01:00.0";
    /* argv[2] selects the arm.
     *   read   : scal_init + PDMA + the clamped window dump ONLY, no sched submit
     *   nodump : the h244/h245 scheduler program, monitor dump disabled
     *   quiet  : read-arm setup, sample the window at t=1 s and t=5 s, no polling
     *   polled : the same two samples, with a 250 ms poll of MON_ARM[20]/[320]
     *            between them (the only variable is the presence of the poll)
     *   full / full4 : the vendor static-descriptor arms (h245 brief)
     *   anything else: the previous control behaviour.
     *
     * h250 correction: the h245 faulting run was arm=control, not full — the
     * h245 log's first line is "[ecb] fd=6 arm=control" and the h245 commit
     * says "one control-arm run". `nodump` therefore reproduces the CONTROL
     * program (full=false), which is the program that actually faulted. */
    const char *arm = (argc > 2) ? argv[2] : "control";
    const bool full4  = strcmp(arm, "full4") == 0;
    const bool full   = strcmp(arm, "full") == 0 || full4;
    const bool arm_read   = strcmp(arm, "read") == 0;
    const bool arm_nodump = strcmp(arm, "nodump") == 0;
    const bool arm_quiet  = strcmp(arm, "quiet") == 0;
    const bool arm_polled = strcmp(arm, "polled") == 0;
    /* qquiet: the nodump program + submit, but sample (QMAN CINST/CDATA and
     * MON_ARM) once at t=1 s and once at t=5 s with NO poll. The comparison
     * partner is the nodump poll run. */
    const bool arm_qquiet = strcmp(arm, "qquiet") == 0;
    /* arms that never submit the scheduler program (the PDMA is their only submit) */
    const bool arm_windowless = arm_read || arm_quiet || arm_polled;
    /* the monitor (MON_ARM) dump is disabled wholesale in the nodump arm */
    const bool arm_dump_on = !arm_nodump;
    g_fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, busid);
    printf("[ecb] fd=%d arm=%s (program=%s, monitor_dump=%s)\n", g_fd, arm,
           full ? (full4 ? "full4" : "full") : "control",
           arm_dump_on ? "on" : "off");
    if (g_fd < 0) return 1;

    struct hl_debug_args m;
    memset(&m, 0, sizeof(m));
    m.op = HL_DEBUG_OP_SET_MODE;
    m.enable = 1;
    printf("[ecb] setmode %d\n", hlthunk_debug(g_fd, &m));

    scal_handle_t s = NULL;
    int rc = scal_init(g_fd, ":/default.json", &s, NULL);
    printf("[ecb] scal_init rc=%d\n", rc);
    if (rc) return 2;
    sample("after scal_init", 0x1000007FFC0C0000ull);
    sample("sched after init", 0x1000007FFCE92000ull);
    sweep("dupcfg init", 0x1000007FFCE89060ull, 4);
    sweep("dupmask init", 0x1000007FFCE89200ull, 8);
    sweep("dupq init", 0x1000007FFCE892D8ull, 4);
    sweep("eng_aux init", 0x1000007FFC0C8580ull, 4);
    {
        /* §11.61 next step: the scheduler's own state, not another list variant */
        scal_core_handle_t core = NULL;
        const int grc = scal_get_core_handle_by_id(s, 0, &core);
        printf("[sched] get_core(0) rc=%d\n", grc);
        if (grc == 0) {
            scal_control_core_info_t ci2;
            memset(&ci2, 0, sizeof ci2);
            const int irc = scal_control_core_get_info(core, &ci2);
            printf("[sched] info rc=%d name=%s dccm_mq=0x%llx\n", irc,
                   ci2.name != NULL ? ci2.name : "?",
                   (unsigned long long) ci2.dccm_message_queue_address);
            uint32_t regs[256];
            memset(regs, 0, sizeof regs);
            scal_control_core_debug_info_t di;
            memset(&di, 0, sizeof di);
            const int drc = scal_control_core_get_debug_info(core, regs, 256, &di);
            printf("[sched] debug rc=%d isScheduler=%d hb=%u returned=%u\n", drc,
                   (int) di.isScheduler, di.heartBeat, di.returnedSize);
            for (unsigned i = 0; i < 256 && i < di.returnedSize; i++) {
                if (regs[i] != 0) printf("[sched] reg[%u]=0x%08x\n", i, regs[i]);
            }
            g_sched_core          = core;
            g_sched_regs_a_valid  = 1;
            memcpy(g_sched_regs_a, regs, sizeof g_sched_regs_a);
            fflush(stdout);
        }
    }

    /* h250 Item 1: the init-window baseline, captured after scal_init and
     * before any submit. This makes the [20]/[320] reading a before/after
     * delta rather than a value match. Disabled in the nodump arm. */
    if (arm_dump_on) monarm_dump("init baseline (post-scal_init, pre-submit)");

    scal_pool_handle_t ph = NULL, pd = NULL;
    scal_buffer_handle_t ccbH = NULL, listH = NULL, cbH = NULL, listD = NULL, cbD = NULL;
    scal_buffer_info_t biCcbH, biListH, biCbH, biListD, biCbD;
    memset(&biCcbH, 0, sizeof(biCcbH));
    memset(&biListH, 0, sizeof(biListH));
    memset(&biCbH, 0, sizeof(biCbH));
    memset(&biListD, 0, sizeof(biListD));
    memset(&biCbD, 0, sizeof(biCbD));

    printf("[ecb] pool host_shared %d\n", scal_get_pool_handle_by_name(s, "host_shared", &ph));
    printf("[ecb] pool hbm_shared %d\n", scal_get_pool_handle_by_name(s, "hbm_shared", &pd));
    printf("[ecb] alloc ccb %d\n", scal_allocate_buffer(ph, CCB_SIZE, &ccbH));
    printf("[ecb] alloc list(host) %d\n", scal_allocate_buffer(ph, LIST_SIZE, &listH));
    printf("[ecb] alloc cb %d\n", scal_allocate_buffer(ph, CB_SIZE, &cbH));
    printf("[ecb] alloc list(hbm) %d\n", scal_allocate_buffer(pd, LIST_SIZE, &listD));
    printf("[ecb] alloc cb(hbm) %d\n", scal_allocate_buffer(pd, CB_SIZE, &cbD));
    scal_buffer_get_info(ccbH, &biCcbH);
    scal_buffer_get_info(listH, &biListH);
    scal_buffer_get_info(cbH, &biCbH);
    scal_buffer_get_info(listD, &biListD);
    scal_buffer_get_info(cbD, &biCbD);
    printf("[ecb] ccb  host=%p dev=0x%llx core=0x%x\n", biCcbH.host_address,
           (unsigned long long)biCcbH.device_address, biCcbH.core_address);
    printf("[ecb] list host=%p dev=0x%llx core=0x%x\n", biListH.host_address,
           (unsigned long long)biListH.device_address, biListH.core_address);
    printf("[ecb] listHBM host=%p dev=0x%llx core=0x%x\n", biListD.host_address,
           (unsigned long long)biListD.device_address, biListD.core_address);
    printf("[ecb] cb   host=%p dev=0x%llx core=0x%x\n", biCbH.host_address,
           (unsigned long long)biCbH.device_address, biCbH.core_address);
    if (!biListH.host_address || !biCcbH.host_address) { printf("[ecb] no host mapping\n"); return 3; }

    scal_cluster_handle_t cl = NULL;
    scal_cluster_info_t ci;
    memset(&ci, 0, sizeof(ci));
    printf("[ecb] cluster mme %d\n", scal_get_cluster_handle_by_name(s, "mme", &cl));
    scal_cluster_get_info(cl, &ci);
    printf("[ecb] mme engines=%u completions=%u\n", ci.numEngines, ci.numCompletions);

    scal_comp_group_handle_t cg = NULL;
    scal_completion_group_info_t cgi;
    memset(&cgi, 0, sizeof(cgi));
    printf("[ecb] cg %d\n",
           scal_get_completion_group_handle_by_name(s, "compute_completion_queue0", &cg));
    scal_completion_group_get_info(cg, &cgi);
    printf("[ecb] cg index_in_sched=%u sos_base=%u sos_num=%u\n",
           cgi.index_in_scheduler, cgi.sos_base, cgi.sos_num);

    scal_stream_handle_t st = NULL;
    scal_stream_info_t si;
    memset(&si, 0, sizeof(si));
    printf("[ecb] stream %d\n", scal_get_stream_handle_by_name(s, "compute0", &st));
    printf("[ecb] setprio %d\n", scal_stream_set_priority(st, SCAL_HIGH_PRIORITY_STREAM));
    printf("[ecb] setbuf %d\n", scal_stream_set_commands_buffer(st, ccbH));
    scal_stream_get_info(st, &si);
    printf("[ecb] stream %s prio=%u sub_align=%u cmd_align=%u\n", si.name, si.priority,
           si.submission_alignment, si.command_alignment);

    /* ---- CB program: NULL-descriptor write + execute command, rest QMAN NOPs ----
     * wreg_bulk(0x008, 182 zero dwords) then wreg32(0x004, 0x83FF = nullDesc|... )
     * ctl = (reg_offset << 8) | (opcode << 24) | (eng_barrier << 29) */
    uint32_t *cb = (uint32_t *)biCbH.host_address;
    {
        unsigned d = 0;
        uint32_t zeros[182];
        memset(zeros, 0, sizeof(zeros));
        cb[d++] = 182 / 2;                              /* size64 */
        cb[d++] = (0x008u << 8) | (2u << 24);           /* WREG_BULK */
        for (unsigned i = 0; i < 182; i++) cb[d++] = zeros[i];
        cb[d++] = 0x83FFu;                              /* value */
        cb[d++] = (0x004u << 8) | (1u << 24);           /* WREG_32 */
        for (; d + 1 < CB_SIZE / 4; d += 2) { cb[d] = 0; cb[d + 1] = 0x0A000000u; }
        printf("[ecb] CB built: %u dwords before nop fill\n", d);
    }

    uint32_t before[2] = { 0, 0 };
    printf("[ecb] mme ctrl before: rc=%d 0x%08x 0x%08x\n",
           dbg_read_block(0x1000007ffc0cb000ULL, before, 8), before[0], before[1]);

    /* ---- ECB list in host staging ---- */
    uint8_t *L = (uint8_t *)biListH.host_address;
    memset(L, 0, LIST_SIZE);
    /* dynamic list at 0x000: production DynamicEcbCmdBuf shape (§11.48/§11.62) */
    eng_list_size(L, 0, CHUNK, true);                   /* word 0x00010020: topology_start=1 */
    eng_nop(L, 4, 0, true);                             /* nop(switch) */
    eng_sched_dma(L, 8, 2 /*DYNAMIC_ADDR_BASE*/, 36, 0 /*gc_ctxt_offset*/, 0x300);
    eng_wd_fence_and_exec(L, 16, 1 /*dma_completion*/, 0 /*wd_ctxt_id*/);
    eng_nop(L, 20, 0, false);                           /* nop(fence alignment) */
    eng_nop(L, 24, 57, false);                          /* nop(padding): fills to 0x100 */
    /* the 36-byte mme_wd_ctxt_t the sched_dma delivers (hl-thunk-open ABI), at 0x300 */
    {
        uint32_t *w = (uint32_t *)(L + 0x300);
        memset(w, 0, 36);
        w[0] = 0x3FFu;   /* mme_commit_reg = getCommitRegVal() */
        w[1] = 0x40u;    /* sob_offset=0 | switch_bit=1 (bit 6) | virtual_sob_bitmap=0 */
        /* w[2..8] = virtual_sob[7], all zero */
    }
    /* static list at 0x100: the h244 control shape, or (full arm) the vendor's
     * StaticEcbCmdBuf, one 0x100 chunk per engine (NR_ENGINES = 2). */
    if (!full) {
        eng_list_size(L, CHUNK, CHUNK, false);
        /* [0] patching recipe (addr_index 0) */
        eng_static_desc(L, CHUNK + 4, 0 /*cpu*/, 64, 0 /*off*/, 0 /*idx*/, false);
        /* [1] engine descriptor program at the EXECUTE recipe (addr_index 1), yields */
        eng_static_desc(L, CHUNK + 16, 0, CB_SIZE, 0 /*off*/, 1 /*idx*/, true);
        eng_nop(L, CHUNK + 28, (CHUNK - 28) / 4 - 1, true); /* fills to 512 */
    } else {
        for (unsigned e = 0; e < NR_ENGINES; e++) {
            unsigned c = e * CHUNK;
            /* list_size per chunk: source says sizeof(staticEcbCmdBuf[e]) = 0x100
             * (mme_template_gen.h:269, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE = 256) */
            eng_list_size(L, c, CHUNK, true);
            eng_nop(L, c + 4, 0, false);                       /* list-size alignment */
            eng_static_desc(L, c + 8, e, 32, 0, 0, false);     /* [0] PATCHING, 32 B */
            eng_static_desc(L, c + 16, e, 16, LAT_OFF, 1, false); /* [1] latency WA, 16 B */
            eng_static_desc(L, c + 24, e, ENG_DESC_SZ, e * ENG_DESC_SZ, 1, true); /* [2] engine desc */
            eng_nop(L, c + 32, 0, true);                       /* switch */
            eng_nop(L, c + 36, (CHUNK - 36) / 4 - 1, false);   /* pad to 0x100 */
        }
        /* the blobs the three descriptors point at (recipe_base + addr_offset) */
        uint64_t patchAddr[3] = { biListD.device_address, biCbD.device_address,
                                  biCbH.device_address };       /* A, B, COut */
        uint64_t descAddr[3]  = { biListD.device_address, biCbD.device_address,
                                  biCcbH.device_address };      /* tensor addr values */
        build_patching_blob(L, PATCH_OFF, patchAddr);
        build_latency_wa_blob(L, EXEC_OFF + LAT_OFF);
        for (unsigned e = 0; e < NR_ENGINES; e++)
            build_engine_desc_blob(L, EXEC_OFF + e * ENG_DESC_SZ, descAddr);
        printf("[ecb] full blobs: listD=0x%llx patch=+0x%x exec=+0x%x "
               "(lat=+0x%x, desc1=+0x%x) static list 0x%x..0x%x\n",
               (unsigned long long) biListD.device_address, PATCH_OFF, EXEC_OFF,
               EXEC_OFF + LAT_OFF, EXEC_OFF + ENG_DESC_SZ, STATIC_OFF, STATIC_OFF + STATIC_LEN - 1);
    }

    /* ---- publish the list into HBM with a PDMA batch transfer ---- */
    {
        uint8_t *P = (uint8_t *)biCcbH.host_address;
        memset(P, 0, 4096);
        unsigned o = 0;
        uint32_t payload_addr = 0;
        /* 1. the copy itself */
        struct sched_arc_cmd_pdma_batch_transfer_t *t = (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + o);
        memset(t, 0, sizeof(*t) + sizeof(t->batch_params[0]));
        t->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        t->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        t->signal_to_cg = 0;
        t->workload_type = 0; /* ENG_PDMA_ARC_CMD_BATCH_USER_DATA */
        t->batch_count = 1;
        t->batch_params[0].transfer_size = full ? LIST_SIZE : 0x400; /* full: carries the blob area too */
        t->batch_params[0].src_addr = biListH.device_address;
        t->batch_params[0].dst_addr = biListD.device_address;
        (void)payload_addr;
        o += (unsigned)(sizeof(*t) + sizeof(t->batch_params[0]));
        /* 1b. the CB program too: same transfer shape, CB_SIZE bytes */
        struct sched_arc_cmd_pdma_batch_transfer_t *t2 = (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + o);
        memset(t2, 0, sizeof(*t2) + sizeof(t2->batch_params[0]));
        t2->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        t2->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        t2->signal_to_cg = 0;
        t2->workload_type = 0;
        t2->batch_count = 1;
        t2->batch_params[0].transfer_size = CB_SIZE;
        t2->batch_params[0].src_addr = biCbH.device_address;
        t2->batch_params[0].dst_addr = biCbD.device_address;
        o += (unsigned)(sizeof(*t2) + sizeof(t2->batch_params[0]));
        /* 2. zero-size transfer signalled to the completion group = PDMA barrier */
        struct sched_arc_cmd_pdma_batch_transfer_t *b = (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + o);
        memset(b, 0, sizeof(*b) + sizeof(b->batch_params[0]));
        b->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
        b->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
        b->signal_to_cg = 1;
        b->workload_type = 0;
        b->batch_count = 1;
        b->batch_params[0].transfer_size = 0;
        b->pay_addr = cgi.index_in_scheduler;
        o += (unsigned)(sizeof(*b) + sizeof(b->batch_params[0]));

        rc = scal_stream_submit(st, o, si.submission_alignment);
        printf("[ecb] pdma submit rc=%d (%u bytes)\n", rc, o);
        fflush(stdout);
        if (rc == 0) {
            int w = scal_completion_group_wait(cg, 1, 5000000);
            printf("[ecb] pdma wait rc=%d\n", w);
        }
        uint8_t back2[64];
        memset(back2, 0, sizeof(back2));
        printf("[ecb] verify rc=%d:", dbg_read_block(biListD.device_address, back2, sizeof(back2)));
        for (unsigned i = 0; i < sizeof(back2); i++) printf(" %02x", back2[i]);
        printf("\n");
        fflush(stdout);
        sample("after pdma", 0x1000007FFC0C0000ull);
    }

    /* ---- h250 Item 2/3: arms that never submit the scheduler program ----
     * The PDMA above is the only submit they make. */
    if (arm_windowless) {
        if (arm_read) {
            const unsigned bad = monarm_dump("read arm: after pdma (no sched submit)");
            printf("[ecb] read arm done: bad_chunks=%u %s\n", bad,
                   bad ? "-> READBLOCK FAULT (stop)" : "-> clean");
            fflush(stdout);
            scal_destroy(s);
            hlthunk_close(g_fd);
            return bad ? 4 : 0;
        }
        /* Item 3: time- vs event-bounded. Sample the clamped window once at
         * t=1 s and once at t=5 s. `quiet` sleeps the intervals; `polled`
         * reads MON_ARM[20]/[320] every 250 ms instead. One variable: the
         * presence of the poll. */
        for (int phase = 0; phase < 2; phase++) {
            const int iters = (phase == 0) ? 4 : 16;   /* 1 s, then 4 s */
            if (arm_polled) {
                for (int i = 0; i < iters; i++) {
                    uint32_t w = 0;
                    dbg_read_block(MON_ARM_BASE + 0x50, &w, 4);
                    dbg_read_block(MON_ARM_BASE + 0x500, &w, 4);
                    usleep(250000);
                }
            } else {
                usleep(phase == 0 ? 1000000 : 4000000);
            }
            monarm_dump(phase == 0 ? "t=1s (cumulative)" : "t=5s (cumulative)");
        }
        printf("[ecb] %s arm done (no sched submit, monitor poll %s)\n",
               arm, arm_polled ? "present" : "absent");
        fflush(stdout);
        scal_destroy(s);
        hlthunk_close(g_fd);
        return 0;
    }

    /* ---- scheduler program ---- */
    uint8_t *P = (uint8_t *)biCcbH.host_address;
    memset(P, 0, 4096);
    unsigned off = 0;
    uint8_t grp = (uint8_t)SCAL_MME_COMPUTE_GROUP;

    {
        struct sched_arc_cmd_update_recipe_base_v2_t *u =
            (struct sched_arc_cmd_update_recipe_base_v2_t *)(P + off);
        memset(u, 0, 16);
        u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        u->num_recipe_addrs = 3;
        u->num_engine_group_type = 1;
        u->recipe_base_index0 = 0;   /* PATCHING */
        u->recipe_base_index1 = 1;   /* EXECUTE  */
        u->recipe_base_index2 = 2;   /* DYNAMIC  */
        u->engine_group_type[0] = grp;
        size_t aoff = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        uint64_t bases[3];
        /* §11.64: all three bases are the HBM list region; the sched_dma's
         * addr_offset 0x300 selects the wd ctxt inside it.
         * Full arm: PATCHING -> the patching blob, EXECUTE -> the ExecBlobForMme
         * base (descriptors select +i*0x2C0 and +0x580), DYNAMIC -> the list. */
        if (!full) {
            bases[0] = biListD.device_address;  /* patching */
            bases[1] = biListD.device_address;  /* execute  */
            bases[2] = biListD.device_address;  /* dynamic  */
        } else {
            bases[0] = biListD.device_address + PATCH_OFF; /* PATCHING blob */
            bases[1] = biListD.device_address + EXEC_OFF;  /* EXECUTE recipe */
            bases[2] = biListD.device_address;             /* DYNAMIC + 0x300 wd ctxt */
        }
        memcpy(P + off + aoff, bases, sizeof(bases));
        if (full)
            printf("[ecb] full recipe bases: PATCHING=0x%llx EXECUTE=0x%llx DYNAMIC=0x%llx\n",
                   (unsigned long long) bases[0], (unsigned long long) bases[1],
                   (unsigned long long) bases[2]);
        off += (unsigned)(aoff + 8 * 3);
    }
    {
        struct sched_arc_cmd_nop_t *n = (struct sched_arc_cmd_nop_t *)(P + off);
        memset(n, 0, sizeof(*n));
        n->opcode = SCHED_COMPUTE_ARC_CMD_NOP;
        off += (unsigned)sizeof(*n);
    }
    {
        struct sched_arc_cmd_alloc_barrier_v2_t *a =
            (struct sched_arc_cmd_alloc_barrier_v2_t *)(P + off);
        memset(a, 0, sizeof(*a));
        a->opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
        a->comp_group_index = cgi.index_in_scheduler;
        a->target_value = full4 ? 36u : ci.numCompletions;
        /* production's alloc barrier (0x41804806) sets both: the SO set is
         * allocated and released by this very command */
        a->rel_so_set = 1;
        a->allocate_so_set = 1;
        if (full4) {
            a->num_engine_group_type = 4;
            a->engine_group_type[0] = 0; a->engine_group_type[1] = 1;
            a->engine_group_type[2] = 2; a->engine_group_type[3] = 3;
        } else {
            a->num_engine_group_type = 1;
            a->engine_group_type[0] = grp;
        }
        off += (unsigned)sizeof(*a);
    }
    {
        /* §11.50: production dispatches after the alloc barrier and names the
         * MME static chunk with static_ecb_list_eng_offset = 1 */
        struct sched_arc_cmd_dispatch_compute_ecb_list_t *d =
            (struct sched_arc_cmd_dispatch_compute_ecb_list_t *)(P + off);
        memset(d, 0, sizeof(*d));
        d->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        d->engine_group_type = grp;
        d->single_static_chunk = 1;
        d->single_dynamic_chunk = 1;
        d->use_gc_nop = 0;
        d->static_ecb_list_offset = CHUNK >> 8;
        d->static_ecb_list_eng_offset = 1;
        d->dynamic_ecb_list_addr_256 = biListD.core_address >> 8;
        off += (unsigned)sizeof(*d);
    }
    {
        struct sched_arc_cmd_dispatch_barrier_t *b =
            (struct sched_arc_cmd_dispatch_barrier_t *)(P + off);
        memset(b, 0, sizeof(*b));
        b->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
        if (full4) {
            b->num_engine_group_type = 4;
            b->engine_group_type[0] = 0; b->engine_group_type[1] = 1;
            b->engine_group_type[2] = 2; b->engine_group_type[3] = 3;
        } else {
            b->num_engine_group_type = 1;
            b->engine_group_type[0] = grp;
        }
        off += (unsigned)sizeof(*b);
    }
    printf("[ecb] program %u bytes, recipe base 0x%llx, dyn list core 0x%x\n", off,
           (unsigned long long)biCbH.device_address, biListD.core_address);

    // control: if argv[2] == "bad", corrupt the first opcode (0x3F is not a
    // scheduler command). If the completion wait still returns 0, then
    // "wait rc=0" is NOT evidence that the scheduler executed the program.
    if (argc > 2 && strcmp(argv[2], "bad") == 0) {
        printf("[ecb] CONTROL: first opcode forced to 0x3F (was 0x%02x)\n", P[0]);
        P[0] = 0x3F;
    }

    rc = scal_stream_submit(st, off, si.submission_alignment);
    printf("[ecb] submit rc=%d (pi=%u align=%u)\n", rc, off, si.submission_alignment);
    fflush(stdout);

    /* h250 Item 3: the same submitted program, sampled once at t=1 s and once
     * at t=5 s with NO polling. Comparison partner: the nodump poll run.
     * Samples both the QMAN CINST/CDATA window (which h245 saw all-zero through
     * the poll and changed afterwards) and the MON_ARM window. */
    if (arm_qquiet) {
        usleep(1000000);
        sample("qquiet t=1s (no poll)", 0x1000007FFC0C0000ull);
        monarm_dump("qquiet t=1s (no poll)");
        usleep(4000000);
        sample("qquiet t=5s (no poll)", 0x1000007FFC0C0000ull);
        monarm_dump("qquiet t=5s (no poll)");
        scal_destroy(s);
        hlthunk_close(g_fd);
        return 0;
    }
    /* §11.69: the MME CP moves only after the submit; poll instead of sampling
     * once, so the transition is visible and the next arm can target it.
     * h245: CQ accounting (CQ_TSZ +0xA1B0, CQ_PTR +0xA1C4, CP_STS_4 +0xA378)
     * in the same line as the CP instruction, with the numeric rc of every
     * read so 0 ms / 1 s / 5 s samples live in one run. */
    for (int t = 0; t < 20; t++) {
        uint32_t inst_l = 0, inst_h = 0, data_l = 0, data_h = 0, cmd = 0, sts4 = 0;
        uint32_t cqtsz = 0, cqptr = 0;
        const uint64_t base = 0x1000007FFC0C0000ull;
        const int r1 = dbg_read_block(base + 0x38C, &inst_l, 4);
        const int r2 = dbg_read_block(base + 0x3A0, &inst_h, 4);
        const int r3 = dbg_read_block(base + 0x404, &data_l, 4);
        const int r4 = dbg_read_block(base + 0x418, &data_h, 4);
        const int r5 = dbg_read_block(base + 0xB004, &cmd, 4);
        const int r6 = dbg_read_block(base + 0x378, &sts4, 4);
        const int r7 = dbg_read_block(base + 0xA1B0, &cqtsz, 4);
        const int r8 = dbg_read_block(base + 0xA1C4, &cqptr, 4);
        printf("[poll] %3dms inst=%08x%08x data=%08x%08x cmd=%08x sts4=%08x "
               "cqtsz=%08x cqptr=%08x rc=%d,%d,%d,%d,%d,%d,%d,%d\n", t * 250,
               inst_h, inst_l, data_h, data_l, cmd, sts4, cqtsz, cqptr,
               r1, r2, r3, r4, r5, r6, r7, r8);
        fflush(stdout);
        usleep(250000);
    }
    sample("sched after submit", 0x1000007FFCE92000ull);
    sample("after sched submit", 0x1000007FFC0C0000ull);
    if (arm_dump_on) monarm_dump("after sched submit");
    sweep("dupq submit", 0x1000007FFCE892D8ull, 4);
    sweep("eng_aux submit", 0x1000007FFC0C8580ull, 4);

    if (rc == 0) {
        /* the PDMA barrier already took the counter to 1; the scheduler
         * program is the SECOND completion. Waiting on 1 was a no-op (§11.69). */
        int w = scal_completion_group_wait(cg, 2, 5000000);
        printf("[ecb] wait target=2 rc=%d (0 = scheduler completed, -2 = timed out)\n", w);
        if (w != 0) {
            uint32_t probe1 = 0, probe8 = 0;
            printf("[ecb] completion counters unreadable through scal; see regs\n");
            (void) probe1; (void) probe8;
        }
    }
    sample("sched after wait", 0x1000007FFCE92000ull);
    sample("after wait", 0x1000007FFC0C0000ull);
    if (arm_dump_on) monarm_dump("after wait");
    /* witness: did the scheduler's own state move across the submit? */
    if (g_sched_regs_a_valid) {
        uint32_t regs[256];
        memset(regs, 0, sizeof regs);
        scal_control_core_debug_info_t di;
        memset(&di, 0, sizeof di);
        const int drc = scal_control_core_get_debug_info(g_sched_core, regs, 256, &di);
        unsigned moved = 0;
        printf("[sched] after submit: rc=%d hb=%u returned=%u\n", drc, di.heartBeat,
               di.returnedSize);
        for (unsigned i = 0; i < 256; i++) {
            if (regs[i] != g_sched_regs_a[i]) {
                printf("[sched] moved reg[%u]: 0x%08x -> 0x%08x\n", i, g_sched_regs_a[i], regs[i]);
                moved++;
            }
        }
        printf("[sched] moved dwords: %u\n", moved);
        fflush(stdout);
    }
    sweep("dupq wait", 0x1000007FFCE892D8ull, 4);
    sweep("eng_aux wait", 0x1000007FFC0C8580ull, 4);

    {
        uint32_t after[2] = { 0, 0 };
        int rr = dbg_read_block(0x1000007ffc0cb000ULL, after, 8);
        printf("[ecb] mme ctrl after : rc=%d 0x%08x 0x%08x   (before 0x%08x 0x%08x)\n",
               rr, after[0], after[1], before[0], before[1]);
        printf("[ecb] cmd register consumed? %s\n",
               (after[1] == 0x000083FFu) ? "YES (engine executed the CB)" : "no");
    }

    sleep(1);
    scal_destroy(s);
    hlthunk_close(g_fd);
    return 0;
}
