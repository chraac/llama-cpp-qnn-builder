/* h289 -- ARM A, one card submit: the LEGACY MME GEMM descriptor + command,
 * carried through the hand-built ECB dispatch path (engine_group_type = 0),
 * instead of the legacy direct-CS QMAN route. This is a TRANSPORT test: the
 * descriptor and its CB are byte-identical to the tree's own builder (proved
 * card-free by h289_cb_identity), so the only variable is the transport.
 *
 * Prior art: §11.47 (the same CB through the ECB list, nullDesc) is the arm
 * being re-run; what changed is the carrier (h284 legal target, h287b/c MME
 * barrier count = 5, h287e/h288b the engine executes our CB). §11.30 computed
 * this descriptor's GEMM through the legacy route (C = 1536.0), so the
 * expected output needs no new arithmetic.
 *
 * Source check (vendor): Intel_Gaudi3_Software/synapse/src/eager/lib/
 * chip_specification/gaudi2/recipe/mme_template_gen.h:34-71, :276-310 builds a
 * per-engine 744-B engine-descriptor blob referenced by static_desc_v2 with
 * EngArcBufferAddrBase::EXECUTE and offsets 0x10/0x2f8; its bulk write starts
 * at 0xB028 (arch_non_tensor_start: recipe_hal_defs.h:26, block_data.h:38),
 * not the Gaudi1-shaped 0xB008 poke. The h267 capture holds those two blobs
 * (run_logs/.../h267probe/cap/g0_0_desc2_cpu{0,1}_idx1_off{10,2f8}.bin) but
 * their descriptor body is a template with 0xC0C0C0C0 patch placeholders, so
 * arm B would require inventing the descriptor fields. Hence ARM A, labeled.
 *
 * argv[1] bus id (default 0000:01:00.0)
 * argv[2] image (default /tmp/h289probe/h289_base.bin; h284_base.bin copy)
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
#include "h289_desc.h"

#define CCB_SIZE 65536u
#define REGION   65536u
#define IMG      16384u
#define EXT_IMG  65536u
#define CHUNK    2048u

/* DCORE0_MME_QM_ARC_DCCM: the group-0 QMAN carrying the CB (h288). */
#define QMAN_BASE 0x1000007FFC0C0000ull

/* operand layout inside one hbm_shared buffer */
#define A_OFF    0x00000ull
#define A_BYTES  0x40000u              /* 512x256 f16 */
#define B_OFF    0x40000ull
#define B_BYTES  0x20000u              /* 256x256 f16 */
#define C_OFF    0x60000ull
#define C_BYTES  0x80000u              /* 262144 f16, as the §11.30 probe */
#define OP_BYTES 0x100000ull

/* image offsets (h284 carrier) */
#define NOP_OFF  0x8000u
#define DYN_OFF  0x8400u
#define STA_OFF  0x8500u
#define CB_OFF   0x8820u               /* recipe_base + 0x820 */
#define CB_AOFF  0x820u
#define CB_LEN   768u

static int g_fd;

/* fp16 -> fp32, for the C report only */
static float half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) & 1u, exp = (uint32_t)(h >> 10) & 0x1fu,
             man = (uint32_t)h & 0x3ffu, f;
    if (exp == 0) {
        if (man == 0) {
            f = sign << 31;
        } else {
            uint32_t e = 127u - 15u + 1u;
            while (!(man & 0x400u)) { man <<= 1; e--; }
            man &= 0x3ffu;
            f = (sign << 31) | (e << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        f = (sign << 31) | 0x7f800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    {
        float out;
        memcpy(&out, &f, 4);
        return out;
    }
}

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

static void ring_pad_to(uint8_t *P, unsigned *off, unsigned align)
{
    unsigned pos = *off % align;
    if (pos == 0) return;
    unsigned rem = align - pos;
    if (rem < sizeof(struct sched_arc_cmd_nop_t)) { *off += rem; return; }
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
    { 0xA1B0, "CQ_TSZ"   }, { 0xA1C4, "CQ_PTR"   },
    { 0xA378, "CP_STS4"  }, { 0xA38C, "CINST_L"  }, { 0xA3A0, "CINST_H" },
    { 0xA404, "CDATA_L"  }, { 0xA418, "CDATA_H"  },
    { 0xB000, "MME_CTRL" }, { 0xB004, "MME_CMD"  },
};
#define NWIT (sizeof(wit) / sizeof(wit[0]))
static uint32_t g_wit[3][NWIT];

static void witness(int slot, const char *tag)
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
    printf("[wit] %-6s bad_reads=%d\n", tag, bad);
    fflush(stdout);
}

/* one PDMA transfer + one cg-signal packet per submit (§11.51) */
static int pdma_chunk(scal_stream_handle_t st, scal_comp_group_handle_t cg,
                      unsigned cg_index, scal_stream_info_t *si,
                      scal_buffer_info_t *bic, scal_buffer_info_t *bis,
                      scal_buffer_info_t *bir, unsigned *off,
                      const uint8_t *src, uint64_t dst_off, unsigned len,
                      int *target, const char *tag, int *nr)
{
    uint8_t *P = (uint8_t *)bic->host_address;
    const unsigned align = si->command_alignment ? si->command_alignment : 256u;
    const unsigned psz = (unsigned)(sizeof(struct sched_arc_cmd_pdma_batch_transfer_t) +
                                    sizeof(((struct sched_arc_cmd_pdma_batch_transfer_t *)0)->batch_params[0]));

    if (src != (const uint8_t *)bis->host_address) {
        memset(bis->host_address, 0, len);
        memcpy(bis->host_address, src, len);
    }

    ring_place(P, off, align, psz);
    struct sched_arc_cmd_pdma_batch_transfer_t *t =
        (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + *off);
    memset(t, 0, psz);
    t->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    t->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
    t->workload_type = 0;
    t->batch_count = 1;
    t->batch_params[0].transfer_size = len;
    t->batch_params[0].src_addr = bis->device_address;
    t->batch_params[0].dst_addr = bir->device_address + dst_off;
    *off += psz;

    ring_place(P, off, align, psz);
    struct sched_arc_cmd_pdma_batch_transfer_t *b =
        (struct sched_arc_cmd_pdma_batch_transfer_t *)(P + *off);
    memset(b, 0, psz);
    b->opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    b->engine_group_type = SCAL_PDMA_TX_DATA_GROUP;
    b->signal_to_cg = 1;
    b->workload_type = 0;
    b->batch_count = 1;
    b->batch_params[0].transfer_size = 0;
    b->pay_addr = cg_index;
    *off += psz;

    int rc = scal_stream_submit(st, *off, si->submission_alignment);
    (*target)++;
    int w = (rc == 0) ? scal_completion_group_wait(cg, *target, 5000000) : -99;

    int ok = (rc == 0);
    unsigned o;
    for (o = 0; o < len && ok; o += 4096u) {
        unsigned c = (len - o < 4096u) ? (len - o) : 4096u;
        uint8_t full[4096];
        const int r = rd(bir->device_address + dst_off + o, full, c);
        if (r || memcmp(full, src + o, c) != 0) ok = 0;
    }
    printf("[rpy] %-11s #%d dst=+0x%05llx len=%u submit=%d wait=%d cmp=%s pi=%u\n",
           tag, *nr, (unsigned long long)dst_off, len, rc, w,
           ok ? "MATCH" : "MISMATCH", *off);
    fflush(stdout);
    (*nr)++;
    return ok ? 0 : -1;
}

int main(int argc, char **argv)
{
    const char *busid = (argc > 1) ? argv[1] : "0000:01:00.0";
    const char *img = (argc > 2) ? argv[2] : "/tmp/h289probe/h289_base.bin";
    g_fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, busid);
    printf("[rpy] fd=%d\n", g_fd);
    if (g_fd < 0) return 1;
    struct hl_debug_args m;
    memset(&m, 0, sizeof(m));
    m.op = HL_DEBUG_OP_SET_MODE; m.enable = 1;
    printf("[rpy] setmode %d\n", hlthunk_debug(g_fd, &m));
    fflush(stdout);

    scal_handle_t s = NULL;
    int rc = scal_init(g_fd, ":/default.json", &s, NULL);
    printf("[rpy] scal_init %d\n", rc);
    if (rc) return 2;

    scal_pool_handle_t ph = NULL, pd = NULL;
    scal_buffer_handle_t ccb = NULL, reg = NULL, stage = NULL, opdev = NULL, opstg = NULL;
    scal_buffer_info_t bic, bir, bis, bio, bix;
    memset(&bic, 0, sizeof(bic)); memset(&bir, 0, sizeof(bir));
    memset(&bis, 0, sizeof(bis)); memset(&bio, 0, sizeof(bio));
    memset(&bix, 0, sizeof(bix));
    scal_get_pool_handle_by_name(s, "host_shared", &ph);
    scal_get_pool_handle_by_name(s, "hbm_shared", &pd);
    scal_allocate_buffer(ph, CCB_SIZE, &ccb);
    scal_allocate_buffer(pd, REGION, &reg);
    scal_allocate_buffer(ph, IMG, &stage);
    scal_buffer_get_info(ccb, &bic);
    scal_buffer_get_info(reg, &bir);
    scal_buffer_get_info(stage, &bis);
    printf("[rpy] ccb core=0x%x region core=0x%x dev=0x%llx host=%p stage host=%p dev=0x%llx\n",
           bic.core_address, bir.core_address, (unsigned long long)bir.device_address,
           bir.host_address, bis.host_address, (unsigned long long)bis.device_address);

    /* operands: one hbm_shared block + one host_shared staging block */
    int a_rc = scal_allocate_buffer(pd, OP_BYTES, &opdev);
    int b_rc = scal_allocate_buffer(ph, OP_BYTES, &opstg);
    printf("[rpy] operand alloc hbm rc=%d host rc=%d\n", a_rc, b_rc);
    if (a_rc || b_rc) { printf("[rpy] STOP: operand buffers (no submit made)\n");
        scal_destroy(s); hlthunk_close(g_fd); return 3; }
    scal_buffer_get_info(opdev, &bio);
    scal_buffer_get_info(opstg, &bix);
    printf("[rpy] opdev core=0x%x dev=0x%llx | opstg host=%p dev=0x%llx\n",
           bio.core_address, (unsigned long long)bio.device_address,
           bix.host_address, (unsigned long long)bix.device_address);
    if (!bis.host_address || !bic.host_address || !bix.host_address) {
        printf("[rpy] unexpected layout, aborting (no submit made)\n");
        scal_destroy(s); hlthunk_close(g_fd); return 3;
    }

    FILE *f = fopen(img, "rb");
    if (!f) { printf("[rpy] cannot open %s (no submit made)\n", img); return 4; }
    long fsz;
    fseek(f, 0, SEEK_END); fsz = ftell(f); fseek(f, 0, SEEK_SET);
    if (fsz != (long)EXT_IMG) {
        printf("[rpy] image %ld bytes: expected %u (h284 carrier)\n", fsz, EXT_IMG);
        fclose(f); return 4;
    }
    unsigned char *image = calloc(1, (size_t)fsz);
    if (fread(image, 1, (size_t)fsz, f) != (size_t)fsz) { fclose(f); return 4; }
    fclose(f);

    /* ---- verify the captured static descriptor before patching it ---- */
    {
        uint32_t sd, so;
        memcpy(&sd, image + STA_OFF + 4, 4);
        memcpy(&so, image + STA_OFF + 8, 4);
        unsigned scmd = sd & 0xf, cpu = (sd >> 8) & 0xff, sz = (sd >> 16) & 0x1fff,
                 idx = sd >> 29;
        printf("[rpy] captured static desc: cmd=%u cpu=%u size=%u idx=%u offset=0x%x\n",
               scmd, cpu, sz, idx, so);
        if (scmd != 5 || cpu != 254 || sz != 128 || idx != 0 || so != 0x20) {
            printf("[rpy] STOP: not the captured descriptor shape (no submit made)\n");
            return 5;
        }
        /* the three bytes this run changes: size 128 -> CB_LEN, offset 0x20 -> 0x820 */
        sd = (sd & ~(0x1FFFu << 16)) | ((CB_LEN & 0x1FFFu) << 16);
        so = CB_AOFF;
        memcpy(image + STA_OFF + 4, &sd, 4);
        memcpy(image + STA_OFF + 8, &so, 4);
        printf("[rpy] patched static desc: size=%u offset=0x%x target=base+0x%x\n",
               (sd >> 16) & 0x1fff, so, so);
        if (NOP_OFF + so + CB_LEN > REGION) {
            printf("[rpy] STOP: CB target past the region (no submit made)\n");
            return 5;
        }
    }

    /* ---- build the legacy GEMM descriptor + CB with the real operand VAs ---- */
    {
        static uint32_t desc[H289_DESC_DW];
        uint8_t cb[1024];
        const uint64_t a_va = bio.device_address + A_OFF;
        const uint64_t b_va = bio.device_address + B_OFF;
        const uint64_t c_va = bio.device_address + C_OFF;
        const uint32_t sob32 = 0xFC101000u; /* smsync::sob_addr(0, 0x400) low 32 */
        unsigned n;
        h289_build_mul_desc(desc, a_va, b_va, c_va, sob32);
        n = h289_build_cb(cb, desc);
        if (n != CB_LEN) { printf("[rpy] STOP: CB %u != %u (no submit made)\n", n, CB_LEN); return 5; }
        memcpy(image + CB_OFF, cb, n);
        printf("[rpy] operands A=0x%llx B=0x%llx C=0x%llx; desc va dwords: "
               "%08x %08x %08x %08x %08x %08x %08x %08x; cb_len=%u\n",
               (unsigned long long)a_va, (unsigned long long)b_va,
               (unsigned long long)c_va,
               desc[0x008 / 4], desc[0x00C / 4], desc[0x010 / 4], desc[0x014 / 4],
               desc[0x018 / 4], desc[0x01C / 4], desc[0x020 / 4], desc[0x024 / 4], n);
        printf("[rpy] cb first=%08x %08x last=%08x %08x tail=%08x %08x %08x %08x\n",
               *(uint32_t *)&cb[0], *(uint32_t *)&cb[4],
               *(uint32_t *)&cb[184 * 4], *(uint32_t *)&cb[185 * 4],
               *(uint32_t *)&cb[186 * 4], *(uint32_t *)&cb[188 * 4],
               *(uint32_t *)&cb[190 * 4], *(uint32_t *)&cb[191 * 4]);
        printf("[rpy] cbdwords:");
        for (unsigned i = 0; i < n / 4; i++) printf(" %08x", ((uint32_t *)cb)[i]);
        printf("\n");
        fflush(stdout);
    }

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
    printf("[rpy] cg idx=%u sub_align=%u cmd_align=%u\n", cgi.index_in_scheduler,
           si.submission_alignment, si.command_alignment);
    fflush(stdout);

    uint8_t *P = (uint8_t *)bic.host_address;
    memset(P, 0, 32768);
    unsigned off = 0;
    int target = 0, nr = 0;

    /* ---- publish the two image chunks (0x8000..0x87FF, 0x8800..0x8FFF) ---- */
    for (unsigned c = 0x8000; c < 0x9000; c += CHUNK) {
        if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bis, &bir,
                       &off, image + c, c, CHUNK, &target, "img-chunk", &nr)) {
            printf("[rpy] STOP: image chunk 0x%x did not land (no launch)\n", c);
            scal_destroy(s); hlthunk_close(g_fd); return 6;
        }
    }

    /* ---- fill + publish the operands: A=3.0, B=2.0, C=-1.0 sentinel ---- */
    {
        uint8_t *host = (uint8_t *)bix.host_address;
        uint16_t *h16 = (uint16_t *)host;
        const uint16_t a_half = 0x4200u; /* fp16 3.0 */
        const uint16_t b_half = 0x4000u; /* fp16 2.0 */
        const uint16_t c_sent = 0xBC00u; /* fp16 -1.0 */
        unsigned i;
        memset(host, 0, OP_BYTES);
        for (i = 0; i < A_BYTES / 2u; i++) h16[i] = a_half;
        for (i = 0; i < B_BYTES / 2u; i++) h16[B_OFF / 2u + i] = b_half;
        for (i = 0; i < C_BYTES / 2u; i++) h16[C_OFF / 2u + i] = c_sent;
        if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bix, &bio,
                       &off, host, 0, OP_BYTES, &target, "operands", &nr)) {
            printf("[rpy] STOP: operands did not land (no launch)\n");
            scal_destroy(s); hlthunk_close(g_fd); return 6;
        }
    }

    witness(0, "before");

    /* ---- the launch program: group 0 (MME), target 5 ---- */
    const unsigned calign = si.command_alignment ? si.command_alignment : 256u;
    {
        const size_t ao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        ring_place(P, &off, calign, (unsigned)(ao + 8));
        struct sched_arc_cmd_update_recipe_base_v2_t *u =
            (struct sched_arc_cmd_update_recipe_base_v2_t *)(P + off);
        memset(u, 0, ao + 8);
        u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        u->num_recipe_addrs = 1;
        u->num_engine_group_type = 1;
        u->recipe_base_index0 = 0;
        u->engine_group_type[0] = 0; /* SCHED_GROUP_MME_COMPUTE */
        uint64_t bases[1];
        bases[0] = bir.device_address + 0x8000;
        memcpy(P + off + ao, bases, sizeof(bases));
        off += (unsigned)(ao + 8);
        ring_place(P, &off, calign, 8);
        put32(P, off, 0x00000025u); off += 8;
    }
    {
        ring_place(P, &off, calign, (unsigned)(sizeof(struct sched_arc_cmd_alloc_barrier_v2_t) + 4));
        struct sched_arc_cmd_alloc_barrier_v2_t *a =
            (struct sched_arc_cmd_alloc_barrier_v2_t *)(P + off);
        memset(a, 0, sizeof(*a));
        a->opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
        a->comp_group_index = cgi.index_in_scheduler;
        a->target_value = 5;          /* h287b/h288: 2 MME engines x 2 + force_order */
        a->rel_so_set = 1; a->allocate_so_set = 1;
        a->num_engine_group_type = 1;
        a->engine_group_type[0] = 0;  /* MME */
        off += (unsigned)sizeof(*a);
        put32(P, off, 0x00000001u); off += 4;
    }
    {
        ring_place(P, &off, calign, (unsigned)sizeof(struct sched_arc_cmd_dispatch_compute_ecb_list_t));
        struct sched_arc_cmd_dispatch_compute_ecb_list_t *d =
            (struct sched_arc_cmd_dispatch_compute_ecb_list_t *)(P + off);
        memset(d, 0, sizeof(*d));
        d->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        d->engine_group_type = 0;     /* SCHED_GROUP_MME_COMPUTE */
        d->single_static_chunk = 1;
        d->single_dynamic_chunk = 1;
        d->static_ecb_list_offset = 1;
        d->static_ecb_list_eng_offset = 0;
        d->use_gc_nop = 0;
        d->dynamic_ecb_list_addr_256 = (bir.core_address + 0x8400u) >> 8;
        off += (unsigned)sizeof(*d);
    }
    {
        ring_place(P, &off, calign, (unsigned)sizeof(struct sched_arc_cmd_dispatch_barrier_t));
        struct sched_arc_cmd_dispatch_barrier_t *b =
            (struct sched_arc_cmd_dispatch_barrier_t *)(P + off);
        memset(b, 0, sizeof(*b));
        b->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
        b->num_engine_group_type = 1;
        b->engine_group_type[0] = 0;
        off += (unsigned)sizeof(*b);
        ring_place(P, &off, calign, 4);
        put32(P, off, 0x00000004u); off += 4;
    }
    printf("[rpy] launch program %u bytes; descriptor target region+0x%x; group MME target_value=5\n",
           off, CB_AOFF);
    fflush(stdout);

    rc = scal_stream_submit(st, off, si.submission_alignment);
    printf("[rpy] launch submit %d (pi=%u)\n", rc, off);
    fflush(stdout);

    usleep(1000000);
    witness(1, "t=1s");
    usleep(4000000);
    witness(2, "t=5s");

    int w = (rc == 0) ? scal_completion_group_wait(cg, target + 1, 5000000) : -99;
    printf("[rpy] launch wait rc=%d (target %d)\n", w, target + 1);

    {
        unsigned moved = 0;
        for (unsigned i = 0; i < NWIT; i++) {
            if (g_wit[1][i] != g_wit[0][i] || g_wit[2][i] != g_wit[0][i]) {
                printf("[rpy] moved %-9s before=0x%08x t1=0x%08x t5=0x%08x\n",
                       wit[i].name, g_wit[0][i], g_wit[1][i], g_wit[2][i]);
                moved++;
            }
        }
        printf("[rpy] witness: moved_dwords=%u wait=%d\n", moved, w);
    }

    /* ---- read C back and compare against the CPU product (1536.0) ---- */
    {
        uint8_t *c = malloc(C_BYTES);
        int rd_ok = 1;
        for (unsigned o = 0; o < C_BYTES && rd_ok; o += 4096u) {
            unsigned n = (C_BYTES - o < 4096u) ? (C_BYTES - o) : 4096u;
            if (rd(bio.device_address + C_OFF + o, c + o, n) != 0) {
                rd_ok = 0;
                printf("[rpy] C readback failed at +0x%x\n", o);
            }
        }
        if (rd_ok) {
            const uint16_t *h = (const uint16_t *)c;
            unsigned n32k = C_BYTES / 2u;
            unsigned n1536 = 0, nsent = 0, nother = 0, nmis = 0;
            float maxdiff = 0.0f;
            for (unsigned i = 0; i < n32k; i++) {
                if (h[i] == 0x6600u) { n1536++; continue; }
                if (h[i] == 0xBC00u) { nsent++; continue; }
                nother++;
            }
            /* the engine writes 131072 elements; every written one must be 1536.0.
             * max |diff| over positions that are not the untouched sentinel. */
            for (unsigned i = 0; i < n32k; i++) {
                float v;
                if (h[i] == 0xBC00u) continue;
                v = half_to_float(h[i]);
                float d = v > 1536.0f ? v - 1536.0f : 1536.0f - v;
                if (d > maxdiff) maxdiff = d;
                if (d > 0.5f) nmis++;
            }
            printf("[rpy] C[%u f16] 1536.0=%u sentinel=%u other=%u max_abs_diff=%g mismatches=%u\n",
                   n32k, n1536, nsent, nother, maxdiff, nmis);
            printf("[rpy] C first8:");
            for (unsigned i = 0; i < 8 && i < n32k; i++)
                printf(" 0x%04x(%g)", h[i], half_to_float(h[i]));
            printf(" | cpu 1536.0\n");
            printf("[rpy] C last8:");
            for (unsigned i = n32k > 8 ? n32k - 8 : 0; i < n32k; i++)
                printf(" 0x%04x(%g)", h[i], half_to_float(h[i]));
            printf("\n");
        }
        free(c);
    }

    {
        const int pass = (rc == 0 && w == 0);
        printf("[rpy] RESULT=%s\n", pass ? "LAUNCH_RETIRED" :
               (rc == 0 ? "LAUNCH_WAIT_TIMEOUT" : "LAUNCH_SUBMIT_FAILED"));
        fflush(stdout);
    }

    sleep(1);
    scal_destroy(s);
    hlthunk_close(g_fd);
    return 0;
}
