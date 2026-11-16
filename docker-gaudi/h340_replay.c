/* h340 -- publish a BUILDER-EMITTED 256-B two-chunk ECB pair (the shell h336
 * proved) through h336's working replay, then price the MME GEMM for the first
 * time. Everything else is h336 byte-for-byte: same program, same recipe base
 * (region+0x8000), same 768-B CB, same dispatch fields, same PDMA sequence,
 * same operands.
 *
 * The ONE new variable vs h336's vendor arm: the published pair is the 256-B
 * emitter's own bytes (h340 build_*_ecb_list_2chunk), not the captured image's.
 * Item 0 (card-free, the C++ gtest) proved those bytes hash to the h336 control
 * (dyn 6bc6ce121be9f26a82aad20f1ca1279f, sta 5bcb4b319ec936eed199f37bddffd757).
 * This replay re-derives the same bytes in C and asserts that md5 BEFORE any
 * submit, so a transcription drift stops the run pre-card. Non-circularity:
 * GOLDEN_* are the measured control's, not the builder's own hash.
 *
 * Env seam: GAUDI_RPY_LISTS=builder|vendor (default builder).
 *   builder -- emit the 256-B pair in C, assert == control md5, publish it.
 *   vendor  -- canary: publish the captured image's shell patched with our
 *              descriptor (h336's control arm); bytes equal the builder's.
 *
 * GAUDI_RPY_GATE_ONLY=1 prints the pre-card byte gate and exits before the
 * first submit (the device is opened; no PDMA or launch is made).
 *
 * Item 2: GAUDI_RPY_REPS (default 20) re-appends the launch program and times
 * each MME GEMM submit+retire; reports median and wall per submit and TFLOPS =
 * 2*512*256*256/time. The CB is dense fp16 (h289 descriptor); the shipped
 * blk128 body is Q4_0 -- not the same math (the MME has no 4-bit dtype).
 *
 * argv[1] bus id (default 0000:01:00.0)
 * argv[2] image (default /tmp/h340probe/h340_base.bin; h336_base.bin copy)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <unistd.h>
#include <stdbool.h>
#include <time.h>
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

/* ECB list geometry (ggml-gaudi ecb namespace) */
#define ECB_CHUNK_SIZE 0x80u
#define ECB_LIST_2CHUNK_SIZE 256u
#define CPU_ID_ALL     0xFEu
#define ECB_CMD_STATIC_DESC_V2 4u
#define ECB_CMD_NOP            1u
#define ECB_CMD_LIST_SIZE      0u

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

/* ---------------- md5 (transcribed from gaudi-ecb-list.h) ---------------- */
static uint32_t md5_rol(uint32_t x, uint32_t c) { return (x << c) | (x >> (32 - c)); }

static void md5_block(uint32_t st[4], const uint8_t * p)
{
    static const uint32_t k[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
        0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
        0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
        0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
        0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
        0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};
    static const uint32_t s[64] = { 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                                    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
                                    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                                    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21 };
    uint32_t m[16];
    for (int i = 0; i < 16; i++) {
        m[i] = (uint32_t) p[4 * i] | ((uint32_t) p[4 * i + 1] << 8) | ((uint32_t) p[4 * i + 2] << 16) |
               ((uint32_t) p[4 * i + 3] << 24);
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    for (int i = 0; i < 64; i++) {
        uint32_t f;
        int      g;
        if (i < 16) {
            f = (b & c) | (~b & d);
            g = i;
        } else if (i < 32) {
            f = (d & b) | (~d & c);
            g = (5 * i + 1) % 16;
        } else if (i < 48) {
            f = b ^ c ^ d;
            g = (3 * i + 5) % 16;
        } else {
            f = c ^ (b | ~d);
            g = (7 * i) % 16;
        }
        const uint32_t tmp = d;
        d = c;
        c = b;
        b = b + md5_rol(a + f + k[i] + m[g], s[i]);
        a = tmp;
    }
    st[0] += a;
    st[1] += b;
    st[2] += c;
    st[3] += d;
}

static void md5_hex(const uint8_t * data, size_t n, char out[33])
{
    uint32_t st[4] = { 0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u };
    const size_t full = n / 64;
    for (size_t i = 0; i < full; i++) {
        md5_block(st, data + i * 64);
    }
    uint8_t tail[128] = {0};
    const size_t rem = n - full * 64;
    if (rem != 0) {
        memcpy(tail, data + full * 64, rem);
    }
    tail[rem] = 0x80;
    const size_t tlen = rem < 56 ? 64 : 128;
    const uint64_t bits = (uint64_t) n * 8;
    for (int i = 0; i < 8; i++) {
        tail[tlen - 8 + i] = (uint8_t) (bits >> (8 * i));
    }
    md5_block(st, tail);
    if (tlen == 128) {
        md5_block(st, tail + 64);
    }
    uint8_t digest[16];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            digest[4 * i + j] = (uint8_t) (st[i] >> (8 * j));
        }
    }
    for (int i = 0; i < 16; i++) {
        snprintf(out + 2 * i, 3, "%02x", digest[i]);
    }
}

/* ------------- ECB list builders (C transcription of the backend) -------- */
static void put_u32(uint8_t * b, uint32_t o, uint32_t v) { memcpy(b + o, &v, 4); }

static uint32_t ecb_list_size_word(uint32_t list_bytes, bool topology_start, bool yield)
{
    return (ECB_CMD_LIST_SIZE & 0xF) | ((yield ? 1u : 0u) << 4) | ((topology_start ? 1u : 0u) << 5) |
           ((list_bytes & 0xFFFFFFu) << 8);
}

static uint32_t ecb_nop_word(uint32_t padding_dwords, bool switch_cq, uint32_t dma_completion, bool yield)
{
    return (ECB_CMD_NOP & 0xF) | ((yield ? 1u : 0u) << 4) | ((dma_completion & 0x7u) << 5) |
           ((switch_cq ? 1u : 0u) << 8) | ((padding_dwords & 0x7FFFFFu) << 9);
}

static uint32_t ecb_static_desc_word0(uint32_t cpu_index, uint32_t size_bytes, uint32_t addr_index, bool yield)
{
    return (ECB_CMD_STATIC_DESC_V2 & 0xF) | ((yield ? 1u : 0u) << 4) | ((cpu_index & 0xFFu) << 8) |
           ((size_bytes & 0x1FFFu) << 16) | ((addr_index & 0x7u) << 29);
}

static void put_pad_nop(uint8_t * p, uint32_t offset, uint32_t chunk_end, bool switch_cq)
{
    const uint32_t remaining = chunk_end - offset;
    const uint32_t pad_dwords = (remaining - 4) / 4;
    put_u32(p, offset, ecb_nop_word(pad_dwords, switch_cq, 0, false));
}

/* h340 -- C transcription of build_dynamic_ecb_list_2chunk (256-B two-chunk). */
static uint32_t h340_build_dynamic_2chunk(uint8_t * out)
{
    const uint32_t total = ECB_LIST_2CHUNK_SIZE; /* 256 */
    memset(out, 0, total);
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));
    /* switch_cq NOP at the dynamic list's start (padding 0) */
    put_u32(out, 4, ecb_nop_word(0, /*switch_cq=*/true, 0, false));
    /* filler NOP to 256 (padding 61) */
    put_pad_nop(out, 8, total, false);
    return total;
}

/* h340 -- C transcription of build_static_ecb_list_2chunk (256-B, one desc). */
static uint32_t h340_build_static_2chunk(uint8_t * out)
{
    const uint32_t total = ECB_LIST_2CHUNK_SIZE; /* 256 */
    memset(out, 0, total);
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));
    /* {size 768, addr_index 0, addr_offset 0x820, cpu_index CPU_ID_ALL},
     * opcode 5 (h327 zero-nibble overwrite; default is 4) */
    uint32_t w0 = ecb_static_desc_word0(CPU_ID_ALL, CB_LEN, 0, false);
    w0 = (w0 & ~0xFu) | (5u & 0xFu);
    put_u32(out, 4, w0);
    put_u32(out, 8, CB_AOFF);
    /* switch_cq NOP immediately after the last command (padding 0) */
    put_u32(out, 12, ecb_nop_word(0, /*switch_cq=*/true, 0, false));
    /* filler NOP to 256 (padding 59) */
    put_pad_nop(out, 16, total, false);
    return total;
}

/* GOLDEN_* = the h336 MEASURED vendor control's 256-B pair (md5 dyn
 * 6bc6ce121be9f26a82aad20f1ca1279f, sta 5bcb4b319ec936eed199f37bddffd757).
 * These anchor the check externally: the emitter's bytes must equal them, so
 * the chain builder==control closes without trusting the transcription. */
static const uint8_t GOLDEN_DYN[ECB_LIST_2CHUNK_SIZE] = {
    0x20, 0x00, 0x01, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x7a, 0x00, 0x00,
};
static const uint8_t GOLDEN_STA[ECB_LIST_2CHUNK_SIZE] = {
    0x20, 0x00, 0x01, 0x00, 0x05, 0xfe, 0x00, 0x03, 0x20, 0x08, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00,
    0x01, 0x76, 0x00, 0x00,
};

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

static unsigned byte_diff(const uint8_t *a, const uint8_t *b, unsigned n)
{
    unsigned d = 0;
    for (unsigned i = 0; i < n; i++) if (a[i] != b[i]) d++;
    return d;
}

/* like byte_diff, but records the first `max` differing indices */
static unsigned diff_indices(const uint8_t *a, const uint8_t *b, unsigned n,
                             unsigned *idx, unsigned max)
{
    unsigned d = 0;
    for (unsigned i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            if (idx != NULL && d < max) idx[d] = i;
            d++;
        }
    }
    return d;
}

static void print_hex(const char *label, const uint8_t *p, unsigned n)
{
    printf("[lst] %-22s first32:", label);
    for (unsigned i = 0; i < 32 && i < n; i++) printf(" %02x", p[i]);
    printf("\n");
}

/* h340 -- append ONE MME launch program: UPDATE_RECIPE_BASE_V2 + NOP +
 * ALLOC_BARRIER_V2 + DISPATCH_COMPUTE_ECB_LIST_V3 + DISPATCH_BARRIER + FENCE
 * NOP. Identical bytes on every call, so Item 2's timing loop re-dispatches
 * the same GEMM (region_core + 0x8400 dynamic list, base region+0x8000).
 * `region_core` is the region buffer's ARC core address (bir.core_address);
 * the recipe base device VA is derived by the caller's closure via P. */
static void append_launch(uint8_t *P, unsigned *off, unsigned calign,
                          uint64_t recipe_base_dev, uint32_t region_core, uint32_t cg_index)
{
    {
        const size_t ao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        ring_place(P, off, calign, (unsigned)(ao + 8));
        struct sched_arc_cmd_update_recipe_base_v2_t *u =
            (struct sched_arc_cmd_update_recipe_base_v2_t *)(P + *off);
        memset(u, 0, ao + 8);
        u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
        u->num_recipe_addrs = 1;
        u->num_engine_group_type = 1;
        u->recipe_base_index0 = 0;
        u->engine_group_type[0] = 0; /* SCHED_GROUP_MME_COMPUTE */
        uint64_t bases[1];
        bases[0] = recipe_base_dev;
        memcpy(P + *off + ao, bases, sizeof(bases));
        *off += (unsigned)(ao + 8);
        ring_place(P, off, calign, 8);
        put_u32(P, *off, 0x00000025u); *off += 8;
    }
    {
        ring_place(P, off, calign, (unsigned)(sizeof(struct sched_arc_cmd_alloc_barrier_v2_t) + 4));
        struct sched_arc_cmd_alloc_barrier_v2_t *a =
            (struct sched_arc_cmd_alloc_barrier_v2_t *)(P + *off);
        memset(a, 0, sizeof(*a));
        a->opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
        a->comp_group_index = cg_index;
        a->target_value = 5;          /* h287b/h288: 2 MME engines x 2 + force_order */
        a->rel_so_set = 1; a->allocate_so_set = 1;
        a->num_engine_group_type = 1;
        a->engine_group_type[0] = 0;  /* MME */
        *off += (unsigned)sizeof(*a);
        put_u32(P, *off, 0x00000001u); *off += 4;
    }
    {
        ring_place(P, off, calign, (unsigned)sizeof(struct sched_arc_cmd_dispatch_compute_ecb_list_t));
        struct sched_arc_cmd_dispatch_compute_ecb_list_t *d =
            (struct sched_arc_cmd_dispatch_compute_ecb_list_t *)(P + *off);
        memset(d, 0, sizeof(*d));
        d->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        d->engine_group_type = 0;     /* SCHED_GROUP_MME_COMPUTE */
        d->single_static_chunk = 1;
        d->single_dynamic_chunk = 1;
        d->static_ecb_list_offset = 1;
        d->static_ecb_list_eng_offset = 0;
        d->use_gc_nop = 0;
        d->dynamic_ecb_list_addr_256 = (region_core + 0x8400u) >> 8;
        *off += (unsigned)sizeof(*d);
    }
    {
        ring_place(P, off, calign, (unsigned)sizeof(struct sched_arc_cmd_dispatch_barrier_t));
        struct sched_arc_cmd_dispatch_barrier_t *b =
            (struct sched_arc_cmd_dispatch_barrier_t *)(P + *off);
        memset(b, 0, sizeof(*b));
        b->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
        b->num_engine_group_type = 1;
        b->engine_group_type[0] = 0;
        *off += (unsigned)sizeof(*b);
        ring_place(P, off, calign, 4);
        put_u32(P, *off, 0x00000004u); *off += 4;
    }
}

int main(int argc, char **argv)
{
    const char *busid = (argc > 1) ? argv[1] : "0000:01:00.0";
    const char *img = (argc > 2) ? argv[2] : "/tmp/h340probe/h340_base.bin";
    const char *mode = getenv("GAUDI_RPY_LISTS");
    if (mode == NULL || mode[0] == '\0') mode = "builder";
    const bool is_vendor  = strcmp(mode, "vendor")  == 0;
    const bool is_builder = strcmp(mode, "builder") == 0;
    if (!is_vendor && !is_builder) {
        printf("[rpy] STOP: GAUDI_RPY_LISTS=%s is not builder|vendor (no submit made)\n", mode);
        return 1;
    }
    const char *gate_env = getenv("GAUDI_RPY_GATE_ONLY");
    const bool gate_only = (gate_env != NULL && strcmp(gate_env, "1") == 0);
    if (gate_only) printf("[rpy] GAUDI_RPY_GATE_ONLY=1: gate only, no submit\n");

    /* Item 0's bytes on the C side: emit the builder's 256-B pair card-free and
     * assert it equals the h336 measured control BEFORE anything touches the
     * device. Non-circular: GOLDEN_* are the control's, not the builder's. */
    uint8_t dyn_b[ECB_LIST_2CHUNK_SIZE], sta_b[ECB_LIST_2CHUNK_SIZE];
    h340_build_dynamic_2chunk(dyn_b);
    h340_build_static_2chunk(sta_b);
    {
        char md_d[33], md_s[33];
        md5_hex(dyn_b, sizeof(dyn_b), md_d);
        md5_hex(sta_b, sizeof(sta_b), md_s);
        printf("[lst] lists mode=%s\n", mode);
        print_hex("builder dynamic", dyn_b, sizeof(dyn_b));
        print_hex("builder static", sta_b, sizeof(sta_b));
        printf("[lst] builder dynamic md5=%s\n", md_d);
        printf("[lst] builder static  md5=%s\n", md_s);
        const bool gd = strcmp(md_d, "6bc6ce121be9f26a82aad20f1ca1279f") == 0;
        const bool gs = strcmp(md_s, "5bcb4b319ec936eed199f37bddffd757") == 0;
        printf("[lst] builder md5 == h336 control: dyn=%s sta=%s\n",
               gd ? "MATCH" : "MISMATCH", gs ? "MATCH" : "MISMATCH");
        if (!gd || !gs ||
            memcmp(dyn_b, GOLDEN_DYN, sizeof(GOLDEN_DYN)) != 0 ||
            memcmp(sta_b, GOLDEN_STA, sizeof(GOLDEN_STA)) != 0) {
            printf("[rpy] STOP: builder bytes != h336 control (no submit made)\n");
            return 1;
        }
        printf("[lst] builder 256-B pair == GOLDEN (h336 control) bytes: MATCH\n");
    }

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

    /* the pristine captured vendor shell: both 256-B slots, before the static
     * descriptor patch below mutates the image */
    uint8_t src_dyn[256], src_sta[256];
    memcpy(src_dyn, image + DYN_OFF, 256);
    memcpy(src_sta, image + STA_OFF, 256);

    /* ---- verify the captured static descriptor + the anchored image ---- */
    {
        uint32_t sd, so;
        memcpy(&sd, image + STA_OFF + 4, 4);
        memcpy(&so, image + STA_OFF + 8, 4);
        unsigned scmd = sd & 0xf, cpu = (sd >> 8) & 0xff, sz = (sd >> 16) & 0x1fff,
                 idx = sd >> 29;
        printf("[rpy] captured static desc (source image): cmd=%u cpu=%u size=%u idx=%u offset=0x%x\n",
               scmd, cpu, sz, idx, so);
        /* the h289 carrier identity (patched below to our 768-B CB target) */
        if (scmd != 5 || cpu != 254 || sz != 128 || idx != 0 || so != 0x20) {
            printf("[rpy] STOP: not the captured descriptor shape (no submit made)\n");
            return 5;
        }
        /* extra non-circular check: the captured image, patched with our
         * descriptor, IS the builder's pair (so publishing either is one submit
         * of the same bytes). Compares against GOLDEN, not the builder's hash. */
        uint8_t patched_dyn[256], patched_sta[256];
        memcpy(patched_dyn, src_dyn, 256);
        memcpy(patched_sta, src_sta, 256);
        sd = (sd & ~(0x1FFFu << 16)) | ((CB_LEN & 0x1FFFu) << 16);
        so = CB_AOFF;
        memcpy(patched_sta + 4, &sd, 4);
        memcpy(patched_sta + 8, &so, 4);
        const bool img_ok = memcmp(patched_dyn, GOLDEN_DYN, 256) == 0 &&
                            memcmp(patched_sta, GOLDEN_STA, 256) == 0;
        printf("[rpy] captured+patched image == GOLDEN pair (== builder bytes): %s\n",
               img_ok ? "MATCH" : "MISMATCH");
        if (!img_ok) {
            printf("[rpy] STOP: the anchored image's patched pair != the builder's (no submit made)\n");
            return 5;
        }
        memcpy(image + DYN_OFF, patched_dyn, 256);
        memcpy(image + STA_OFF, patched_sta, 256);
        printf("[rpy] patched static desc: size=%u offset=0x%x target=base+0x%x\n",
               (sd >> 16) & 0x1fff, so, so);
        if (NOP_OFF + CB_AOFF + CB_LEN > REGION) {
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
    memset(P, 0, CCB_SIZE);
    unsigned off = 0;
    int target = 0, nr = 0;

    /* ================= PRE-CARD GATE (no submit made yet) ==================
     * Item 0's bytes re-derived in C: the 256-B emitter's pair must equal the
     * h336 measured control (md5 AND full 256 bytes), and the anchored image's
     * patched pair must equal the same GOLDEN. A drift stops the run before the
     * first PDMA chunk. Witness is C + MME_CTRL, never the CQ words. */
    {
        bool ok = true;
        char md[33], mdp[33];
        md5_hex(dyn_b, sizeof(dyn_b), md);
        md5_hex(sta_b, sizeof(sta_b), mdp);
        const bool gd = strcmp(md,  "6bc6ce121be9f26a82aad20f1ca1279f") == 0;
        const bool gs = strcmp(mdp, "5bcb4b319ec936eed199f37bddffd757") == 0;
        const bool bd = memcmp(dyn_b, GOLDEN_DYN, sizeof(GOLDEN_DYN)) == 0;
        const bool bs = memcmp(sta_b, GOLDEN_STA, sizeof(GOLDEN_STA)) == 0;
        printf("[lst] GATE builder dyn md5=%s first32:", md);
        for (unsigned i = 0; i < 32; i++) printf(" %02x", dyn_b[i]);
        printf("\n");
        printf("[lst] GATE builder sta md5=%s first32:", mdp);
        for (unsigned i = 0; i < 32; i++) printf(" %02x", sta_b[i]);
        printf("\n");
        printf("[lst] GATE builder md5==control: dyn=%s sta=%s; bytes==GOLDEN: dyn=%s sta=%s %s\n",
               gd ? "PASS" : "FAIL", gs ? "PASS" : "FAIL", bd ? "PASS" : "FAIL", bs ? "PASS" : "FAIL",
               (gd && gs && bd && bs) ? "PASS" : "FAIL");
        ok &= gd && gs && bd && bs;

        const bool img = memcmp(image + DYN_OFF, GOLDEN_DYN, 256) == 0 &&
                         memcmp(image + STA_OFF, GOLDEN_STA, 256) == 0;
        printf("[lst] GATE anchored image patched pair == GOLDEN == builder: %s\n",
               img ? "PASS" : "FAIL");
        ok &= img;

        if (!ok) {
            printf("[rpy] STOP: pre-card gate FAILED -- no submit made\n");
            scal_destroy(s); hlthunk_close(g_fd); return 7;
        }
        printf("[lst] GATE all invariants PASS%s\n",
               gate_only ? " -- gate-only, no submit" : " -- proceeding to publish");
        fflush(stdout);
        if (gate_only) {
            scal_destroy(s); hlthunk_close(g_fd); return 0;
        }
    }

    /* ---- publish the arm into the two 256-B slots ---- */
    {
        if (is_builder) {
            memcpy(image + DYN_OFF, dyn_b, ECB_LIST_2CHUNK_SIZE);
            memcpy(image + STA_OFF, sta_b, ECB_LIST_2CHUNK_SIZE);
            printf("[rpy] published lists = BUILDER (256-B two-chunk pair, builder-emitted)\n");
            if (memcmp(image + DYN_OFF, dyn_b, ECB_LIST_2CHUNK_SIZE) != 0 ||
                memcmp(image + STA_OFF, sta_b, ECB_LIST_2CHUNK_SIZE) != 0) {
                printf("[rpy] STOP: overwrite did not take (no submit made)\n");
                scal_destroy(s); hlthunk_close(g_fd); return 7;
            }
        } else {
            printf("[rpy] published lists = VENDOR (h289 post-patch image; bytes == builder)\n");
        }
        printf("[lst] published dynamic first32:");
        for (unsigned i = 0; i < 32; i++) printf(" %02x", image[DYN_OFF + i]);
        printf("\n[lst] published static  first32:");
        for (unsigned i = 0; i < 32; i++) printf(" %02x", image[STA_OFF + i]);
        printf("\n");
        fflush(stdout);
    }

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
    append_launch(P, &off, calign, bir.device_address + 0x8000, bir.core_address,
                  cgi.index_in_scheduler);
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
    if (w == 0) target += 1;  /* Item 2's loop waits target+1 per re-dispatch */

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

    /* ---- Item 2: price the MME GEMM (dense fp16, the same h289 CB). ---- */
    {
        int reps = 20;
        const char *re = getenv("GAUDI_RPY_REPS");
        if (re != NULL && re[0] != '\0') { int v = atoi(re); if (v > 0) reps = v; }
        double dt[128];
        int nok = 0, nfail = 0;
        /* rep 0 is the Item 1 submit timed above; time reps 1..reps-1 here. */
        for (int r = 1; r < reps && r < 128; r++) {
            const unsigned before = off;
            append_launch(P, &off, calign, bir.device_address + 0x8000, bir.core_address,
                          cgi.index_in_scheduler);
            if (off > CCB_SIZE) {
                printf("[rpy] rep %d: ring full (off=%u > %u) -- stopping reps\n", r, off, CCB_SIZE);
                off = before;
                break;
            }
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            int src = scal_stream_submit(st, off, si.submission_alignment);
            int tgt = target + 1;
            int wr = (src == 0) ? scal_completion_group_wait(cg, tgt, 5000000) : -99;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            const double d_ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 +
                                (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
            if (src == 0 && wr == 0) {
                target = tgt;
                if (nok < 128) dt[nok++] = d_ms;
            } else {
                printf("[rpy] rep %d NOT retired: submit=%d wait=%d\n", r, src, wr);
                nfail++;
                break;
            }
        }
        if (nok > 0) {
            double s[128];
            for (int i = 0; i < nok; i++) s[i] = dt[i];
            for (int i = 0; i < nok; i++)
                for (int j = i + 1; j < nok; j++)
                    if (s[j] < s[i]) { double t = s[i]; s[i] = s[j]; s[j] = t; }
            const double med = (nok % 2) ? s[nok / 2] : 0.5 * (s[nok / 2 - 1] + s[nok / 2]);
            double wall = 0.0;
            for (int i = 0; i < nok; i++) wall += dt[i];
            const double flops = 2.0 * 512.0 * 256.0 * 256.0; /* 67.108864 MFLOP */
            const double tf = flops / ((med * 1e-3) * 1e12);
            printf("[rpy] MME timing: reps_requested=%d reps_timed=%d fail=%d median=%.4f ms "
                   "wall=%.4f ms mean=%.4f ms TFLOPS=%.4f (2*512*256*256/median)\n",
                   reps, nok, nfail, med, wall, wall / (double)nok, tf);
            printf("[rpy] MME shape: dimK 256 x dimC 256 x dimW 512, dense fp16 in/out, "
                   "C 131072 f16; TPC same-shape baseline: not measured\n");
        } else {
            printf("[rpy] MME timing: no timed reps retired (reps_requested=%d)\n", reps);
        }
        fflush(stdout);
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
