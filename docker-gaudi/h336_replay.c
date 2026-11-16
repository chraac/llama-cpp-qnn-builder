/* h336 -- h333's WORKING card replay with a LIST-SHELL seam. Everything else
 * is h333 byte-for-byte: same program, same recipe base (region+0x8000), same
 * 768-B CB, same dispatch fields, same PDMA sequence, same operands.
 *
 * Env seam: GAUDI_RPY_LISTS=vendor|ours|yield0|scq0 (default vendor).
 *   vendor -- publish the captured h289 pair with the static descriptor
 *             patched to {cmd 5, cpu 0xFE, size 768, idx 0, offset 0x820};
 *             h333's control arm.
 *   ours   -- publish the backend's built 128-B pair (yield=1, switch_cq=0),
 *             zeroing the rest of each 256-B slot; h333's failing arm.
 *   yield0 -- the same built pair with bit 4 of both LIST_SIZE words cleared
 *             (0x00008030 -> 0x00008020). Exactly 2 bytes vs `ours`.
 *   scq0   -- the vendor PUBLISHED 256-B pair with ONLY the switch_cq bit
 *             cleared on the two trailing NOP words (dynamic dword1, static
 *             dword3: 0x00000101 -> 0x00000001). Exactly 2 bytes vs the
 *             working control.
 *   geom256 -- NOT a submit arm. h333's control already publishes the captured
 *             256-B vendor shell carrying our descriptor, so the briefed
 *             "vendor shell with our descriptor" candidate is byte-identical to
 *             the control. The gate prints that equality and the mode refuses
 *             to submit.
 *
 * GAUDI_RPY_GATE_ONLY=1 prints the pre-card byte gate and exits before the
 * first submit (the device is opened; no PDMA or launch is made).
 *
 * The 128-B `ours` lists below are a C transcription of
 *   ggml/src/ggml-gaudi/gaudi-ecb-list.cpp  (build_*_ecb_list)
 *   vendor/scal/gaudi2_stream_pkts.h        (ecb_* field helpers)
 * GOLDEN_* are what the real C++ builder emitted on the card host (g++,
 * mk_lists.cpp linked against gaudi-ecb-list.cpp/opcode=5); the replay asserts
 * byte-identity before anything touches the device. `yield0` is the same
 * transcription with yield=false, so the arm is a builder output, not a patch.
 *
 * h289 provenance: legacy MME GEMM descriptor (256x256x512, fp16, A=3.0 B=2.0
 * -> C=1536.0) carried through the hand-built ECB dispatch (engine_group 0).
 *
 * argv[1] bus id (default 0000:01:00.0)
 * argv[2] image (default /tmp/h336probe/h336_base.bin; h289_base.bin copy)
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

/* ECB list geometry (ggml-gaudi ecb namespace) */
#define ECB_CHUNK_SIZE 0x80u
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

static void put_pad_nop(uint8_t * p, uint32_t offset, uint32_t chunk_end)
{
    const uint32_t remaining = chunk_end - offset;
    const uint32_t pad_dwords = (remaining - 4) / 4;
    put_u32(p, offset, ecb_nop_word(pad_dwords, false, 0, false));
}

static uint32_t h333_build_dynamic(uint8_t * out, bool yield)
{
    memset(out, 0, ECB_CHUNK_SIZE);
    put_u32(out, 0, ecb_list_size_word(ECB_CHUNK_SIZE, true, yield));
    put_pad_nop(out, 4, ECB_CHUNK_SIZE);
    return ECB_CHUNK_SIZE;
}

static uint32_t h333_build_static(uint8_t * out, bool yield)
{
    memset(out, 0, ECB_CHUNK_SIZE);
    put_u32(out, 0, ecb_list_size_word(ECB_CHUNK_SIZE, true, yield));
    /* {size 768, addr_index 0, addr_offset 0x820, cpu_index CPU_ID_ALL},
     * opcode 5 (h327 zero-nibble overwrite; default is 4) */
    uint32_t w0 = ecb_static_desc_word0(CPU_ID_ALL, CB_LEN, 0, false);
    w0 = (w0 & ~0xFu) | (5u & 0xFu);
    put_u32(out, 4, w0);
    put_u32(out, 8, CB_AOFF);
    put_pad_nop(out, 12, ECB_CHUNK_SIZE);
    return ECB_CHUNK_SIZE;
}

/* What the real C++ builder (gaudi-ecb-list.cpp, opcode=5) emitted on the
 * card host: md5 dyn ffe7ddfa1b928a70f6d581dcfdb13b85,
 * md5 sta 3c18fb61c4dc08a386c1982ce9c0f90c. */
static const uint8_t GOLDEN_DYN[ECB_CHUNK_SIZE] = {
    0x30, 0x80, 0x00, 0x00, 0x01, 0x3c, 0x00, 0x00,
};
static const uint8_t GOLDEN_STA[ECB_CHUNK_SIZE] = {
    0x30, 0x80, 0x00, 0x00, 0x05, 0xfe, 0x00, 0x03, 0x20, 0x08, 0x00, 0x00, 0x01, 0x38, 0x00, 0x00,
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

int main(int argc, char **argv)
{
    const char *busid = (argc > 1) ? argv[1] : "0000:01:00.0";
    const char *img = (argc > 2) ? argv[2] : "/tmp/h336probe/h336_base.bin";
    const char *mode = getenv("GAUDI_RPY_LISTS");
    if (mode == NULL || mode[0] == '\0') mode = "vendor";
    const bool is_vendor  = (strcmp(mode, "vendor")  == 0);
    const bool is_ours    = (strcmp(mode, "ours")    == 0);
    const bool is_yield0  = (strcmp(mode, "yield0")  == 0);
    const bool is_scq0    = (strcmp(mode, "scq0")    == 0);
    const bool is_geom256 = (strcmp(mode, "geom256") == 0);
    if (!is_vendor && !is_ours && !is_yield0 && !is_scq0 && !is_geom256) {
        printf("[rpy] STOP: GAUDI_RPY_LISTS=%s is not vendor|ours|yield0|scq0|geom256"
               " (no submit made)\n", mode);
        return 1;
    }
    const bool use_ours = is_ours || is_yield0;
    const char *gate_env = getenv("GAUDI_RPY_GATE_ONLY");
    const bool gate_only = (gate_env != NULL && strcmp(gate_env, "1") == 0);
    if (gate_only) printf("[rpy] GAUDI_RPY_GATE_ONLY=1: gate only, no submit\n");

    /* build our 128-B pair card-free and assert identity with the real
     * backend builder's output before anything touches the device */
    uint8_t dyn_ours[ECB_CHUNK_SIZE], sta_ours[ECB_CHUNK_SIZE];
    uint8_t dyn_y0[ECB_CHUNK_SIZE], sta_y0[ECB_CHUNK_SIZE];
    h333_build_dynamic(dyn_ours, true);
    h333_build_static(sta_ours, true);
    h333_build_dynamic(dyn_y0, false);
    h333_build_static(sta_y0, false);
    {
        char md_d[33], md_s[33], md_yd[33], md_ys[33];
        md5_hex(dyn_ours, sizeof(dyn_ours), md_d);
        md5_hex(sta_ours, sizeof(sta_ours), md_s);
        md5_hex(dyn_y0, sizeof(dyn_y0), md_yd);
        md5_hex(sta_y0, sizeof(sta_y0), md_ys);
        printf("[lst] lists mode=%s\n", mode);
        print_hex("ours dynamic", dyn_ours, sizeof(dyn_ours));
        print_hex("ours static", sta_ours, sizeof(sta_ours));
        printf("[lst] ours dynamic  md5=%s\n", md_d);
        printf("[lst] ours static   md5=%s\n", md_s);
        if (memcmp(dyn_ours, GOLDEN_DYN, sizeof(GOLDEN_DYN)) != 0 ||
            memcmp(sta_ours, GOLDEN_STA, sizeof(GOLDEN_STA)) != 0) {
            printf("[rpy] STOP: C transcription != real backend builder (no submit made)\n");
            return 1;
        }
        printf("[lst] C transcription == gaudi-ecb-list.cpp golden bytes: MATCH\n");
        /* the yield0 arm is the same transcription with yield=false; prove the
         * builder itself emits it and that it is ours with only bit 4 cleared */
        {
            const unsigned d = byte_diff(dyn_ours, dyn_y0, ECB_CHUNK_SIZE) +
                               byte_diff(sta_ours, sta_y0, ECB_CHUNK_SIZE);
            const bool bit = ((dyn_ours[0] ^ dyn_y0[0]) == 0x10u) &&
                             ((sta_ours[0] ^ sta_y0[0]) == 0x10u) &&
                             (byte_diff(dyn_ours + 1, dyn_y0 + 1, ECB_CHUNK_SIZE - 1) == 0) &&
                             (byte_diff(sta_ours + 1, sta_y0 + 1, ECB_CHUNK_SIZE - 1) == 0);
            printf("[lst] yield0 (builder, yield=false) dynamic md5=%s static md5=%s\n", md_yd, md_ys);
            print_hex("yield0 dynamic", dyn_y0, sizeof(dyn_y0));
            print_hex("yield0 static", sta_y0, sizeof(sta_y0));
            printf("[lst] yield0 vs ours: diff=%u bit4-only=%s %s\n", d, bit ? "YES" : "NO",
                   (d == 2 && bit) ? "PASS" : "FAIL");
            if (d != 2 || !bit) {
                printf("[rpy] STOP: yield0 is not exactly the two LIST_SIZE yield bits"
                       " (no submit made)\n");
                return 1;
            }
        }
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

    /* ---- verify the static descriptor before patching it ---- */
    {
        uint32_t sd, so;
        memcpy(&sd, image + STA_OFF + 4, 4);
        memcpy(&so, image + STA_OFF + 8, 4);
        unsigned scmd = sd & 0xf, cpu = (sd >> 8) & 0xff, sz = (sd >> 16) & 0x1fff,
                 idx = sd >> 29;
        printf("[rpy] captured static desc (source image): cmd=%u cpu=%u size=%u idx=%u offset=0x%x\n",
               scmd, cpu, sz, idx, so);
        if (!use_ours) {
            /* h289 verbatim */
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
        } else {
            /* ours publishes its own built list: check that descriptor, not the
             * captured source shape. */
            uint32_t osd, oso;
            memcpy(&osd, sta_ours + 4, 4);
            memcpy(&oso, sta_ours + 8, 4);
            unsigned ocmd = osd & 0xf, ocpu = (osd >> 8) & 0xff, osz = (osd >> 16) & 0x1fff,
                     oidx = osd >> 29;
            printf("[rpy] ours static desc (to publish): cmd=%u cpu=%u size=%u idx=%u offset=0x%x\n",
                   ocmd, ocpu, osz, oidx, oso);
            if (ocmd != 5 || ocpu != CPU_ID_ALL || osz != CB_LEN || oidx != 0 || oso != CB_AOFF) {
                printf("[rpy] STOP: our built descriptor shape is wrong (no submit made)\n");
                return 5;
            }
            printf("[rpy] (ours) source-image captured shape is not used; the list below replaces it\n");
        }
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
    memset(P, 0, 32768);
    unsigned off = 0;
    int target = 0, nr = 0;

    /* ================= PRE-CARD GATE (no submit made yet) ==================
     * Every candidate's md5, first 32 bytes and diff vs `ours`. Invariants
     * proved here, before the first PDMA chunk:
     *   the captured vendor shell == the dwords h333 logged (re-derived);
     *   yield0 differs from ours in exactly 2 bytes, both the yield bit;
     *   scq0 differs from the vendor published pair in exactly 2 bytes, both
     *     the switch_cq bit;
     *   geom256 (vendor shell + our descriptor) == the control's published
     *     pair -- which is why it is NOT a submit arm.
     * A failed invariant returns below without submitting anything. */
    uint8_t pub_dyn[256], pub_sta[256], scq_dyn[256], scq_sta[256];
    {
        static const uint32_t vd[] = { 0x00010020u, 0x00000101u, 0x00007a01u };
        static const uint32_t vs[] = { 0x00010020u, 0x0080fe05u, 0x00000020u,
                                       0x00000101u, 0x00007601u };
        uint8_t ours_dyn[256], ours_sta[256], y0_dyn[256], y0_sta[256];
        uint8_t geom_dyn[256], geom_sta[256];
        char m[33];
        unsigned idx[16];
        bool ok = true;

        memset(ours_dyn, 0, sizeof(ours_dyn));
        memset(ours_sta, 0, sizeof(ours_sta));
        memset(y0_dyn, 0, sizeof(y0_dyn));
        memset(y0_sta, 0, sizeof(y0_sta));
        memcpy(ours_dyn, dyn_ours, ECB_CHUNK_SIZE);
        memcpy(ours_sta, sta_ours, ECB_CHUNK_SIZE);
        memcpy(y0_dyn, dyn_y0, ECB_CHUNK_SIZE);
        memcpy(y0_sta, sta_y0, ECB_CHUNK_SIZE);

        /* 1. the captured shell is the one h333 logged (re-derived, not trusted) */
        {
            bool shell = true;
            for (unsigned i = 0; i < 3; i++) {
                uint32_t w; memcpy(&w, src_dyn + 4 * i, 4);
                if (w != vd[i]) shell = false;
            }
            for (unsigned i = 0; i < 5; i++) {
                uint32_t w; memcpy(&w, src_sta + 4 * i, 4);
                if (w != vs[i]) shell = false;
            }
            md5_hex(src_dyn, 256, m);
            printf("[lst] GATE src vendor dyn md5=%s first32:", m);
            for (unsigned i = 0; i < 32; i++) printf(" %02x", src_dyn[i]);
            printf("\n");
            md5_hex(src_sta, 256, m);
            printf("[lst] GATE src vendor sta md5=%s first32:", m);
            for (unsigned i = 0; i < 32; i++) printf(" %02x", src_sta[i]);
            printf("\n");
            printf("[lst] GATE src vendor shell == h333 log dwords: %s\n",
                   shell ? "PASS" : "FAIL");
            ok &= shell;
        }

        /* 2. the vendor-published pair = captured shell + our descriptor patch
         *    (the exact h333 control publication) */
        memcpy(pub_dyn, src_dyn, 256);
        memcpy(pub_sta, src_sta, 256);
        put_u32(pub_sta, 4, 0x0300fe05u);  /* cmd 5, cpu 0xFE, size 768, idx 0 */
        put_u32(pub_sta, 8, CB_AOFF);      /* offset 0x820 */

        /* 3. the briefed geom256 candidate: same shell + our descriptor words */
        memcpy(geom_dyn, src_dyn, 256);
        memcpy(geom_sta, src_sta, 256);
        put_u32(geom_sta, 4, 0x0300fe05u);
        put_u32(geom_sta, 8, CB_AOFF);

        /* 4. scq0: the vendor PUBLISHED pair, switch_cq cleared on the two
         *    trailing NOP words only */
        memcpy(scq_dyn, pub_dyn, 256);
        memcpy(scq_sta, pub_sta, 256);
        {
            uint32_t wd, ws;
            memcpy(&wd, scq_dyn + 4, 4);
            memcpy(&ws, scq_sta + 12, 4);
            const bool pre = (wd == 0x00000101u && ws == 0x00000101u);
            printf("[lst] GATE scq0 pre-toggle NOP words: dyn[4]=0x%08x sta[12]=0x%08x %s\n",
                   wd, ws, pre ? "PASS" : "FAIL");
            ok &= pre;
            put_u32(scq_dyn, 4, wd & ~0x00000100u);
            put_u32(scq_sta, 12, ws & ~0x00000100u);
        }

        /* 5. the table: md5, first 32, diff vs ours (256-B slab: the ours arm
         *    publishes its 128-B list + 128 zero bytes) */
        {
            const struct { const char *name; const uint8_t *dyn, *sta; } arms[] = {
                { "vendor",  pub_dyn,  pub_sta  },
                { "ours",    ours_dyn, ours_sta },
                { "yield0",  y0_dyn,   y0_sta   },
                { "scq0",    scq_dyn,  scq_sta  },
                { "geom256", geom_dyn, geom_sta },
            };
            for (unsigned a = 0; a < sizeof(arms) / sizeof(arms[0]); a++) {
                /* primary md5 = the arm's published length (128 for ours/yield0,
                 * 256 otherwise); md5_256 = the zero-padded slab the diff uses */
                const unsigned alen = (strcmp(arms[a].name, "ours") == 0 ||
                                       strcmp(arms[a].name, "yield0") == 0)
                                          ? ECB_CHUNK_SIZE : 256u;
                md5_hex(arms[a].dyn, alen, m);
                printf("[lst] GATE %-7s dyn md5=%s", arms[a].name, m);
                md5_hex(arms[a].dyn, 256, m);
                printf(" md5_256=%s diff_vs_ours=%u first32:", m,
                       byte_diff(arms[a].dyn, ours_dyn, 256));
                for (unsigned i = 0; i < 32; i++) printf(" %02x", arms[a].dyn[i]);
                printf("\n");
                md5_hex(arms[a].sta, alen, m);
                printf("[lst] GATE %-7s sta md5=%s", arms[a].name, m);
                md5_hex(arms[a].sta, 256, m);
                printf(" md5_256=%s diff_vs_ours=%u first32:", m,
                       byte_diff(arms[a].sta, ours_sta, 256));
                for (unsigned i = 0; i < 32; i++) printf(" %02x", arms[a].sta[i]);
                printf("\n");
            }
            printf("[lst] GATE vendor-vs-ours 128-B: dynamic=%u static=%u\n",
                   byte_diff(pub_dyn, dyn_ours, ECB_CHUNK_SIZE),
                   byte_diff(pub_sta, sta_ours, ECB_CHUNK_SIZE));
        }

        /* 6. yield0: exactly the two yield bits, nothing else */
        {
            const unsigned d = byte_diff(y0_dyn, ours_dyn, 256) +
                               byte_diff(y0_sta, ours_sta, 256);
            const bool bit = ((y0_dyn[0] ^ ours_dyn[0]) == 0x10u) &&
                             ((y0_sta[0] ^ ours_sta[0]) == 0x10u) &&
                             (byte_diff(y0_dyn + 1, ours_dyn + 1, 255) == 0) &&
                             (byte_diff(y0_sta + 1, ours_sta + 1, 255) == 0);
            printf("[lst] GATE yield0 vs ours: diff=%u bit4-only=%s %s\n", d,
                   bit ? "YES" : "NO", (d == 2 && bit) ? "PASS" : "FAIL");
            ok &= (d == 2 && bit);
        }

        /* 7. scq0: exactly the two switch_cq bits vs the working control */
        {
            unsigned d = diff_indices(scq_dyn, pub_dyn, 256, idx, 16);
            printf("[lst] GATE scq0 vs vendor-published dynamic: diff=%u", d);
            for (unsigned i = 0; i < d && i < 16; i++)
                printf(" [%u]0x%02x->0x%02x", idx[i], pub_dyn[idx[i]], scq_dyn[idx[i]]);
            const bool bd = (d == 1 && idx[0] == 5 &&
                             pub_dyn[5] == 0x01u && scq_dyn[5] == 0x00u);
            printf(" %s\n", bd ? "PASS" : "FAIL");
            ok &= bd;
            d = diff_indices(scq_sta, pub_sta, 256, idx, 16);
            printf("[lst] GATE scq0 vs vendor-published static: diff=%u", d);
            for (unsigned i = 0; i < d && i < 16; i++)
                printf(" [%u]0x%02x->0x%02x", idx[i], pub_sta[idx[i]], scq_sta[idx[i]]);
            const bool bs = (d == 1 && idx[0] == 13 &&
                             pub_sta[13] == 0x01u && scq_sta[13] == 0x00u);
            printf(" %s\n", bs ? "PASS" : "FAIL");
            ok &= bs;
        }

        /* 8. geom256: equals the control (so it is not a variable); vs the
         *    captured shell it changes only the descriptor words */
        {
            unsigned dd = diff_indices(geom_dyn, pub_dyn, 256, idx, 16);
            const bool dyn_eq = (dd == 0);
            unsigned ds = diff_indices(geom_sta, pub_sta, 256, idx, 16);
            const bool sta_eq = (ds == 0);
            printf("[lst] GATE geom256 vs control published: dyn diff=%u sta diff=%u %s"
                   " (equals the control -- NOT a submit arm)\n",
                   dd, ds, (dyn_eq && sta_eq) ? "PASS" : "FAIL");
            ok &= dyn_eq && sta_eq;

            dd = diff_indices(geom_dyn, src_dyn, 256, idx, 16);
            printf("[lst] GATE geom256 vs captured vendor shell: dynamic diff=%u %s\n",
                   dd, dd == 0 ? "PASS" : "FAIL");
            ok &= (dd == 0);
            ds = diff_indices(geom_sta, src_sta, 256, idx, 16);
            bool inside = (ds == 3);
            printf("[lst] GATE geom256 vs captured vendor shell: static diff=%u indices", ds);
            for (unsigned i = 0; i < ds && i < 16; i++) {
                printf(" %u", idx[i]);
                if (idx[i] < 4 || idx[i] >= 12) inside = false;
            }
            printf(" desc-words-only=%s trailing-NOP[12,20)-unchanged=%s %s\n",
                   inside ? "YES" : "NO",
                   diff_indices(geom_sta + 12, src_sta + 12, 8, NULL, 0) == 0 ? "YES" : "NO",
                   inside ? "PASS" : "FAIL");
            ok &= inside;
        }

        if (!ok) {
            printf("[rpy] STOP: pre-card gate FAILED -- no submit made\n");
            scal_destroy(s); hlthunk_close(g_fd); return 7;
        }
        printf("[lst] GATE all invariants PASS%s\n",
               gate_only ? " -- gate-only, no submit" : " -- proceeding to publish");
        if (gate_only) {
            scal_destroy(s); hlthunk_close(g_fd); return 0;
        }
        if (is_geom256) {
            printf("[rpy] STOP: geom256 is byte-identical to the vendor control's"
                   " published pair; spending a submit on it would re-prove the"
                   " control (no submit made)\n");
            scal_destroy(s); hlthunk_close(g_fd); return 7;
        }
    }

    /* ---- publish the selected arm into the two 256-B slots ---- */
    {
        if (use_ours) {
            memset(image + DYN_OFF, 0, 256);
            memset(image + STA_OFF, 0, 256);
            memcpy(image + DYN_OFF, is_yield0 ? dyn_y0 : dyn_ours, ECB_CHUNK_SIZE);
            memcpy(image + STA_OFF, is_yield0 ? sta_y0 : sta_ours, ECB_CHUNK_SIZE);
            printf("[rpy] published lists = %s\n", is_yield0 ?
                   "YIELD0 (128-B pair, yield bit cleared, rest of each slot zero)" :
                   "OURS (128-B pair, remaining 128 B of each slot zeroed)");
            if (memcmp(image + DYN_OFF, is_yield0 ? dyn_y0 : dyn_ours, ECB_CHUNK_SIZE) != 0 ||
                memcmp(image + STA_OFF, is_yield0 ? sta_y0 : sta_ours, ECB_CHUNK_SIZE) != 0) {
                printf("[rpy] STOP: overwrite did not take (no submit made)\n");
                scal_destroy(s); hlthunk_close(g_fd); return 7;
            }
        } else if (is_scq0) {
            memcpy(image + DYN_OFF, scq_dyn, 256);
            memcpy(image + STA_OFF, scq_sta, 256);
            printf("[rpy] published lists = SCQ0 (vendor 256-B pair, switch_cq"
                   " cleared on both trailing NOPs)\n");
            if (memcmp(image + DYN_OFF, scq_dyn, 256) != 0 ||
                memcmp(image + STA_OFF, scq_sta, 256) != 0) {
                printf("[rpy] STOP: overwrite did not take (no submit made)\n");
                scal_destroy(s); hlthunk_close(g_fd); return 7;
            }
        } else {
            printf("[rpy] published lists = VENDOR (h289 post-patch image)\n");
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
        put_u32(P, off, 0x00000025u); off += 8;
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
        put_u32(P, off, 0x00000001u); off += 4;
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
        put_u32(P, off, 0x00000004u); off += 4;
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
