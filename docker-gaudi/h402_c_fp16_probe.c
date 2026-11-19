/* h383 -- CAMPAIGN B RUN: a HOST-GENERATED MME descriptor on a real MUL_MAT
 * tile, checked against an f64 CPU reference.
 *
 * The variable vs h289/h340 is the DESCRIPTOR: `mme_build_mul_desc_shape()`
 * generalizes the proven `mme_build_mul_desc` (gaudi-bringup.cpp:14835-14973)
 * over (dimK, dimW, dimC) and splits dataTypeIn / dataTypeOut. Everything else
 * (the 768-B CB, the anchored h284 image, the ECB dispatch program, the PDMA
 * carrier) is h289's, byte for byte.
 *
 * PRE-CARD GATE (zero submits, runs before the device is opened):
 *   the generator at (dimK,dimW,dimC) = (256,512,256), dt 8/8, fixed sentinel
 *   VAs must reproduce `h289_build_mul_desc` BYTE-IDENTICALLY (728 B) and the
 *   resulting CB must hash to the pinned h289 md5
 *   6e550409f220be04582c20502a57a6ba. A drift stops the run with the first
 *   differing dword printed -- no submit is made.
 *
 * SHAPES (env GAUDI_RPY_SHAPE=a|b; one dispatch per invocation):
 *   a = T1  256 x 32 x 256   (dimK x dimW x dimC) -- the h382 first shape
 *   b = T2  256 x 32 x 128   -- a different k (contraction), same map
 *
 * OPERANDS are tile-local and contiguous (h382 §4.2), laid out exactly as the
 * descriptor's tensor records claim (h382 §0.1: m<->dimK, n<->dimW,
 * k<->dimC, no transpose):
 *   A[n][k]  n=dimW, k=dimC, k contiguous   (dimW*dimC fp16)
 *   B[k][m]  k=dimC, m=dimK, m contiguous   (dimC*dimK fp16)
 *   C[n][m]  n=dimW, m=dimK, m contiguous   (dimW*dimK fp32 -- dataTypeOut)
 * A and B are random fp16; the reference is an f64 GEMM over the SAME staged
 * fp16 bytes, so fp16's own 2^-11 representation error is excluded.
 *
 * NUMERIC BAR (h382 §3, G2): max relative error <= 1e-5 (denominator floored
 * at 1e-6*max|ref|) AND NMSE <= 5e-4 over the tile; the C sentinel past the
 * tile must be untouched (the store bound is spatialSizeMinus1Cout, not
 * validElements). Falsifiers, pre-registered:
 *   (i)   the tile stores exactly dimW*dimK outputs, sentinel intact -> the
 *         partial spatial extent is legal and the map holds;
 *   (ii)  the proven 131072-element pattern or garbage past the tile -> the
 *         store bound is not spatialSizeMinus1Cout;
 *   (iii) the tile exact but max_rel > 1e-5 -> the MME accumulator is
 *         narrower than f32 (move the bar with a measurement, not an
 *         assumption).
 *
 * h381 fact: the MME may EXECUTE while the host wait never returns. A wait
 * rc=-2 is reported but is NOT a data failure here: C is read and checked
 * after the wait either way.
 *
 * argv[1] bus id (default 0000:01:00.0)
 * argv[2] image (default /tmp/h383probe/h383_base.bin; h340_base.bin copy)
 *
 * -DH383_SELFTEST builds only the gate (no scal/hlthunk, no device).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

#ifndef H383_SELFTEST
#include <stddef.h>
#include <unistd.h>
#include <time.h>
#include "scal.h"
#include "habanalabs/hlthunk.h"
#include "habanalabs/drm/habanalabs_accel.h"
#include "gaudi2_arc_sched_packets.h"
#endif
#include "h289_desc.h"

/* ------------------------------------------------------------------ */
/* the shape generator                                                 */
/* ------------------------------------------------------------------ */

/* Gaudi2::Mme::MmeTensorDesc as gaudi-bringup.cpp lays it out (88 B). */
struct mme_tensor {
    uint32_t valid[5];
    int32_t  loop[5];
    int32_t  roi[4];
    uint32_t spatial[4];
    int32_t  start[4];
};

static void put32_(uint32_t *d, unsigned byte_off, uint32_t v)
{
    memcpy((uint8_t *)d + byte_off, &v, 4);
}
static void put64_(uint32_t *d, unsigned byte_off, uint64_t v)
{
    memcpy((uint8_t *)d + byte_off, &v, 8);
}
static void put_tensor(uint32_t *d, unsigned byte_off, const struct mme_tensor *t)
{
    memcpy((uint8_t *)d + byte_off, t, sizeof(*t));
}

/* Sibling of mme_build_mul_desc (gaudi-bringup.cpp:14835-14973), generalized
 * over the tile's M/N/K and with the two dtype fields independent
 * (mme.h:115-116; h382 §2: fp16 in + fp32 out or the 1e-5 bar is
 * unmeasurable). Every constant is the proven one; the shape enters exactly
 * where h382 §0.2 says it does:
 *   dimK -> B's records, C's records, the AGU m fractions, COut1's offset
 *   dimW -> A's and C's second-dimension extents, the two spatial step counts
 *   dimC -> A's records, B's second-dimension extent, the AGU k fractions,
 *           spatialSizeMinus1B
 * Rounding rule for the AGU fractions: dimK/4 etc. are integer divisions, as
 * the C++ is (the proven shape has dimK = 256). */
static uint32_t g_aport = 8u;      /* h556: A record stride in units of dimC */
static uint32_t g_aspat_full = 0u;   /* h556: 0 = golden dimW/8-1, 1 = dimW-1 */

/* h556: A-port base-offset multiplier, in units of dimC. 2 = the h289 golden. */
static uint32_t g_aoff_mult = 2u;

/* h556: two-engine carriage. g_eng2 publishes a second 256-B static chunk at
 * STA_OFF+0x100 (one STATIC_DESC_V2 tagged cpu_index 1) pointing at a second CB
 * at CB_AOFF+0x400, and dispatches with static_ecb_list_eng_offset = 1. */
static uint32_t g_eng2 = 0u;

/* Load 182 "dNNN xxxxxxxx" words; returns 1 if any were read. */
static int h556_load_desc_file(const char *path, uint32_t *d)
{
    FILE *fp = fopen(path, "r");
    char line[256];
    int loaded = 0;
    if (fp == NULL) return 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        unsigned i, v;
        if (sscanf(line, "d%u %x", &i, &v) == 2 && i < H289_DESC_DW) {
            d[i] = v;
            loaded = 1;
        }
    }
    fclose(fp);
    return loaded;
}

static void mme_build_mul_desc_shape(uint32_t *d, uint64_t a_va, uint64_t b_va,
                                     uint64_t c_va, uint32_t sob_addr,
                                     uint32_t dt_in, uint32_t dt_out,
                                     uint32_t dimK, uint32_t dimW, uint32_t dimC)
{
    struct mme_tensor ta, tb, tc;
    unsigned i;

    memset(d, 0, H289_DESC_DW * 4u);

    /* base addresses; COut1 = +2*dimK elements (odd spatial rows) */
    put64_(d, 0x000, c_va + 2ull * dimK);
    put64_(d, 0x008, c_va);
    put64_(d, 0x010, a_va);
    put64_(d, 0x018, b_va);

    /* brains / header / EU routing (constant) */
    put32_(d, 0x020, 0xC7C7C0C0u);
    put32_(d, 0x024, 0x0002C7C0u);
    /* header: dtype in bits 24-31, dtype out bits 28-31 -- SPLIT */
    put32_(d, 0x028, (dt_in << 24) | (dt_out << 28) | 0x00EC8815u);
    put32_(d, 0x02C, 0x08100005u);
    put32_(d, 0x030, 0x6F8D807Du);
    put32_(d, 0x034, 0x6B0FC07Du);

    /* tensor A: A[n][k], k contiguous (dimC), n = dimW */
    memset(&ta, 0, sizeof(ta));
    ta.valid[0] = dimC;
    ta.valid[1] = dimW * dimC;
    for (i = 2; i < 5; i++) ta.valid[i] = ta.valid[i - 1];
    ta.loop[0]    = 0;
    ta.loop[1]    = (int32_t)dimC;
    ta.loop[2]    = (int32_t)(dimC * dimW);
    ta.loop[3]    = ta.loop[2];
    ta.loop[4]    = 0;
    ta.roi[0]     = (int32_t)ta.valid[0];
    ta.roi[1]     = (int32_t)ta.valid[1];
    ta.roi[2]     = ta.roi[1];
    ta.roi[3]     = ta.roi[2];
    /* h556: the A record stride. 8 = the h289 golden (aPortsNr = 8); 1 = the
     * vendor generator's value for a small GEMM, where the port factor collapses. */
    ta.spatial[0] = g_aport * dimC;
    ta.spatial[1] = dimC * dimW;
    ta.spatial[2] = ta.spatial[1];
    ta.spatial[3] = ta.spatial[1];
    put_tensor(d, 0x038, &ta);

    /* tensor B: B[k][m], m contiguous (dimK), k = dimC */
    memset(&tb, 0, sizeof(tb));
    tb.valid[0] = dimK;
    tb.valid[1] = dimC * dimK;
    for (i = 2; i < 5; i++) tb.valid[i] = tb.valid[i - 1];
    tb.loop[0]    = (int32_t)dimK;
    tb.loop[1]    = 0;
    tb.loop[2]    = (int32_t)(dimC * dimK);
    tb.loop[3]    = tb.loop[2];
    tb.loop[4]    = tb.loop[2];
    tb.roi[0]     = (int32_t)dimK;
    tb.roi[1]     = (int32_t)(dimC * dimK);
    tb.roi[2]     = 1;
    tb.roi[3]     = 1;
    tb.spatial[0] = dimK;
    tb.spatial[1] = 1;
    tb.spatial[2] = 1;
    tb.spatial[3] = 1;
    put_tensor(d, 0x090, &tb);

    /* tensor COut: C[n][m], m contiguous (dimK), n = dimW */
    memset(&tc, 0, sizeof(tc));
    tc.valid[0] = dimK;
    tc.valid[1] = dimW * dimK;
    for (i = 2; i < 5; i++) tc.valid[i] = tc.valid[1];
    tc.loop[0] = (int32_t)dimK;
    tc.loop[1] = 0;
    tc.loop[2] = 0;
    tc.loop[3] = 0;
    tc.loop[4] = 0;
    for (i = 0; i < 4; i++) tc.roi[i] = (int32_t)tc.valid[i];
    tc.spatial[0] = 4u * dimK;          /* cSpatialPortsNr * dimK */
    tc.spatial[1] = dimK * dimW;
    tc.spatial[2] = tc.spatial[1];
    tc.spatial[3] = tc.spatial[1];
    put_tensor(d, 0x0E8, &tc);

    /* sync object (the vendor's only supported values) */
    put32_(d, 0x140, 0x1BF7Fu);
    put32_(d, 0x144, sob_addr);
    put32_(d, 0x148, 0x80000001u);
    put32_(d, 0x14C, 0u);
    put32_(d, 0x150, 0x80000001u);

    /* AGU input walk bases: (sb*2+core)*20, (r0, r1). A's r1 values are
     * fractions of dimC; B's r0 values are fractions of dimK. */
    put32_(d, 0x154u + (0u * 2u + 0u) * 20u, 0u);                    /* SB0 m: 0 */
    put32_(d, 0x154u + (0u * 2u + 0u) * 20u + 4u, 0u);
    put32_(d, 0x154u + (0u * 2u + 1u) * 20u, 0u);                    /* SB0 s: 2C */
    put32_(d, 0x154u + (0u * 2u + 1u) * 20u + 4u, g_aoff_mult * dimC);
    put32_(d, 0x154u + (4u * 2u + 0u) * 20u, 0u);                    /* SB4 m: 4C */
    put32_(d, 0x154u + (4u * 2u + 0u) * 20u + 4u, 2u * g_aoff_mult * dimC);
    put32_(d, 0x154u + (4u * 2u + 1u) * 20u, 0u);                    /* SB4 s: 6C */
    put32_(d, 0x154u + (4u * 2u + 1u) * 20u + 4u, 3u * g_aoff_mult * dimC);
    put32_(d, 0x154u + (2u * 2u + 0u) * 20u, 0u);                    /* SB2 m: 0 */
    put32_(d, 0x154u + (2u * 2u + 0u) * 20u + 4u, 0u);
    put32_(d, 0x154u + (3u * 2u + 0u) * 20u, dimK / 4u);             /* SB3 m: K/4 */
    put32_(d, 0x154u + (3u * 2u + 0u) * 20u + 4u, 0u);
    put32_(d, 0x154u + (2u * 2u + 1u) * 20u, 2u * dimK / 4u);        /* SB2 s: K/2 */
    put32_(d, 0x154u + (2u * 2u + 1u) * 20u + 4u, 0u);
    put32_(d, 0x154u + (3u * 2u + 1u) * 20u, 3u * dimK / 4u);        /* SB3 s: 3K/4 */
    put32_(d, 0x154u + (3u * 2u + 1u) * 20u + 4u, 0u);

    /* h556: A spatial extent. 0 = the h289 golden form (dimW/8 - 1), which the
     * hardware walks as 4 records per 8 output rows (each twice, half of A
     * skipped); 1 = dimW - 1, the vendor generator's value for a small GEMM. */
    put32_(d, 0x21C, g_aspat_full ? (dimW - 1u) : (dimW / 8u - 1u));
    put32_(d, 0x220, dimC - 1u);        /* spatialSizeMinus1B */

    /* AGU output walk bases: same 20-B stride; m fractions of dimK */
    put32_(d, 0x224u + (0u * 2u + 0u) * 20u, 0u);                    /* wb0 m */
    put32_(d, 0x224u + (0u * 2u + 0u) * 20u + 4u, 0u);
    put32_(d, 0x224u + (1u * 2u + 0u) * 20u, dimK / 2u);             /* wb1 m */
    put32_(d, 0x224u + (1u * 2u + 0u) * 20u + 4u, 0u);
    put32_(d, 0x224u + (0u * 2u + 1u) * 20u, 0u);                    /* wb0 s */
    put32_(d, 0x224u + (0u * 2u + 1u) * 20u + 4u, 2u * dimK);
    put32_(d, 0x224u + (1u * 2u + 1u) * 20u, dimK / 2u);             /* wb1 s */
    put32_(d, 0x224u + (1u * 2u + 1u) * 20u + 4u, 2u * dimK);

    put32_(d, 0x274, dimW / 4u - 1u);   /* spatialSizeMinus1Cout (4 C ports) */
    put32_(d, 0x278, 0u);               /* conv.kernelSizeMinus1 */
    put32_(d, 0x27C, 0x015A0151u);
    put32_(d, 0x280, 0x00050163u);
    put32_(d, 0x284, 0x0000016Du);
    put32_(d, 0x288, 0u);
    put32_(d, 0x294, 0x00040404u);
}

/* ------------------------------------------------------------------ */
/* md5 (transcribed from gaudi-ecb-list.h, as h340)                    */
/* ------------------------------------------------------------------ */
static uint32_t md5_rol(uint32_t x, uint32_t c) { return (x << c) | (x >> (32 - c)); }

static void md5_block(uint32_t st[4], const uint8_t *p)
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
    for (int i = 0; i < 16; i++)
        m[i] = (uint32_t)p[4 * i] | ((uint32_t)p[4 * i + 1] << 8) | ((uint32_t)p[4 * i + 2] << 16) |
               ((uint32_t)p[4 * i + 3] << 24);
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    for (int i = 0; i < 64; i++) {
        uint32_t f;
        int g;
        if (i < 16) { f = (b & c) | (~b & d); g = i; }
        else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) % 16; }
        else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) % 16; }
        else { f = c ^ (b | ~d); g = (7 * i) % 16; }
        const uint32_t tmp = d;
        d = c;
        c = b;
        b = b + md5_rol(a + f + k[i] + m[g], s[i]);
        a = tmp;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
}

static void md5_hex(const uint8_t *data, size_t n, char out[33])
{
    uint32_t st[4] = { 0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u };
    const size_t full = n / 64;
    for (size_t i = 0; i < full; i++) md5_block(st, data + i * 64);
    uint8_t tail[128] = {0};
    const size_t rem = n - full * 64;
    if (rem != 0) memcpy(tail, data + full * 64, rem);
    tail[rem] = 0x80;
    const size_t tlen = rem < 56 ? 64 : 128;
    const uint64_t bits = (uint64_t)n * 8;
    for (int i = 0; i < 8; i++) tail[tlen - 8 + i] = (uint8_t)(bits >> (8 * i));
    md5_block(st, tail);
    if (tlen == 128) md5_block(st, tail + 64);
    uint8_t digest[16];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) digest[4 * i + j] = (uint8_t)(st[i] >> (8 * j));
    for (int i = 0; i < 16; i++) snprintf(out + 2 * i, 3, "%02x", digest[i]);
}

/* ------------------------------------------------------------------ */
/* fp16 helpers + the f64 reference                                    */
/* ------------------------------------------------------------------ */
/* h556: the sentinel was fp16 -1.0, which is a legal GEMM result -- at 262,144
 * outputs a handful of rows land on it exactly and read back as "not stored".
 * Use a quiet NaN instead; the MME never produces one from finite operands. */
#define SENT32 0x7E007E00u   /* two fp16 quiet-NaN halves: the untouched-C sentinel */
#define SENT16 0x7E00u       /* one fp16 quiet NaN */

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

/* float -> fp16, round-to-nearest-even (only for staging our own operands) */
static uint16_t float_to_half(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t m = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0u));
    uint32_t m = man >> 13;
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) { m = 0; exp++; }
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

/* deterministic operand stream (xorshift64) */
static uint64_t g_rng;
static uint32_t rng32(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static uint16_t rand_half(void)   /* uniform [-1, 1) */{
    const int32_t v = (int32_t)(rng32() >> 8) - (1 << 23);
    return float_to_half((float)((double)v / 8388608.0));
}

/* ------------------------------------------------------------------ */
/* h556 -- numeric reference                                           */
/* ------------------------------------------------------------------ */
/* Until now C_VERDICT only asked "did every element get written".  That is the
 * right question for a store test and the wrong one for a contraction test: an
 * AGU that walks K wrongly still writes every element.  Compute the GEMM on the
 * host from the same operands and report NMSE + worst absolute error.
 *
 *   A[n][k], k contiguous   B[k][m], m contiguous   C[n][m], m contiguous
 *
 * Accumulation is fp32 on the host; the MME accumulates in its ACC file, so a
 * small difference is expected and only a large one is a failure.  NMSE is the
 * discriminator: 1e-6 leaves ~3.3 decimal digits of agreement. */
/* h556 -- layout-invariant numeric pattern.
 *
 * A[n][k] = f(k) for every n, B[k][m] = g(k) for every m  =>  C[n][m] = sum_k f(k)g(k)
 * for every (n,m).  Permuting A's rows, B's columns or the output rows/columns
 * cannot change that, so the check needs no knowledge of the operand map -- which
 * is exactly what is missing.  What it DOES test is the pairing: if A and B walk k
 * through different permutations, the sum comes out wrong.  And it tests depth:
 * the value is the sum of dimC terms, not of some shorter prefix. */
static float h556_f(uint32_t k) { return (float)((k * 37u) % 13u) / 13.0f + 0.01f; }
static float h556_g(uint32_t k) { return (float)((k * 53u) % 11u) / 11.0f + 0.01f; }

static double h556_dot_ref(uint32_t dimC)
{
    double s = 0.0;
    uint32_t k;
    for (k = 0; k < dimC; k++) s += (double)h556_f(k) * (double)h556_g(k);
    return s;
}

static void h556_numeric_check(const uint16_t *A, const uint16_t *B, const uint16_t *C,
                               uint32_t dimW, uint32_t dimC, uint32_t dimK)
{
    /* The layout was open until §11.106 named it: with the generator's
     * descriptor it is the plain A[n][k] B[k][m] C[n][m].  Checking one variant
     * is 8x cheaper and, at 27B sizes, 36 GFLOP instead of 290.  Set
     * GAUDI_RPY_NMSE_ALL=1 to re-sweep all eight when the convention is unknown. */
    {
        const char *all = getenv("GAUDI_RPY_NMSE_ALL");
        const int sweep = (all != NULL && all[0] != 0 && all[0] != '0');
        const int nva = sweep ? 2 : 1, nvb = sweep ? 2 : 1, nvc = sweep ? 2 : 1;
    double best_nmse = 1e300, best_max = 0.0, best_ref = 0.0;
    int best = -1;
    int va, vb, vc;
    for (va = 0; va < nva; va++) {
        for (vb = 0; vb < nvb; vb++) {
            for (vc = 0; vc < nvc; vc++) {
                double se = 0.0, ref2 = 0.0, max_abs = 0.0, max_ref = 0.0;
                uint32_t n, m, k;
                for (n = 0; n < dimW; n++) {
                    for (m = 0; m < dimK; m++) {
                        double acc = 0.0;
                        for (k = 0; k < dimC; k++) {
                            const double a = (double)half_to_float(va ? A[k * dimW + n] : A[n * dimC + k]);
                            const double b = (double)half_to_float(vb ? B[m * dimC + k] : B[k * dimK + m]);
                            acc += a * b;
                        }
                        {
                            const double got = (double)half_to_float(vc ? C[m * dimW + n] : C[n * dimK + m]);
                            const double d = acc - got;
                            const double ar = acc < 0.0 ? -acc : acc;
                            se += d * d;
                            ref2 += acc * acc;
                            if ((d < 0.0 ? -d : d) > max_abs) max_abs = d < 0.0 ? -d : d;
                            if (ar > max_ref) max_ref = ar;
                        }
                    }
                }
                {
                    const double nmse = ref2 > 0.0 ? se / ref2 : se;
                    if (nmse < best_nmse) { best_nmse = nmse; best_max = max_abs; best_ref = max_ref; best = va * 4 + vb * 2 + vc; }
                }
            }
        }
    }
    printf("[rpy] C_NUMERIC best=%s%s%s nmse=%.3e max_abs=%.4g max_ref=%.4g (%s)\n",
           (best / 4) ? "A[k][n]" : "A[n][k]",
           ((best / 2) % 2) ? " B[m][k]" : " B[k][m]",
           (best % 2) ? " C[m][n]" : " C[n][m]",
           best_nmse, best_max, best_ref, best_nmse < 1e-6 ? "MATCH" : "MISMATCH");
    }
}

/* ------------------------------------------------------------------ */
/* the pre-card gate                                                   */
/* ------------------------------------------------------------------ */
/* fixed sentinel VAs/sob used by h289_cb_identity.cpp -- the md5 anchor */
static const uint64_t GATE_A_VA  = 0x1001600152040000ull;
static const uint64_t GATE_B_VA  = 0x1001600152060000ull;
static const uint64_t GATE_C_VA  = 0x1001600152080000ull;
static const uint32_t GATE_SOB   = 0xFC101000u;
static const char    *GATE_MD5   = "6e550409f220be04582c20502a57a6ba";

static int h383_precard_gate(void)
{
    static uint32_t mine[H289_DESC_DW], ref[H289_DESC_DW];
    uint8_t cb[1024];
    char md[33];
    unsigned n, i, diffs = 0, first = 0;

    h289_build_mul_desc(ref, GATE_A_VA, GATE_B_VA, GATE_C_VA, GATE_SOB);
    {
        /* the gate is the md5 anchor: it must reproduce the h289 golden whatever
         * the shape knobs say, so the A-offset multiplier is pinned here */
        const uint32_t saved = g_aoff_mult;
        const uint32_t savedSp = g_aspat_full;
        const uint32_t savedAp = g_aport;
        g_aoff_mult = 2u;
        g_aspat_full = 0u;
        g_aport = 8u;
        mme_build_mul_desc_shape(mine, GATE_A_VA, GATE_B_VA, GATE_C_VA, GATE_SOB,
                                 8u, 8u, 256u, 512u, 256u);
        g_aoff_mult = saved;
        g_aspat_full = savedSp;
        g_aport = savedAp;
    }

    for (i = 0; i < H289_DESC_DW * 4u; i++) {
        if (((const uint8_t *)mine)[i] != ((const uint8_t *)ref)[i]) {
            if (diffs == 0) first = i / 4u;
            diffs++;
        }
    }
    n = h289_build_cb(cb, mine);
    md5_hex(cb, n, md);

    printf("[h383] GATE desc(256,512,256,dt 8/8) %u B vs h289 build_mul_desc: %s, diff_bytes=%u\n",
           H289_DESC_DW * 4u, diffs == 0 ? "MATCH" : "MISMATCH", diffs);
    if (diffs != 0) {
        printf("[h383] GATE first_diff dword=%u off=0x%03X mine=%08x ref=%08x\n",
               first, first * 4u, mine[first], ref[first]);
    }
    printf("[h383] GATE cb len=%u md5=%s\n", n, md);
    printf("[h383] GATE cb md5 == h289 %s: %s\n", GATE_MD5,
           strcmp(md, GATE_MD5) == 0 ? "PASS" : "FAIL");
    printf("[h383] GATE_VERDICT=%s\n",
           (diffs == 0 && n == 768u && strcmp(md, GATE_MD5) == 0) ? "PASS" : "FAIL");
    fflush(stdout);
    return (diffs == 0 && n == 768u && strcmp(md, GATE_MD5) == 0) ? 0 : 1;
}

#ifdef H383_SELFTEST
int main(void)
{
    return h383_precard_gate() == 0 ? 0 : 9;
}
#else /* ---------------- the h289 carrier + the tile check ---------------- */

#define CCB_SIZE 65536u
#define REGION   65536u
#define IMG      16384u
#define EXT_IMG  65536u
#define CHUNK    2048u

/* DCORE0_MME_QM_ARC_DCCM: the group-0 QMAN carrying the CB (h288). */
#define QMAN_BASE 0x1000007FFC0C0000ull

/* operand layout inside one hbm_shared buffer (h289's offsets) */
#define A_OFF    0x00000ull
#define B_OFF    0x1000000ull
/* h556: the arena was 1 MiB, which capped B at 128 KiB and therefore capped the
 * output width.  It is now 184 MiB so a 27B down_proj fits (A 512x13824 f16,
 * B 13824x5120 f16, C 512x5120 fp32).  This needs a bigger scal pool than the
 * shipped default -- run with SCAL_CFG_OVERRIDE_PATH pointing at a merge-patch
 * that sets hbm_shared and host_shared to 256 MB (see mme-code-research.md
 * §11.112); without it scal_allocate_buffer returns -5.  For a small shape drop
 * these to A 16 / B 8 / C 8 MiB and the default config is enough. */
#define C_OFF    0xA000000ull
#define OP_BYTES 0xB800000ull
#define C_CAP    ((OP_BYTES - C_OFF) / 4u)   /* fp32 elements of sentinel space */

/* image offsets (h284 carrier) */
#define NOP_OFF  0x8000u
#define DYN_OFF  0x8400u
#define STA_OFF  0x8500u
#define CB_OFF   0x8820u               /* recipe_base + 0x820 */
#define CB_AOFF  0x820u
#define CB_LEN   768u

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

/* one PDMA transfer + one cg-signal packet per submit (h289 §11.51) */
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
    for (unsigned o = 0; o < len && ok; o += 4096u) {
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

/* the launch program: group 0 (MME), target 5 (h289/h340 bytes) */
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
        put32(P, *off, 0x00000025u); *off += 8;
    }
    {
        ring_place(P, off, calign, (unsigned)(sizeof(struct sched_arc_cmd_alloc_barrier_v2_t) + 4));
        struct sched_arc_cmd_alloc_barrier_v2_t *a =
            (struct sched_arc_cmd_alloc_barrier_v2_t *)(P + *off);
        memset(a, 0, sizeof(*a));
        a->opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
        a->comp_group_index = cg_index;
        a->target_value = 5;          /* 2 MME engines x 2 + force_order */
        a->rel_so_set = 1; a->allocate_so_set = 1;
        a->num_engine_group_type = 1;
        a->engine_group_type[0] = 0;  /* MME */
        *off += (unsigned)sizeof(*a);
        put32(P, *off, 0x00000001u); *off += 4;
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
        d->static_ecb_list_eng_offset = g_eng2 ? 1u : 0u;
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
        put32(P, *off, 0x00000004u); *off += 4;
    }
}

int main(int argc, char **argv)
{
    const char *busid = (argc > 1) ? argv[1] : "0000:01:00.0";
    const char *img = (argc > 2) ? argv[2] : "/tmp/h383probe/h383_base.bin";

    /* ---- shape ---- */
    const char *sh = getenv("GAUDI_RPY_SHAPE");
    if (sh == NULL || sh[0] == '\0') sh = "a";
    const bool is_t2 = strcmp(sh, "b") == 0;
    if (!is_t2 && strcmp(sh, "a") != 0) {
        printf("[rpy] STOP: GAUDI_RPY_SHAPE=%s is not a|b (no submit made)\n", sh);
        return 1;
    }
    /* h495: dimK is the one shape axis h402 never varied (every arm ran 256).
     * The generator already takes it as a parameter; the buffers bound it from
     * above (B is dimC*dimK f16 in 0x20000 B, so dimK <= 256). Default 256. */
    uint32_t dimK = 256u;
    {
        const char *dk = getenv("GAUDI_RPY_DIMK");
        if (dk != NULL && dk[0] != '\0') {
            char *endp = NULL;
            const long v = strtol(dk, &endp, 10);
            if (endp == dk || *endp != '\0' || v < 32 || v > 32768 || (v % 32) != 0) {
                printf("[rpy] STOP: GAUDI_RPY_DIMK=%s is not 32..32768 in steps of 32 "
                       "(no submit made)\n", dk);
                return 1;
            }
            dimK = (uint32_t)v;
        }
    }
    uint32_t dimW = 32u;
    {
        /* h556: output rows. Above 128 a GEMM spans more than one EU height, which
         * is where the second MME engine's half begins. */
        const char *dw = getenv("GAUDI_RPY_DIMW");
        if (dw != NULL && dw[0] != 0) {
            char *endp = NULL;
            const long v = strtol(dw, &endp, 10);
            if (endp == dw || *endp != '\0' || v < 32 || v > 32768 || (v % 32) != 0) {
                printf("[rpy] STOP: GAUDI_RPY_DIMW=%s is not 32..32768 in steps of 32 "
                       "(no submit made)\n", dw);
                return 1;
            }
            dimW = (uint32_t)v;
        }
    }
    {
        const char *ap = getenv("GAUDI_RPY_APORT");
        if (ap != NULL && ap[0] != 0) {
            const long v = strtol(ap, NULL, 10);
            if (v >= 1 && v <= 8) g_aport = (uint32_t)v;
        }
    }
    {
        const char *sp = getenv("GAUDI_RPY_ASPAT");
        if (sp != NULL && sp[0] != 0) {
            g_aspat_full = (strtol(sp, NULL, 10) != 0) ? 1u : 0u;
        }
    }
    {
        const char *e2 = getenv("GAUDI_RPY_ENG2");
        if (e2 != NULL && e2[0] != 0 && e2[0] != '0') g_eng2 = 1u;
    }
    {
        const char *ao = getenv("GAUDI_RPY_AOFF");
        if (ao != NULL && ao[0] != '\0') {
            char *endp = NULL;
            const long v = strtol(ao, &endp, 10);
            if (endp == ao || *endp != '\0' || v < 1 || v > 8) {
                printf("[rpy] STOP: GAUDI_RPY_AOFF=%s is not 1..8 (no submit made)\n", ao);
                return 1;
            }
            g_aoff_mult = (uint32_t)v;
        }
    }
    /* h556: dimC is the contraction. It was pinned at 256 by the vendor's
     * createHardcodedDesc fixture, not by the hardware. The shipped generator
     * puts the whole K in spatialSizeMinus1B and tensorA.validElements[0] and
     * never splits it (K up to 65536 = one activation), so this knob tests
     * full-K contraction in a single descriptor. Arena bound: B is
     * dimC*dimK f16 inside [B_OFF, C_OFF) = 128 KiB, so dimC*dimK <= 65536. */
    uint32_t dimC = is_t2 ? 128u : 256u;
    {
        const char *dc = getenv("GAUDI_RPY_DIMC");
        if (dc != NULL && dc[0] != '\0') {
            char *endp = NULL;
            const long v = strtol(dc, &endp, 10);
            if (endp == dc || *endp != '\0' || v < 32 || v > 32768 || (v % 32) != 0) {
                printf("[rpy] STOP: GAUDI_RPY_DIMC=%s is not 32..32768 in steps of 32 "
                       "(no submit made)\n", dc);
                return 1;
            }
            dimC = (uint32_t)v;
        }
    }
    const uint32_t dt_in = 0x08u;    /* fp16 */
    const uint32_t dt_out = 0x08u;   /* h402: fp16 C -- the dtype discriminator */
    const uint32_t a_el = dimW * dimC, b_el = dimC * dimK, c_el = dimW * dimK;
    const uint32_t a_bytes = a_el * 2u, b_bytes = b_el * 2u;

    printf("[rpy] h383 shape=%s dimK=%u dimW=%u dimC=%u dt_in=0x%02x dt_out=0x%02x\n",
           sh, dimK, dimW, dimC, dt_in, dt_out);
    printf("[rpy] operands A[%u][%u]=%u el B[%u][%u]=%u el C[%u][%u]=%u el (fp32)\n",
           dimW, dimC, a_el, dimC, dimK, b_el, dimW, dimK, c_el);
    if (a_bytes > (uint32_t)B_OFF || b_bytes > (uint32_t)(C_OFF - B_OFF) ||
        c_el * 4u > (uint32_t)(OP_BYTES - C_OFF)) {
        printf("[rpy] STOP: tile does not fit the h289 operand layout (no submit made)\n");
        return 1;
    }

    /* ---- PRE-CARD GATE: must pass before the device is even opened ---- */
    if (h383_precard_gate() != 0) {
        printf("[rpy] STOP: pre-card gate FAILED -- no device opened, no submit made\n");
        return 9;
    }
    {
        const char *g = getenv("GAUDI_RPY_GATE_ONLY");
        if (g != NULL && strcmp(g, "1") == 0) {
            printf("[rpy] GAUDI_RPY_GATE_ONLY=1: gate only, no device opened, no submit\n");
            return 0;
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
    /* h556: scal's pools come from this config; the shipped default caps
     * hbm_shared at 128 MB (~32-64 MiB usable per allocation), which is below any
     * real matmul's weight matrix.  GAUDI_RPY_SCAL_CFG points at a copy with a
     * larger pool.  scal_init parses a plain filesystem path (scal_init.cpp:717). */
    const char *scal_cfg = getenv("GAUDI_RPY_SCAL_CFG");
    if (scal_cfg == NULL || scal_cfg[0] == 0) scal_cfg = ":/default.json";
    int rc = scal_init(g_fd, scal_cfg, &s, NULL);
    printf("[rpy] scal_init(%s) %d\n", scal_cfg, rc);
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
        printf("[rpy] image %ld bytes: expected %u (h340 carrier)\n", fsz, EXT_IMG);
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

    /* ---- build the generated descriptor + CB with the real operand VAs ---- */
    {
        static uint32_t desc[H289_DESC_DW];
        uint8_t cb[1024];
        const uint64_t a_va = bio.device_address + A_OFF;
        const uint64_t b_va = bio.device_address + B_OFF;
        const uint64_t c_va = bio.device_address + C_OFF;
        const uint32_t sob32 = 0xFC101000u; /* smsync::sob_addr(0, 0x400) low 32 */
        unsigned n;
        {
            /* h556: a descriptor emitted by the vendor generator may be used instead
             * of the hand-built one.  The file is 182 lines of "dNNN xxxxxxxx" (see
             * h556_mme_goldens --words).  Only the operand base addresses and the
             * SOB address are ours; everything else is the generator's. */
            const char *df = getenv("GAUDI_RPY_DESC_FILE");
            if (df != NULL && df[0] != 0) {
                if (!h556_load_desc_file(df, desc)) {
                    printf("[rpy] STOP: descriptor file %s had no words\n", df);
                    return 5;
                }
                /* our addresses; the generator leaves these zero */
                put64_(desc, 0x000, c_va + 2ull * dimK);
                put64_(desc, 0x008, c_va);
                put64_(desc, 0x010, a_va);
                put64_(desc, 0x018, b_va);
                /* keep the generator's signalling shape, point it at our SOB */
                put32_(desc, 0x144, sob32);
                printf("[rpy] DESC_FILE=%s (%u words); sync words 0x140=%08x 0x148=%08x 0x14c=%08x 0x150=%08x\n",
                       df, H289_DESC_DW, desc[0x140 / 4], desc[0x148 / 4],
                       desc[0x14C / 4], desc[0x150 / 4]);
            } else {
                mme_build_mul_desc_shape(desc, a_va, b_va, c_va, sob32, dt_in, dt_out,
                                         dimK, dimW, dimC);
            }
        }
        n = h289_build_cb(cb, desc);
        if (n != CB_LEN) { printf("[rpy] STOP: CB %u != %u (no submit made)\n", n, CB_LEN); return 5; }
        memcpy(image + CB_OFF, cb, n);
        if (g_eng2) {
            /* engine 1: its own descriptor (one row phase apart), its own CB at
             * CB_AOFF+0x400, its own 256-B static chunk at STA_OFF+0x100. */
            static uint32_t desc2[H289_DESC_DW];
            uint8_t cb2[1024];
            const char *df2 = getenv("GAUDI_RPY_DESC_FILE2");
            unsigned n2;
            if (df2 == NULL || df2[0] == 0) {
                printf("[rpy] STOP: GAUDI_RPY_ENG2=1 needs GAUDI_RPY_DESC_FILE2 (no submit made)\n");
                return 5;
            }
            memcpy(desc2, desc, sizeof(desc2));
            if (!h556_load_desc_file(df2, desc2)) {
                printf("[rpy] STOP: descriptor file %s had no words\n", df2);
                return 5;
            }
            put64_(desc2, 0x000, c_va + 2ull * dimK);
            put64_(desc2, 0x008, c_va);
            put64_(desc2, 0x010, a_va);
            put64_(desc2, 0x018, b_va);
            put32_(desc2, 0x144, sob32);
            n2 = h289_build_cb(cb2, desc2);
            if (n2 != CB_LEN) { printf("[rpy] STOP: CB2 %u != %u\n", n2, CB_LEN); return 5; }
            if (CB_OFF + 0x400u + n2 > EXT_IMG) {
                printf("[rpy] STOP: engine-1 CB past the image (no submit made)\n");
                return 5;
            }
            memcpy(image + CB_OFF + 0x400u, cb2, n2);
            /* second 256-B chunk = a copy of the first with cpu_index 1 and the
             * target moved by 0x400; the switch NOP and padding ride along */
            memcpy(image + STA_OFF + 0x100, image + STA_OFF, 0x100);
            {
                uint32_t sd1, so1;
                memcpy(&sd1, image + STA_OFF + 0x104, 4);
                memcpy(&so1, image + STA_OFF + 0x108, 4);
                sd1 = (sd1 & ~(0xffu << 8)) | (1u << 8);
                sd1 = (sd1 & ~(0x1fffu << 16)) | ((CB_LEN & 0x1fffu) << 16);
                so1 = CB_AOFF + 0x400u;
                memcpy(image + STA_OFF + 0x104, &sd1, 4);
                memcpy(image + STA_OFF + 0x108, &so1, 4);
                /* chunk 0's entry is engine 0 explicitly */
                {
                    uint32_t sd0;
                    memcpy(&sd0, image + STA_OFF + 4, 4);
                    sd0 = (sd0 & ~(0xffu << 8)) | (0u << 8);
                    memcpy(image + STA_OFF + 4, &sd0, 4);
                }
                printf("[rpy] ENG2: chunk0 cpu=0 -> 0x%x, chunk1 cpu=1 -> 0x%x (size %u)\n",
                       CB_AOFF, so1, (sd1 >> 16) & 0x1fffu);
            }
        }
        printf("[rpy] operands A=0x%llx B=0x%llx C=0x%llx; desc hdr=%08x %08x %08x %08x %08x; cb_len=%u\n",
               (unsigned long long)a_va, (unsigned long long)b_va,
               (unsigned long long)c_va,
               desc[0x000 / 4], desc[0x008 / 4], desc[0x010 / 4], desc[0x018 / 4],
               desc[0x028 / 4], n);
        printf("[rpy] desc shape dwords: 0x03C=%08x 0x054=%08x 0x0EC=%08x 0x124=%08x 0x21C=%u 0x220=%u 0x274=%u\n",
               desc[0x03C / 4], desc[0x054 / 4], desc[0x0EC / 4], desc[0x124 / 4],
               desc[0x21C / 4], desc[0x220 / 4], desc[0x274 / 4]);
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

    /* ---- publish the two image chunks (0x8000..0x87FF, 0x8800..0x8FFF) ---- */
    for (unsigned c = 0x8000; c < 0x9000; c += CHUNK) {
        if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bis, &bir,
                       &off, image + c, c, CHUNK, &target, "img-chunk", &nr)) {
            printf("[rpy] STOP: image chunk 0x%x did not land (no launch)\n", c);
            scal_destroy(s); hlthunk_close(g_fd); return 6;
        }
    }

    /* ---- fill + publish the operands: random fp16 A/B, fp32 sentinel C ---- */
    {
        uint8_t *host = (uint8_t *)bix.host_address;
        uint16_t *h16 = (uint16_t *)host;
        uint32_t *h32 = (uint32_t *)host;
        unsigned i;
        memset(host, 0, OP_BYTES);
        g_rng = 0x383383383ull ^ ((uint64_t)dimC << 32) ^ dimW;
        for (i = 0; i < a_el; i++) h16[A_OFF / 2u + i] = rand_half();
        for (i = 0; i < b_el; i++) h16[B_OFF / 2u + i] = rand_half();
        for (i = 0; i < (uint32_t)C_CAP; i++) h32[C_OFF / 4u + i] = SENT32;
        /* h556: deterministic operand patterns, so the C grid itself names the
         * output mapping.  "ones" -> every C element must equal dimC;
         * "row" -> C row index; "col" -> C column index. */
        {
            const char *pat = getenv("GAUDI_RPY_PATTERN");
            if (pat != NULL && pat[0] != '\0') {
                unsigned n, k2, m;
                for (n = 0; n < dimW; n++)
                    for (k2 = 0; k2 < dimC; k2++) {
                        float av = 0.0f;
                        if (strcmp(pat, "ones") == 0) av = 1.0f;
                        else if (strcmp(pat, "row") == 0) av = (k2 == 0) ? (float)n : 0.0f;
                        else if (strcmp(pat, "col") == 0) av = (k2 == 0) ? 1.0f : 0.0f;
                        else if (strcmp(pat, "dot") == 0) av = h556_f(k2);
                        h16[A_OFF / 2u + n * dimC + k2] = float_to_half(av);
                    }
                for (k2 = 0; k2 < dimC; k2++)
                    for (m = 0; m < dimK; m++) {
                        float bv = 0.0f;
                        if (strcmp(pat, "ones") == 0) bv = 1.0f;
                        else if (strcmp(pat, "row") == 0) bv = (k2 == 0) ? 1.0f : 0.0f;
                        else if (strcmp(pat, "col") == 0) bv = (k2 == 0) ? (float)m : 0.0f;
                        else if (strcmp(pat, "dot") == 0) bv = h556_g(k2);
                        h16[B_OFF / 2u + k2 * dimK + m] = float_to_half(bv);
                    }
                printf("[rpy] PATTERN=%s (A/B overwritten after the random fill)\n", pat);
            }
        }
        printf("[rpy] A[0..7]:");
        for (i = 0; i < 8; i++) printf(" %g", half_to_float(h16[A_OFF / 2u + i]));
        printf(" | B[0..7]:");
        for (i = 0; i < 8; i++) printf(" %g", half_to_float(h16[B_OFF / 2u + i]));
        printf("\n");
        if (pdma_chunk(st, cg, cgi.index_in_scheduler, &si, &bic, &bix, &bio,
                       &off, host, 0, OP_BYTES, &target, "operands", &nr)) {
            printf("[rpy] STOP: operands did not land (no launch)\n");
            scal_destroy(s); hlthunk_close(g_fd); return 6;
        }
    }

    witness(0, "before");

    /* ---- ONE launch: group 0 (MME), target 5 ---- */
    const unsigned calign = si.command_alignment ? si.command_alignment : 256u;
    append_launch(P, &off, calign, bir.device_address + 0x8000, bir.core_address,
                  cgi.index_in_scheduler);
    printf("[rpy] launch program %u bytes; descriptor target region+0x%x; group MME target_value=5\n",
           off, CB_AOFF);
    fflush(stdout);

    struct timespec t0, t1, t2, t2a;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rc = scal_stream_submit(st, off, si.submission_alignment);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("[rpy] launch submit %d (pi=%u)\n", rc, off);
    fflush(stdout);

    /* h556: GAUDI_RPY_TIMED=1 skips the witness sleeps so t2-t0 is a real
     * submit -> completion latency.  Without it the sleeps sit inside t2-t1 and
     * the TIMING line is meaningless as a price. */
    {
        const char *tm = getenv("GAUDI_RPY_TIMED");
        if (tm == NULL || tm[0] == 0 || tm[0] == '0') {
            usleep(1000000);
            witness(1, "t=1s");
            usleep(4000000);
            witness(2, "t=5s");
        }
    }

    /* h475: time the WAIT CALL alone. The legacy TIMING wait= below is
     * t2-t1, which also contains the 1 s + 4 s witness sleeps; the item-2
     * pass condition ("the wait returns before 5000 ms") is about the call. */
    clock_gettime(CLOCK_MONOTONIC, &t2a);
    int w = (rc == 0) ? scal_completion_group_wait(cg, target + 1, 5000000) : -99;
    clock_gettime(CLOCK_MONOTONIC, &t2);
    const double wait_call_ms = (double)(t2.tv_sec - t2a.tv_sec) * 1e3 +
                                (double)(t2.tv_nsec - t2a.tv_nsec) / 1e6;
    printf("[rpy] launch wait rc=%d (target %d); wait_call_ms=%.4f\n",
           w, target + 1, wait_call_ms);
    if (w != 0 && rc == 0) {
        printf("[rpy] NOTE: wait did not retire (h381: the MME may still have executed); "
               "C is read and checked below -- data decides, not the wait\n");
    }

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

    /* ---- read C and check it against the f64 reference ---- */
    {
        const double t_submit = (double)(t1.tv_sec - t0.tv_sec) * 1e3 +
                                (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
        const double t_wait   = (double)(t2.tv_sec - t1.tv_sec) * 1e3 +
                                (double)(t2.tv_nsec - t1.tv_nsec) / 1e6;
        uint8_t *c = malloc((size_t)C_CAP * 4u);
        int rd_ok = 1;
        for (unsigned o = 0; o < C_CAP * 4u && rd_ok; o += 4096u) {
            unsigned n = (C_CAP * 4u - o < 4096u) ? (C_CAP * 4u - o) : 4096u;
            if (rd(bio.device_address + C_OFF + o, c + o, n) != 0) {
                rd_ok = 0;
                printf("[rpy] C readback failed at +0x%x\n", o);
            }
        }
        if (!rd_ok) {
            printf("[rpy] C_VERDICT=FAIL (readback failed)\n");
        } else {
            const uint16_t *c16 = (const uint16_t *)c;
            const uint32_t c16_cap = (uint32_t)C_CAP * 2u;
            unsigned tile_sent = 0;
            for (uint32_t i = 0; i < c_el; i++) if (c16[i] == SENT16) tile_sent++;
            unsigned tail_written = 0, first_tail = 0, have_first = 0;
            for (uint32_t i = c_el; i < c16_cap; i++) {
                if (c16[i] != SENT16) {
                    if (!have_first) { first_tail = i; have_first = 1; }
                    tail_written++;
                }
            }
            printf("[rpy] C[%u f16] tile=%u stored=%u tile_sentinel=%u tail_cap=%u tail_untouched=%u tail_written=%u first_tail_write=%d%s\n",
                   c16_cap, c_el, c_el - tile_sent, tile_sent, c16_cap - c_el,
                   (c16_cap - c_el) - tail_written, tail_written, have_first ? (int)first_tail : -1,
                   have_first ? "" : " (-1 = none)");
            printf("[rpy] C first8:");
            for (uint32_t i = 0; i < 8 && i < c_el; i++) printf(" 0x%04x", c16[i]);
            printf(" | last8:");
            for (uint32_t i = c_el > 8 ? c_el - 8 : 0; i < c_el; i++) printf(" 0x%04x", c16[i]);
            printf("\n");
            const bool data_ok = (tail_written == 0 && tile_sent == 0);
            printf("[rpy] C_VERDICT=%s (stored %u/%u; tail %s)\n",
                   data_ok ? "PASS" : "FAIL", c_el - tile_sent, c_el,
                   tail_written == 0 ? "intact" : "BROKEN");
            /* h556: the operands are still in the host staging buffer */
            if (data_ok) {
                const char *pat = getenv("GAUDI_RPY_PATTERN");
                const uint16_t *A16 = (const uint16_t *)bix.host_address + (A_OFF / 2u);
                const uint16_t *B16 = (const uint16_t *)bix.host_address + (B_OFF / 2u);
                if (pat != NULL && strcmp(pat, "dot") == 0) {
                    const double ref = h556_dot_ref(dimC);
                    double lo = 1e300, hi = -1e300;
                    uint32_t i;
                    for (i = 0; i < c_el; i++) {
                        const double v = (double)half_to_float(c16[i]);
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    {
                        const double tol = 1e-2 * (ref > 0.0 ? ref : 1.0);
                        const int ok = (lo - ref < tol && ref - lo < tol && hi - ref < tol && ref - hi < tol);
                        printf("[rpy] C_DOT ref=%.6f min=%.6f max=%.6f (spread %.3e) %s\n",
                               ref, lo, hi, hi - lo, ok ? "MATCH" : "MISMATCH");
                    }
                } else if (pat != NULL && pat[0] != '\0' && c_el > 4096u) {
                    uint32_t r;
                    printf("[rpy] C_FIRSTCOL dimW=%u:", dimW);
                    for (r = 0; r < dimW; r++) printf(" %.0f", (double)half_to_float(c16[r * dimK]));
                    printf("\n");
                } else if (pat != NULL && pat[0] != '\0' && c_el <= 4096u) {
                    uint32_t i;
                    printf("[rpy] C_GRID (%u elements, row-major over the fcd=dimK):\n", c_el);
                    for (i = 0; i < c_el; i++) {
                        printf("%6.1f%s", (double)half_to_float(c16[i]),
                               ((i % dimK) == dimK - 1u) ? "\n" : " ");
                    }
                } else {
                    h556_numeric_check(A16, B16, c16, dimW, dimC, dimK);
                }
            }
        }
        printf("[rpy] TIMING submit_call=%.4f ms wait=%.4f ms total=%.4f ms (floor 0.0218 ms)\n",
               t_submit, t_wait, t_submit + t_wait);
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
#endif /* H383_SELFTEST */
