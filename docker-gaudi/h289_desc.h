/* h289_desc.h -- the LEGACY MME GEMM descriptor and its QMAN CB, extracted
 * verbatim from gaudi-bringup.cpp rung_mme_hello_mul (build_mul_desc),
 * llama.cpp/ggml/src/ggml-gaudi/tests/gaudi-bringup.cpp:14104-14210, with the
 * constants at :13986-13992.
 *
 * Plain C so the offline identity harness (C++, against the real
 * ggml::gaudi::cb::builder) and the card replay (C) build the SAME bytes.
 *
 * Shape: dimK 256 (output rows) x dimC 256 (contraction) x dimW 512 (output
 * columns), fp16 in/out (dtype 8), A all 3.0, B all 2.0 -> every C element is
 * 256 MACs of 3*2 = 1536.0 (0x6600). This is the §11.30 shape.
 *
 * The CB is the §11.30/step-2 legacy CB, exactly what gaudi-bringup emits
 * today (h55 arm 0: no engine barrier; measured to compute, see
 * run_logs/gaudi/device/._mme_qid_probe.sh_0_16.011ac5405.log):
 *   WREG_BULK  reg_offset 0xB008, 182 dwords (728 B), barrier none
 *   WREG_32    reg_offset 0xB004, value 0x3FF, barrier none
 *   NOP pad to 64 B  ->  768 B total
 */
#ifndef H289_DESC_H
#define H289_DESC_H

#include <stdint.h>
#include <string.h>

#define H289_DESC_DW 182u
#define H289_MME_DESC_REG 0xB008u
#define H289_MME_CMD_REG  0xB004u
#define H289_MME_CMD_VAL  0x3FFu

static inline void h289_put32(uint32_t *d, unsigned byte_off, uint32_t v)
{
    memcpy((uint8_t *)d + byte_off, &v, 4);
}
static inline void h289_put64(uint32_t *d, unsigned byte_off, uint64_t v)
{
    memcpy((uint8_t *)d + byte_off, &v, 8);
}

/* Gaudi2::Mme::MmeTensorDesc as laid out in gaudi-bringup.cpp's `mme_tensor`
 * (88 B, pack(4)): valid[5] @0, loop[5] @20, roi[4] @40, spatial[4] @56,
 * start[4] @72. idx is the byte offset inside the descriptor. */
static inline void h289_tensor(uint32_t *d, unsigned idx, const uint32_t valid[5],
                               const int32_t loop[5], const int32_t roi[4],
                               const uint32_t spatial[4])
{
    unsigned i;
    for (i = 0; i < 5; i++) {
        h289_put32(d, idx + 4u * i, valid[i]);
    }
    for (i = 0; i < 5; i++) {
        h289_put32(d, idx + 20u + 4u * i, (uint32_t)loop[i]);
    }
    for (i = 0; i < 4; i++) {
        h289_put32(d, idx + 40u + 4u * i, (uint32_t)roi[i]);
    }
    for (i = 0; i < 4; i++) {
        h289_put32(d, idx + 56u + 4u * i, spatial[i]);
    }
    for (i = 0; i < 4; i++) {
        h289_put32(d, idx + 72u + 4u * i, 0u); /* start[4] */
    }
}

/* build_mul_desc: DIM_K=256, DIM_C=256, DIM_W=512, dtype 8 (fp16). */
static inline void h289_build_mul_desc(uint32_t *d, uint64_t a_va, uint64_t b_va,
                                       uint64_t c_va, uint32_t sob32)
{
    const uint32_t DIM_K = 256u, DIM_C = 256u, DIM_W = 512u, dtype = 8u;
    uint32_t valid[5];
    int32_t loop[5], roi[4];
    uint32_t spatial[4];
    unsigned sb, core, off;
    int i;

    memset(d, 0, H289_DESC_DW * 4u);

    /* base addresses */
    h289_put64(d, 0x000, c_va + 2ull * DIM_K); /* baseAddrCOut1: odd rows */
    h289_put64(d, 0x008, c_va);                /* baseAddrCOut0: even rows */
    h289_put64(d, 0x010, a_va);                /* baseAddrA */
    h289_put64(d, 0x018, b_va);                /* baseAddrB */

    /* brains / header / EU routing */
    h289_put32(d, 0x020, 0xC7C7C0C0u);
    h289_put32(d, 0x024, 0x0002C7C0u);
    h289_put32(d, 0x028, (dtype << 24) | (dtype << 28) | 0x00EC8815u);
    h289_put32(d, 0x02C, 0x08100005u);
    h289_put32(d, 0x030, 0x6F8D807Du);
    h289_put32(d, 0x034, 0x6B0FC07Du);

    /* tensor A */
    valid[0] = DIM_C; valid[1] = DIM_W * DIM_C;
    for (i = 2; i < 5; i++) valid[i] = valid[i - 1];
    loop[0] = 0; loop[1] = (int32_t)DIM_C; loop[2] = (int32_t)(DIM_C * DIM_W);
    loop[3] = loop[2]; loop[4] = 0;
    roi[0] = (int32_t)valid[0]; roi[1] = (int32_t)valid[1];
    roi[2] = roi[1]; roi[3] = roi[2];
    spatial[0] = 8u * DIM_C; spatial[1] = DIM_C * DIM_W;
    spatial[2] = spatial[1]; spatial[3] = spatial[1];
    h289_tensor(d, 0x038, valid, loop, roi, spatial);

    /* tensor B */
    valid[0] = DIM_K; valid[1] = DIM_C * DIM_K;
    for (i = 2; i < 5; i++) valid[i] = valid[i - 1];
    loop[0] = (int32_t)DIM_K; loop[1] = 0; loop[2] = (int32_t)(DIM_C * DIM_K);
    loop[3] = loop[2]; loop[4] = loop[2];
    roi[0] = (int32_t)DIM_K; roi[1] = (int32_t)(DIM_C * DIM_K);
    roi[2] = 1; roi[3] = 1;
    spatial[0] = DIM_K; spatial[1] = 1; spatial[2] = 1; spatial[3] = 1;
    h289_tensor(d, 0x090, valid, loop, roi, spatial);

    /* tensor Cout */
    valid[0] = DIM_K; valid[1] = DIM_W * DIM_K;
    for (i = 2; i < 5; i++) valid[i] = valid[1];
    loop[0] = (int32_t)DIM_K; loop[1] = 0; loop[2] = 0; loop[3] = 0; loop[4] = 0;
    for (i = 0; i < 4; i++) roi[i] = (int32_t)valid[i];
    spatial[0] = 4u * DIM_K; spatial[1] = DIM_K * DIM_W;
    spatial[2] = spatial[1]; spatial[3] = spatial[1];
    h289_tensor(d, 0x0E8, valid, loop, roi, spatial);

    /* sync object (vendor shape: signal mask 0x1BF7F, so increments by 1) */
    h289_put32(d, 0x140, 0x1BF7Fu);
    h289_put32(d, 0x144, sob32);
    h289_put32(d, 0x148, 0x80000001u);
    h289_put32(d, 0x14C, 0u);
    h289_put32(d, 0x150, 0x80000001u);

    /* AGU input walk bases: 0x154 + (sb*2 + core)*20, (r0, r1) */
    static const int32_t agu_in[8][3] = {
        /* sb, core, r0 */ { 0, 0, 0 }, { 0, 1, 0 }, { 4, 0, 0 }, { 4, 1, 0 },
        { 2, 0, 0 }, { 3, 0, 64 }, { 2, 1, 128 }, { 3, 1, 192 },
    };
    static const int32_t agu_in_r1[8] = { 0, 512, 1024, 1536, 0, 0, 0, 0 };
    for (i = 0; i < 8; i++) {
        sb = (unsigned)agu_in[i][0];
        core = (unsigned)agu_in[i][1];
        off = 0x154u + (sb * 2u + core) * 20u;
        h289_put32(d, off + 0u, (uint32_t)agu_in[i][2]);
        h289_put32(d, off + 4u, (uint32_t)agu_in_r1[i]);
    }

    h289_put32(d, 0x21C, DIM_W / 8u - 1u); /* spatialSizeMinus1A */
    h289_put32(d, 0x220, DIM_C - 1u);      /* spatialSizeMinus1B */

    /* AGU output walk bases: 0x224 + (wb*2 + core)*20 */
    static const int32_t agu_out[4][4] = {
        /* wb, core, r0 */ { 0, 0, 0 }, { 1, 0, 128 }, { 0, 1, 0 }, { 1, 1, 128 },
    };
    static const int32_t agu_out_r1[4] = { 0, 0, 512, 512 };
    for (i = 0; i < 4; i++) {
        unsigned wb = (unsigned)agu_out[i][0];
        unsigned co = (unsigned)agu_out[i][1];
        off = 0x224u + (wb * 2u + co) * 20u;
        h289_put32(d, off + 0u, (uint32_t)agu_out[i][2]);
        h289_put32(d, off + 4u, (uint32_t)agu_out_r1[i]);
    }

    h289_put32(d, 0x274, DIM_W / 4u - 1u); /* spatialSizeMinus1Cout */
    h289_put32(d, 0x278, 0u);              /* conv.kernelSizeMinus1 */
    h289_put32(d, 0x27C, 0x015A0151u);
    h289_put32(d, 0x280, 0x00050163u);
    h289_put32(d, 0x284, 0x0000016Du);
    h289_put32(d, 0x288, 0u);
    h289_put32(d, 0x294, 0x00040404u);
}

/* Emit the 768-byte QMAN CB:
 *   WREG_BULK(0xB008, 182 dwords, barrier none)
 *   WREG_32  (0xB004, 0x3FF, barrier none)
 *   NOP-pad to 64 bytes.
 */
static inline unsigned h289_build_cb(uint8_t *out, const uint32_t *desc)
{
    unsigned o = 0, i;
    uint32_t ctl;

    /* packet_wreg_bulk: { size64:16, :16, ctl } then values */
    ctl = (2u << 24) | ((H289_MME_DESC_REG & 0xFFFFu) << 8); /* WREG_BULK, barrier none */
    h289_put32((uint32_t *)out, o, H289_DESC_DW / 2u); o += 4;
    h289_put32((uint32_t *)out, o, ctl);               o += 4;
    memcpy(out + o, desc, H289_DESC_DW * 4u);          o += H289_DESC_DW * 4u;

    /* packet_wreg32: { value, ctl } */
    h289_put32((uint32_t *)out, o, H289_MME_CMD_VAL);  o += 4;
    ctl = (1u << 24) | ((H289_MME_CMD_REG & 0xFFFFu) << 8); /* WREG_32, barrier none */
    h289_put32((uint32_t *)out, o, ctl);               o += 4;

    /* align_to(64) in the builder pads with 8-byte NOPs */
    while ((o % 64u) != 0u) {
        h289_put32((uint32_t *)out, o, 0u);            o += 4;
        h289_put32((uint32_t *)out, o, (0xAu << 24));  o += 4;
    }
    (void)i;
    return o;
}

#endif /* H289_DESC_H */
