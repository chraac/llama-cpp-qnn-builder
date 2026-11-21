/* h361 -- THE DYNAMIC CHUNK'S WORKDIST. This is h358_replay.c with ONE
 * structural change, named by h368 and recorded in mme-code-research.md
 * 11.91: the dynamic ECB chunk gains the production order
 *
 *     LIST_SIZE (unchanged, total 256)
 *     switch_cq NOP at +4 (unchanged)
 *     SCHED_DMA { addr_index = 2 (ARC_FW_IDX_DYNAMIC_ADDR_BASE), size = 36,
 *                 gc_ctxt_offset = 0, yield = 1 }            at +8  (0x00002453)
 *     WD_FENCE_AND_EXE { dma_completion = 1, yield = 1 }      at +16 (0x00000032)
 *     filler NOP from +20 to 256
 *
 * The sched_dma's addr_offset (word at +12, DYN_BLOB_AOFF) is the anchored
 * image's DYNAMIC descriptor slot, read exactly as CB_AOFF is: the captured
 * production WorkDist list (h267 g0_0_dynamic.bin) carries 0x00000000 there,
 * and with that value this emitter reproduces the captured vendor list BYTE
 * FOR BYTE (md5 192dea95005be1fe3093bc014fa630a3). The gate's dynamic golden is
 * therefore the captured WorkDist list, NOT the h336 shell (6bc6ce12...).
 *
 * PREREQUISITE (same arm, not a second variable): append_recipe_nop registers
 * a SECOND recipe base -- num_recipe_addrs = 2, index1 = 2 -- resolving to the
 * same region base. This is exactly what h327 lacked: its captured vendor
 * dynamic list used addr_index = 2 with only base 0 registered and faulted at
 * VA 0 (PMMU page fault / MME AXI error, 11.84). Do not ship without it.
 *
 * Arm B only ((rel 0, alloc 1), b2b unset), the same 16 dispatches, the same
 * target+16 wait, the same CG/CQ_PI probes. Never run arms A (0,0) or C (1,1):
 * each faults (11.87).
 *
 * ---------------------------------------------------------------------------
 * h358 -- THE COMPLETION-SIDE WITNESSES. This is h355_replay.c with ONE kind of
 * change: ADDED READS ONLY. Arm B only ((rel 0, alloc 1), b2b unset); the
 * program, the 16 dispatches, the target+16 wait and the CG-counter probe are
 * byte-identical. Never run arms A (0,0) or C (1,1): each faults (11.87).
 *
 *   (a) scal_completion_group_get_infoV2(cg,&cg2): current_value (the SAME
 *       host-mapped u64 counter the wait polls, scal_rt.cpp:116 -- a positive
 *       control), dcore, sm_base_addr, and V1 index_in_scheduler.
 *   (b) 64 x u32 at sm_base_addr + 0x1E000 + 0x350 = SYNC_MNGR_GLBL CQ_PI_0..63
 *       (the hardware CQ producer index, "incremented by the HW every time" per
 *       specs/gaudi2/asic_reg_structs/sob_glbl_regs.h:274; the CQ window is
 *       user-accessible, gaudi2_security.c:1683-1691). sm_base_addr is the
 *       CG's monitors-pool SM OBJS base: the Gaudi2 runtime returns it
 *       ABSOLUTE (0x1000007FFC700000 = CFG_BASE + dcore3 OBJS 0x4700000); a
 *       bare-offset form is prefixed with CFG_BASE. The 0x1E000 delta is
 *       mm(GLBL) - mm(OBJS) on dcore0 (0x411E000 - 0x4100000).
 *
 * The h355 text below is retained verbatim so the artifact stays attributable.
 *
 * h355 -- ARM D: h351 ARM B (rel 0, alloc 1) + dword0 bit 25
 * (b2b_exec_with_no_fence). This is a copy of h351_replay.c with ONE change,
 * named in the plan: GAUDI_RPY_B2B=1 sets bit 25 in rep 0's alloc-barrier
 * dword0 (and in the decode's expected row). rel/alloc stay (0,1) exactly as
 * h351 arm B; the release-only barrier stays b2b=0 (0x10800a06). The h351 text
 * below is retained verbatim so the artifact stays attributable.
 *
 * h351 -- FORM A, CORRECTED GATE + A TWO-ARM LIFECYCLE LADDER
 * (mme-code-research.md 11.86.3 and 11.86.5). This is a copy of
 * h349_replay.c with three changes, all named in the plan:
 *
 *   (i)   gate item 3 is a CONTENT assertion, not a span. h349's
 *         (rep0_len - rep1_len == 12) was a 0-BASED premise: at the live ring
 *         position the unit lands at 240..251, the 24-B dispatch would cross
 *         the 256-B command-packet boundary, so ring_pad_to writes a 4-B
 *         `05 00 00 00` NOP and the measured span is 16. The unit is 12 B.
 *         h349's RED record (h349_gate.log) stays attributable: do not edit it.
 *   (ii)  a dword0 DECODE (opcode / cg / target / rel / alloc / b2b / ngrp)
 *         asserted against the arm's row from 11.86.5's lifecycle table.
 *   (iii) an ARM SELECTOR, GAUDI_RPY_ARM=A|B (default B):
 *           A = (alloc 0, rel 0) -- the vendor-faithful CONTROL. Every vendor
 *               helper passes allocSoSet=false; the SO set is owned by
 *               stream/completion-group creation. Never run in our replay.
 *           B = (alloc 1, rel 0) -- h349 form A, the variable.
 *         Both keep b2b_exec_with_no_fence = 0 (bit 25): the header documents 0
 *         as "B2B List Execution is FENCED via SM", and setting it here would
 *         confound the lifecycle question -- it is the separate successor.
 *
 * h349 -- FORM A (mme-code-research.md 11.86.3): allocate the SO set ONCE
 * (rep 0, rel_so_set=0 allocate_so_set=1), then dispatch N=16 in ONE stream
 * buffer with NO per-rep alloc/release unit, and take ONE host wait. This is
 * the one-variable test of the per-rep 1/1 release path h340 implicated
 * (rep 6 NOT retired, h340_arm_builder.log:78). Everything else is h340
 * byte-for-byte: same 256-B ECB pair, same 768-B CB, same recipe base
 * (region+0x8000), same dispatch fields, same PDMA sequence, same operands.
 * The 256-B pair and the descriptor are UNCHANGED, so the h336 control md5
 * gate below still applies.
 *
 * The scheduler-command bytes that change:
 *   rep 0   alloc dword0 0x11800A06 -> A 0x10000A06 (rel=0 alloc=0)
 *                                   | B 0x11000A06 (rel=0 alloc=1)
 *   reps 1..15  append_launch MINUS the whole 12-byte alloc unit (:436-449):
 *           UPDATE_RECIPE_BASE_V2 + NOP + DISPATCH_COMPUTE_ECB_LIST_V3 +
 *           DISPATCH_BARRIER + FENCE_INC
 *   after rep 15  one release-only barrier dword0 0x10800A06 (rel=1 alloc=0),
 *           attempted LAST; GAUDI_RPY_FINAL_RELEASE=0 drops it.
 *
 * Env seams:
 *   GAUDI_RPY_LISTS=builder|vendor (default builder).
 *   GAUDI_RPY_GATE_ONLY=1  open the device, build the program, assert the
 *       byte-gate invariants and exit BEFORE any submit.
 *   GAUDI_RPY_ARM=A|B  the lifecycle arm (default B).
 *   GAUDI_RPY_FINAL_RELEASE=0  omit the trailing release-only barrier.
 *
 * Item 0 pre-card gate (all must pass, no submit made):
 *   [h361 SUPERSEDES (1) and (3) below: the dynamic golden is the captured
 *    production WorkDist list (md5 192dea95005be1fe3093bc014fa630a3), the
 *    static golden is unchanged, and the two-base UPDATE moved the ring pad
 *    BEFORE the unit (GATE4 asserts num_recipe_addrs=2/index1=2, GATE3 asserts
 *    the unit bytes + lead pad + next opcode). The h358 text is kept for
 *    attribution.]
 *   (1) the builder 256-B ECB pair md5 equals the h336 measured control
 *       (dyn 6bc6ce121be9f26a82aad20f1ca1279f, sta 5bcb4b319ec936eed199f37bddffd757)
 *       and equals the GOLDEN bytes;
 *   (2) rep 0 carries exactly one opcode-6 unit whose dword0 equals the ARM's
 *       word, and the DECODE matches the arm's row: opcode 6, cg =
 *       index_in_scheduler, target 5, rel 0, alloc = the arm's bit, b2b 0,
 *       ngrp 1; reps 1..15 contain neither an alloc-barrier opcode (6) nor the
 *       bytes 06 0a 80 11;
 *   (3) [h351 CORRECTED] at the live ring offset the 12 bytes at the unit's
 *       own offset are exactly the arm's dword0 | 00 00 00 00 | 01 00 00 00,
 *       and whatever follows is either nothing (pad=0) or the 4-byte ring-pad
 *       NOP 0x00000005. The span delta is a diagnostic only.
 *
 * Live arm (Item 1, a SEPARATE granted slot -- do not run here): one submit of
 * the whole program, one scal_completion_group_wait(cg, target+N), then re-read
 * C (must still be 1536.0) and MME_CTRL (must move off 0xc27ffe00). The CB is
 * dense fp16 (h289 descriptor); the shipped blk128 body is Q4_0 -- not the same
 * math (the MME has no 4-bit dtype).
 *
 * argv[1] bus id (default 0000:01:00.0)
 * argv[2] image (default /tmp/h349probe/h349_base.bin; h340_base.bin copy)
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

/* form A: N dispatches per SO-set allocation (mme-code-research.md 11.86.3). */
#ifndef FORM_A_REPS
#define FORM_A_REPS 16u
#endif
/* h475 N-sweep: the RUNTIME dispatch count (GAUDI_RPY_REPS, 1..FORM_A_REPS).
 * Unset -> FORM_A_REPS, so the h470/h361 arm bytes and control flow are
 * unchanged. Only the number of identical form-A reps in the list varies;
 * rep0 (the (1,0) alloc) and the single target+N wait are the same bytes. */
static unsigned g_reps = FORM_A_REPS;
static unsigned g_tiles = 1;   /* h495 arm C: descriptors per static ECB list */
/* h495 arm C2: shift EVERY descriptor's C base by g_ctile_base*C_TILE_BYTES.
 * tiles=1 + C_TILE=1 isolates "a C base at +0x40000 loses a quarter" from
 * "two descriptors in one list lose a quarter" -- the store-geometry question. */
static unsigned g_ctile_base = 0;
/* h495 arm C3: reverse the descriptor->C-slice mapping. If the SECOND entry
 * loses a quarter either way the loss follows list position; if the HIGH
 * address loses either way it follows the store map. */
static unsigned g_swap = 0;
/* h495 arm C4: every descriptor writes the SAME C slice. Is the quarter loss a
 * property of co-issued stores, or of two DIFFERENT destinations? */
static unsigned g_same = 0;
/* h495 arm C5: the `yield` bit on every static-desc entry except the last. If
 * the quarter loss is the engine pipelining two stores through four output
 * ports, yielding between entries makes them serial and the loss should go. */
static unsigned g_yield = 0;
/* h495 arm D: publish a TWO-CHUNK static ECB list -- one descriptor per 256-B
 * chunk, chunk 1 at STA_OFF+0x100 pointing at the second CB (0xC20) -- and
 * dispatch with static_ecb_list_eng_offset = 1 (chunks, not bytes).  The
 * per-chunk bit `single_static_chunk` is arm D's one variable:
 * GAUDI_RPY_SSC=0 (the plan's value) or 1 (the value Intel's own builder
 * computes, sched_pkts.cpp:53-55, for a one-chunk per-engine offset). */
static unsigned g_eng2 = 0;
static unsigned g_ssc  = 0;   /* single_static_chunk when g_eng2 */
/* h505 arm E2: insert ONE extra 12-B ALLOC_BARRIER_V2 unit with
 * (rel,alloc) = (0,0) -- the header's "allots/frees no SO set" barrier
 * (gaudi2_arc_sched_packets.h:611) -- immediately AFTER rep0's (1,0) unit.
 * Per §11.104.0(b) there is no SO_SET_ALLOC opcode in the SCHED enum
 * (gaudi2_arc_sched_packets.h:24-36), so the plan's "explicit SO_SET_ALLOC
 * ahead of the (0,0) barrier" is implemented as its decomposed form: the
 * existing (1,0) unit supplies the SO set (the "explicit alloc"), and the
 * inserted (0,0) unit is the barrier that carries neither alloc nor free.
 * One new access vs arm B: the (0,0) barrier packet. Never run before E1/E3:
 * bare (0,0) (h351 arm A) and (1,1) (arm C) both faulted (§11.87). */
static unsigned g_e2zb     = 0;
static unsigned g_e2zb_off = 0;   /* where the (0,0) unit's dword0 landed */

/* DCORE0_MME_QM_ARC_DCCM: the group-0 QMAN carrying the CB (h288). */
#define QMAN_BASE 0x1000007FFC0C0000ull

/* h358 completion-side window. CFG_BASE is gaudi2.h:20; the QMAN_BASE above is
 * CFG_BASE + 0x40C0000, which is the proven absolute form for rd(). */
#define CFG_BASE        0x1000007FF8000000ull
#define SM_GLBL_DELTA   0x1E000ull     /* mmDCORE0_SYNC_MNGR_GLBL_BASE - mmDCORE0_SYNC_MNGR_OBJS_BASE */
#define SM_CQ_PI_0      0x350ull       /* mmDCORE0_SYNC_MNGR_GLBL_CQ_PI_0 - base; 64 x u32 */
#define CQPI_WORDS      64u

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
/* h495 arm C: descriptors per static ECB list.  Each tile owns one CB at
 * CB_AOFF + i*CB_STRIDE and one C slice at C_OFF + i*C_TILE_BYTES.  With the
 * legacy shape (dimW 512 x dimK 256 f16) one dispatch writes 131072 elements =
 * 0x40000 B, so the 0x80000-byte C buffer holds exactly two tiles. */
#define MAX_TILES      2u
#define CB_STRIDE      0x400u
#define C_TILE_BYTES   0x40000u

/* h361: the WorkDist's DMA source offset, the anchored image's DYNAMIC
 * descriptor slot (DYN_OFF + 12), read exactly as CB_AOFF is. The captured
 * production WorkDist list (h267 g0_0_dynamic.bin / h267probe/cap) carries
 * 0x00000000 there, and that value makes this emitter reproduce the captured
 * vendor list byte for byte. Source: gaudi2_arc_eng_packets.h:1054
 * (eng_arc_cmd_sched_dma_t.addr_offset). */
#define DYN_BLOB_AOFF 0x0u

/* h361: ARC_FW_IDX_DYNAMIC_ADDR_BASE = 0x2, the recipe-base index the
 * WorkDist's sched_dma resolves through (gaudi2_arc_host_packets.h:110). The
 * host packet header is not staged for this probe, so the sourced value is
 * transcribed here, exactly as the ECB_CMD_* enums are. */
#define DYN_ADDR_BASE_IDX 2u

/* ECB list geometry (ggml-gaudi ecb namespace) */
#define ECB_CHUNK_SIZE 0x80u
#define ECB_LIST_2CHUNK_SIZE 256u
#define CPU_ID_ALL     0xFEu
#define ECB_CMD_STATIC_DESC_V2 4u
#define ECB_CMD_NOP            1u
#define ECB_CMD_LIST_SIZE      0u
#define ECB_CMD_WD_FENCE_AND_EXE 2u
#define ECB_CMD_SCHED_DMA      3u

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

/* h361: eng_arc_cmd_sched_dma_t -- cmd_type:4 yield:1 addr_index:3 size:10
 * gc_ctxt_offset:14 (gaudi2_arc_eng_packets.h:1054). The WorkDist's DMA that
 * delivers the mme_wd_ctxt_t through ARC_FW_IDX_DYNAMIC_ADDR_BASE. */
static uint32_t ecb_sched_dma_word0(uint32_t addr_index, uint32_t size_bytes,
                                    uint32_t gc_ctxt_offset, bool yield)
{
    return (ECB_CMD_SCHED_DMA & 0xFu) | ((yield ? 1u : 0u) << 4) | ((addr_index & 0x7u) << 5) |
           ((size_bytes & 0x3FFu) << 8) | ((gc_ctxt_offset & 0x3FFFu) << 18);
}

/* h361: eng_arc_cmd_wd_fence_and_exec_t -- cmd_type:4 yield:1 dma_completion:3
 * reserved:19 wd_ctxt_id:3 reserved2:2 (gaudi2_arc_eng_packets.h:1019; "Number
 * of DMAs should complete before the execution can start. Expected value is
 * 1." at :1026-1028). */
static uint32_t ecb_wd_fence_word0(uint32_t wd_ctxt_id, uint32_t dma_completion, bool yield)
{
    return (ECB_CMD_WD_FENCE_AND_EXE & 0xFu) | ((yield ? 1u : 0u) << 4) |
           ((dma_completion & 0x7u) << 5) | ((wd_ctxt_id & 0x7u) << 27);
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

/* h340 -- C transcription of build_dynamic_ecb_list_2chunk (256-B two-chunk).
 * h361: the production DynamicEcbCmdBuf order -- LIST_SIZE, switch_cq NOP,
 * SCHED_DMA{DYNAMIC, 36, off=DYN_BLOB_AOFF}, WD_FENCE_AND_EXEC{dma_completion
 * 1}, pad ("The first command is always WorkDist", recipe_ecb.cpp:250). The
 * emitted 256 B equal the captured vendor WorkDist list byte for byte
 * (h267 g0_0_dynamic.bin, md5 192dea95005be1fe3093bc014fa630a3). */
static uint32_t h340_build_dynamic_2chunk(uint8_t * out)
{
    const uint32_t total = ECB_LIST_2CHUNK_SIZE; /* 256 */
    memset(out, 0, total);
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));
    /* switch_cq NOP at the dynamic list's start (padding 0) */
    put_u32(out, 4, ecb_nop_word(0, /*switch_cq=*/true, 0, false));
    /* the WorkDist's sched_dma: 36 B through recipe base index 2, yielding */
    put_u32(out, 8, ecb_sched_dma_word0(DYN_ADDR_BASE_IDX, /*size=*/36,
                                        /*gc_ctxt_offset=*/0, /*yield=*/true));
    put_u32(out, 12, DYN_BLOB_AOFF);
    /* the WorkDist execution command: waits for the one DMA, yields */
    put_u32(out, 16, ecb_wd_fence_word0(/*wd_ctxt_id=*/0, /*dma_completion=*/1, /*yield=*/true));
    /* filler NOP from +20 to 256 (padding 58) */
    put_pad_nop(out, 20, total, false);
    return total;
}

/* h340 -- C transcription of build_static_ecb_list_2chunk (256-B, one desc).
 * h495 arm C: `tiles` descriptors in the ONE list (native's normal form); each
 * entry is 8 B -- {word0, addr_offset} -- and the switch_cq NOP closes the list
 * after the last one.  tiles == 1 reproduces the h336 control byte for byte. */
static uint32_t h340_build_static_2chunk_n(uint8_t * out, unsigned tiles)
{
    const uint32_t total = ECB_LIST_2CHUNK_SIZE; /* 256 */
    unsigned t;
    memset(out, 0, total);
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));
    for (t = 0; t < tiles; t++) {
        /* {size 768, addr_index 0, addr_offset CB_AOFF + t*stride, cpu CPU_ID_ALL},
         * opcode 5 (h327 zero-nibble overwrite; default is 4) */
        uint32_t w0 = ecb_static_desc_word0(CPU_ID_ALL, CB_LEN, 0,
                                            g_yield != 0u && (t + 1u < tiles));
        w0 = (w0 & ~0xFu) | (5u & 0xFu);
        put_u32(out, 4 + t * 8, w0);
        put_u32(out, 8 + t * 8, CB_AOFF + t * CB_STRIDE);
    }
    /* switch_cq NOP immediately after the last command (padding 0) */
    put_u32(out, 4 + tiles * 8, ecb_nop_word(0, /*switch_cq=*/true, 0, false));
    /* filler NOP to 256 */
    put_pad_nop(out, 8 + tiles * 8, total, false);
    return total;
}

static uint32_t h340_build_static_2chunk(uint8_t * out)
{
    return h340_build_static_2chunk_n(out, 1u);
}

/* h495 arm D: ONE 256-B static chunk holding exactly one descriptor -- the
 * per-engine static list shape (template_structs.h:110-122, one
 * StaticEcbCmdBuf[] entry per physical MME engine, each padded to 256 B and
 * carrying its own LIST_SIZE).  `desc_idx` selects the CB the descriptor
 * pushes: CB_AOFF + desc_idx*CB_STRIDE.  desc_idx == 0 is byte-identical to
 * the h336 golden chunk, so chunk 0 keeps the external anchor. */
static uint32_t h340_build_static_2chunk_one(uint8_t * out, unsigned desc_idx)
{
    const uint32_t total = ECB_LIST_2CHUNK_SIZE; /* 256 */
    memset(out, 0, total);
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));
    uint32_t w0 = ecb_static_desc_word0(CPU_ID_ALL, CB_LEN, 0, /*yield=*/false);
    w0 = (w0 & ~0xFu) | (5u & 0xFu);   /* opcode 5, the h327 zero-nibble form */
    put_u32(out, 4, w0);
    put_u32(out, 8, CB_AOFF + desc_idx * CB_STRIDE);
    put_u32(out, 12, ecb_nop_word(0, /*switch_cq=*/true, 0, false));
    put_pad_nop(out, 16, total, false);
    return total;
}

/* GOLDEN_* = external anchors. h361 changes the DYNAMIC golden: it is now the
 * CAPTURED PRODUCTION WORKDIST LIST (h267 g0_0_dynamic.bin / h267probe/cap),
 * md5 192dea95005be1fe3093bc014fa630a3, byte-identical to what this emitter
 * produces. The h336 SHELL golden (md5 6bc6ce121be9f26a82aad20f1ca1279f) is
 * retained as GOLDEN_DYN_SHELL to prove the anchored image's pristine dynamic
 * slot is still the captured h340 carrier. The STATIC golden is unchanged
 * (md5 5bcb4b319ec936eed199f37bddffd757). Non-circular: both goldens come from
 * measured captures, not from this emitter. */
static const uint8_t GOLDEN_DYN[ECB_LIST_2CHUNK_SIZE] = {
    0x20, 0x00, 0x01, 0x00, 0x01, 0x01, 0x00, 0x00, 0x53, 0x24, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x32, 0x00, 0x00, 0x00, 0x01, 0x74, 0x00, 0x00,
};
static const uint8_t GOLDEN_DYN_SHELL[ECB_LIST_2CHUNK_SIZE] = {
    0x20, 0x00, 0x01, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x7a, 0x00, 0x00,
};
static const uint8_t GOLDEN_STA[ECB_LIST_2CHUNK_SIZE] = {
    0x20, 0x00, 0x01, 0x00, 0x05, 0xfe, 0x00, 0x03, 0x20, 0x08, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00,
    0x01, 0x76, 0x00, 0x00,
};

#define GOLDEN_DYN_MD5 "192dea95005be1fe3093bc014fa630a3"   /* h267 WorkDist list */
#define GOLDEN_STA_MD5 "5bcb4b319ec936eed199f37bddffd757"   /* h336 control      */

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

/* The offset ring_place would land on, without writing: used by the gate to
 * model the stream ring position that the PDMA chunks leave behind. A pad that
 * is shorter than a NOP header still advances the offset (ring_pad_to). */
static unsigned ring_align_for(unsigned off, unsigned align, unsigned pkt)
{
    if (align == 0) align = 256u;
    if ((off % align) + pkt > align) off += align - (off % align);
    return off;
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

/* h358: completion-side witnesses -- ADDED READS ONLY. (a) the host-mapped CG
 * counter (the same u64 scal_completion_group_wait polls, scal_rt.cpp:116 --
 * a positive control on the read path) plus the CG's sm/dcore; (b) the 64-word
 * SYNC_MNGR_GLBL CQ_PI window at sm_base_addr + 0x1E000 + 0x350. */
static uint32_t g_cqpi[3][CQPI_WORDS];
static uint64_t g_cg_ctr[3];

static void witness_cg(int slot, const char *tag, scal_comp_group_handle_t cg,
                       uint64_t cqpi_base)
{
    scal_completion_group_infoV2_t cg2;
    scal_completion_group_info_t cgi;
    memset(&cg2, 0, sizeof(cg2));
    memset(&cgi, 0, sizeof(cgi));
    const int rc2 = scal_completion_group_get_infoV2(cg, &cg2);
    const int rc1 = scal_completion_group_get_info(cg, &cgi);
    g_cg_ctr[slot] = cg2.current_value;
    printf("[cgw] %-6s getinfoV2 rc=%d current_value=%llu dcore=%u sm_base_addr=0x%llx"
           " | V1 rc=%d current_value=%llu index_in_scheduler=%u\n",
           tag, rc2, (unsigned long long)cg2.current_value, cg2.dcore,
           (unsigned long long)cg2.sm_base_addr, rc1,
           (unsigned long long)cgi.current_value, cgi.index_in_scheduler);

    uint32_t b[CQPI_WORDS];
    memset(b, 0, sizeof(b));
    const int rc = (cqpi_base != 0) ? rd(cqpi_base, b, sizeof(b)) : -999;
    for (unsigned i = 0; i < CQPI_WORDS; i++) g_cqpi[slot][i] = b[i];
    printf("[cqpi] %-6s base=0x%llx rc=%d", tag, (unsigned long long)cqpi_base, rc);
    if (slot > 0) {
        unsigned moved = 0;
        for (unsigned i = 0; i < CQPI_WORDS; i++)
            if (g_cqpi[slot][i] != g_cqpi[0][i]) moved++;
        printf(" moved_vs_before=%u", moved);
    }
    printf("\n");
    for (unsigned i = 0; i < CQPI_WORDS; i += 8) {
        printf("[cqpi] %-6s +0x%03X:", tag, (unsigned)(SM_CQ_PI_0 + i * 4u));
        for (unsigned j = 0; j < 8; j++) printf(" %08x", b[i + j]);
        printf("\n");
    }
    if (slot > 0) {
        for (unsigned i = 0; i < CQPI_WORDS; i += 8) {
            printf("[cqpi] %-6s d0@+0x%03X:", tag, (unsigned)(SM_CQ_PI_0 + i * 4u));
            for (unsigned j = 0; j < 8; j++)
                printf(" %+d", (int)((int64_t)b[i + j] - (int64_t)g_cqpi[0][i + j]));
            printf("\n");
        }
        for (unsigned i = 0; i < CQPI_WORDS; i++)
            if (g_cqpi[slot][i] != g_cqpi[0][i])
                printf("[cqpi] %-6s word[%u] +0x%03X before=0x%08x now=0x%08x delta=%d\n",
                       tag, i, (unsigned)(SM_CQ_PI_0 + i * 4u),
                       g_cqpi[0][i], b[i],
                       (int)((int32_t)b[i] - (int32_t)g_cqpi[0][i]));
    }
    fflush(stdout);
}

/* h470 S1 -- THE DESCRIPTOR'S OWN COMPLETION OBJECT. Three ADDED READS of the
 * 4-byte SOB at the descriptor's hardcoded so0Addr, one per witness point
 * (before submit, t = 1 s, t = 5 s), printed next to the CG counter and the
 * CQ_PI window witness_cg reads. Nothing else in the replay changes: the
 * program, the one (1,0) alloc, the 16 dispatches and the one target+16 wait
 * are h361's bytes unchanged.
 *
 * Address: desc so0Addr = 0xFC101000 (h340_replay.c:638, h361_replay.c:1016)
 * is the 32-bit QMAN SO offset; LAUNCH_SO_BASE 0x1000007F00000000 | offset =
 * 0x1000007FFC101000 -- the same absolute form the gaudi-bringup m6_dccm
 * positive control uses for 0x1000007FFC7006D8 (launch SOB read 0x0 -> 0x1).
 *
 * PRE-REGISTERED FALSIFIERS (mme-code-research.md 11.99.4, verbatim):
 *   1. SOB = 16 (one per dispatch, or per engine per dispatch) while the CG
 *      stays at 2 -> the engine signals and the deficit is BETWEEN THE SOB AND
 *      THE LONG-SO COUNTER; the monitor/alloc lane reopens and the "execution
 *      side" reading (11.89) is too broad.
 *   2. SOB = exactly the CG count (2, or 4 for two engines) -> the ENGINE stops
 *      emitting; the completion lane is closed at the engine and the next
 *      document is the FW/micro-arch.
 *   3. SOB = 0 -> the descriptor's SO write NEVER LANDS at 0xFC101000; h327's
 *      refutation (identical address in working and failing arms) was about
 *      equality, not landing, and the production patch path (setSyncObject ->
 *      [desc+0x144]) becomes the lead.
 *   4. A read faults -> INCONCLUSIVE; do not re-run (the documented observer
 *      effect); print no verdict.
 * No fifth verdict exists. */
#define SOB_ADDR 0x1000007FFC101000ull
static uint32_t g_sob[3];
static int      g_sob_rc[3];

/* h495: the QMAN REGISTER window is MME_QM_BASE = 0x1000007FFC0CA000, i.e.
 * QMAN_BASE (0x...C0000, the ARC DCCM base) + 0xA000.  h485's register table
 * paired the right block offsets with the wrong base; every read here uses the
 * block base.  Sources: dcore0_mme_qm_regs.h (mmDCORE0_MME_QM_CQ_STS0_0
 * 0x40CA0F4, _ARB_MST_AVAIL_CRED_0 0x40CA4C0, _ARC_CQ_STS0 0x40CA820). */
#define QMREG 0x1000007FFC0CA000ull
static void witness_regs(const char *tag)
{
    static const struct { const char *n; uint32_t off; } r[] = {
        { "CQ_STS0[0]",      0x0F4u }, { "CQ_STS0[4]",      0x104u },
        { "CQ_CFG1[0]",      0x108u }, { "CQ_CFG1[4]",      0x118u },
        { "ARB_MST_CRED[0]", 0x4C0u }, { "ARB_MST_CRED[1]", 0x4C4u },
        { "ARB_MST_CRED_STS",0x7B0u },
        { "ARC_CQ_IFIFO_STS",0x81Cu }, { "ARC_CQ_STS0",     0x820u },
        { "ARC_CQ_STS1",     0x824u }, { "ARC_CQ_IFIFO_CI", 0x874u },
        { "ARC_CQ_SHADOW_CI",0x865Cu },
    };
    unsigned i;
    printf("[reg] --- %s (MME QMAN window 0x%llx) ---\n", tag, (unsigned long long)QMREG);
    for (i = 0; i < sizeof(r) / sizeof(r[0]); i++) {
        uint32_t v = 0;
        const int rc = rd(QMREG + r[i].off, &v, 4);
        printf("[reg] %-18s +0x%04x = 0x%08x", r[i].n, r[i].off, v);
        if (rc != 0) {
            printf(" READ_FAULT rc=%d\n", rc);
            continue;
        }
        if (strstr(r[i].n, "STS") != NULL && strstr(r[i].n, "IFIFO") == NULL) {
            printf("  credit=%u free=%u inflight=%u",
                   v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu);
        } else if (strncmp(r[i].n, "CQ_CFG1", 7) == 0) {
            printf("  credit_lim=%u max_inflight=%u", v & 0xFFu, (v >> 16) & 0xFFu);
        }
        printf("\n");
    }
    fflush(stdout);
}

static void witness_sob(int slot, const char *tag)
{
    /* h495: read 16 B, not 4 -- two engines signalling to different words (the
     * slave0UseMasterSOAddrPlus4 shape) would be invisible in a 4-byte read. */
    uint32_t v[4] = { 0, 0, 0, 0 };
    int rc = 0, k;
    for (k = 0; k < 4; k++) {
        const int r = rd(SOB_ADDR + 4u * (uint64_t)k, &v[k], 4);
        if (k == 0) rc = r;
    }
    g_sob[slot] = v[0];
    g_sob_rc[slot] = rc;
    printf("[sob] %-6s addr=0x%llx value=0x%08x (%u) | +4=0x%08x +8=0x%08x +12=0x%08x rc=%d\n",
           tag, (unsigned long long)SOB_ADDR, v[0], v[0], v[1], v[2], v[3], rc);
    {
        const char *e = getenv("GAUDI_RPY_REGS");
        if (e != NULL && e[0] != '\0' && e[0] != '0') witness_regs(tag);
    }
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

/* h349 -- the ALLOC_BARRIER_V2 dword0, packed exactly as the header bitfields:
 * opcode(5) | cg(4)<<5 | target(14)<<9 | rel<<23 | alloc<<24 | b2b<<25 | num_eng(4)<<28.
 * h340's per-rep 1/1 unit is 0x11800A06; h349 form A's rep 0 (rel=0 alloc=1) is
 * 0x11000A06; the trailing release-only barrier (rel=1 alloc=0) is 0x10800A06;
 * h351 arm A, the vendor-faithful (rel=0 alloc=0) control, is 0x10000A06.
 *
 * h351 follows mme-code-research.md 11.86.5's documented lifecycle table
 * (gaudi2_arc_sched_packets.h:596-616): (0,0) allots/frees no SO set -- the set
 * is owned by stream/CG creation, and every vendor helper emits this shape;
 * (1,0) allocates and never frees (h349's variable). b2b_exec_with_no_fence
 * (bit 25) stays 0 in BOTH arms: the header documents 0 as "B2B List Execution
 * is FENCED via SM", and setting it here would confound the lifecycle question
 * -- it is the separate source-named successor. */
#define FINAL_RELEASE_DW0 0x10800A06u

/* h351's three lifecycle arms (11.86.5, corrected by the h351 source recon):
 *   A (0,0) -- the vendor TEST harness's shape: allocSoSet=false everywhere
 *              (scal_test_utils.cpp:241-247, scal_test_compute_ecblist.cpp:327).
 *   B (1,0) -- h349 form A: allocated, never freed ("documented residency").
 *   C (1,1) -- the vendor PRODUCTION shape: recipe_launcher.cpp:1403-1449 does
 *              one addAllocBarrierForLaunch(true,true) and then N
 *              addDispatchComputeEcbList -- one command covering the whole
 *              launch. This is the most faithful arm and h340 only ever ran it
 *              per-rep (one dispatch each), never covering N.
 * b2b_exec_with_no_fence (bit 25) stays 0 in every arm: the separate variable. */
#define ARM_A_REL 0u
#define ARM_A_ALLOC 0u
#define ARM_B_REL 0u
#define ARM_B_ALLOC 1u
#define ARM_C_REL 1u
#define ARM_C_ALLOC 1u

static uint32_t alloc_barrier_word(uint32_t cg_index, uint32_t target_value, bool rel, bool alloc,
                                   bool b2b)
{
    return (SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2 & 0x1Fu) |
           ((cg_index & 0xFu) << 5) | ((target_value & 0x3FFFu) << 9) |
           ((rel ? 1u : 0u) << 23) | ((alloc ? 1u : 0u) << 24) |
           ((b2b ? 1u : 0u) << 25) | (1u << 28);
}

/* The dword0 decode the h351 gate asserts against the arm's table row. */
static void decode_alloc_dw0(uint32_t dw, unsigned *opcode, unsigned *cg, unsigned *target,
                             unsigned *rel, unsigned *alloc, unsigned *b2b, unsigned *ngrp)
{
    *opcode = dw & 0x1Fu;
    *cg     = (dw >> 5)  & 0xFu;
    *target = (dw >> 9)  & 0x3FFFu;
    *rel    = (dw >> 23) & 0x1u;
    *alloc  = (dw >> 24) & 0x1u;
    *b2b    = (dw >> 25) & 0x1u;
    *ngrp   = (dw >> 28) & 0xFu;
}

/* UPDATE_RECIPE_BASE_V2 + its NOP (h340 append_launch :418-435; h361 adds the
 * second base). h361: num_recipe_addrs = 2, index0 = 0 (PATCHING/EXECUTE) and
 * index1 = ARC_FW_IDX_DYNAMIC_ADDR_BASE = 2, both resolving to the same region
 * base. This is the WorkDist's addressing prerequisite: without base 2 the
 * sched_dma's addr_index resolves to zero and the dispatch faults at VA 0 --
 * exactly h327's PMMU page fault / MME AXI error (11.84, 11.91). */
static void append_recipe_nop(uint8_t *P, unsigned *off, unsigned calign,
                              uint64_t recipe_base_dev)
{
    const size_t ao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
    ring_place(P, off, calign, (unsigned)(ao + 16));
    struct sched_arc_cmd_update_recipe_base_v2_t *u =
        (struct sched_arc_cmd_update_recipe_base_v2_t *)(P + *off);
    memset(u, 0, ao + 16);
    u->opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
    u->num_recipe_addrs = 2;
    u->num_engine_group_type = 1;
    u->recipe_base_index0 = 0;
    u->recipe_base_index1 = DYN_ADDR_BASE_IDX;   /* 2 = ARC_FW_IDX_DYNAMIC_ADDR_BASE */
    u->engine_group_type[0] = 0; /* SCHED_GROUP_MME_COMPUTE */
    uint64_t bases[2];
    bases[0] = recipe_base_dev;
    bases[1] = recipe_base_dev;  /* h361: the DYNAMIC base resolves to the same region */
    memcpy(P + *off + ao, bases, sizeof(bases));
    *off += (unsigned)(ao + 16);
    ring_place(P, off, calign, 8);
    put_u32(P, *off, 0x00000025u); *off += 8;
}

/* The whole 12-byte alloc unit (h340 append_launch :436-449): dword0 + the
 * 4-byte engine-group dword + the 4-byte trailer. `unit_off` reports where the
 * dword0 landed so the gate can read the emitted bytes. Returns the written
 * dword0 (the caller asserts it equals the pre-registered value). */
static uint32_t append_alloc_unit(uint8_t *P, unsigned *off, unsigned calign,
                                  uint32_t cg_index, bool rel, bool alloc, bool b2b,
                                  unsigned *unit_off)
{
    const uint32_t want = alloc_barrier_word(cg_index, 5, rel, alloc, b2b);
    ring_place(P, off, calign, (unsigned)(sizeof(struct sched_arc_cmd_alloc_barrier_v2_t) + 4));
    const unsigned at = *off;
    if (unit_off != NULL) *unit_off = at;
    struct sched_arc_cmd_alloc_barrier_v2_t *a =
        (struct sched_arc_cmd_alloc_barrier_v2_t *)(P + *off);
    memset(a, 0, sizeof(*a));
    a->opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    a->comp_group_index = cg_index;
    a->target_value = 5;          /* h287b/h288: 2 MME engines x 2 + force_order */
    a->rel_so_set = rel ? 1u : 0u;
    a->allocate_so_set = alloc ? 1u : 0u;
    a->b2b_exec_with_no_fence = b2b ? 1u : 0u;   /* h355: dword0 bit 25 */
    a->num_engine_group_type = 1;
    a->engine_group_type[0] = 0;  /* MME */
    *off += (unsigned)sizeof(*a);
    put_u32(P, *off, 0x00000001u); *off += 4;
    uint32_t got;
    memcpy(&got, P + at, 4);
    if (got != want) printf("[rpy] WARN alloc dword0 got=0x%08x want=0x%08x\n", got, want);
    return got;
}

/* DISPATCH_COMPUTE_ECB_LIST_V3 + DISPATCH_BARRIER + FENCE_INC (h340 :450-476). */
static void append_dispatch(uint8_t *P, unsigned *off, unsigned calign, uint32_t region_core)
{
    ring_place(P, off, calign, (unsigned)sizeof(struct sched_arc_cmd_dispatch_compute_ecb_list_t));
    struct sched_arc_cmd_dispatch_compute_ecb_list_t *d =
        (struct sched_arc_cmd_dispatch_compute_ecb_list_t *)(P + *off);
    memset(d, 0, sizeof(*d));
    d->opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
    d->engine_group_type = 0;     /* SCHED_GROUP_MME_COMPUTE */
    /* h495 arm D: a two-chunk static list (one per physical MME engine) is
     * dispatched with an engine offset of ONE 256-B chunk.  The per-chunk bit is
     * the arm's one variable; every other arm keeps the h336 single-chunk form. */
    d->single_static_chunk = g_eng2 ? (g_ssc ? 1u : 0u) : 1u;
    d->single_dynamic_chunk = 1;
    d->static_ecb_list_offset = 1;
    d->static_ecb_list_eng_offset = g_eng2 ? 1u : 0u;
    d->use_gc_nop = 0;
    d->dynamic_ecb_list_addr_256 = (region_core + 0x8400u) >> 8;
    *off += (unsigned)sizeof(*d);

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

/* h349 form A. `with_alloc` selects rep 0's whole alloc unit (the ONLY one in
 * the program); reps 1..N get the unit omitted entirely. `alloc_off` reports
 * the unit's absolute offset in P (NULL when omitted). Byte-identical to h340
 * when with_alloc && rel && alloc. */
static void append_launch_formA(uint8_t *P, unsigned *off, unsigned calign,
                                uint64_t recipe_base_dev, uint32_t region_core,
                                uint32_t cg_index, bool with_alloc,
                                bool rel, bool alloc, bool b2b, unsigned *alloc_off)
{
    append_recipe_nop(P, off, calign, recipe_base_dev);
    if (with_alloc) {
        append_alloc_unit(P, off, calign, cg_index, rel, alloc, b2b, alloc_off);
        if (g_e2zb) {
            /* h505 E2: the (0,0) barrier right after the explicit-alloc unit.
             * Same target 5, same engine group; bits (rel=0, alloc=0), b2b=0. */
            g_e2zb_off = *off;
            const uint32_t zw = append_alloc_unit(P, off, calign, cg_index,
                                                  /*rel=*/false, /*alloc=*/false,
                                                  /*b2b=*/false, NULL);
            printf("[rpy] E2 (0,0) barrier unit at +%u dword0=0x%08x\n", g_e2zb_off, zw);
        }
    }
    append_dispatch(P, off, calign, region_core);
}

/* h495 arm C: a 1-descriptor static list IS the h336 control byte for byte; a
 * multi-descriptor list is deliberately a different shape, so every h336 static
 * golden comparison is meaningful only at tiles == 1.  h495 arm D publishes a
 * 1-descriptor chunk 0 (the list itself is two chunks), so chunk 0 keeps the
 * same anchor. */
static bool sta_bytes_are_golden(const uint8_t *p)
{
    return (g_tiles == 1u || g_eng2) ? (memcmp(p, GOLDEN_STA, sizeof(GOLDEN_STA)) == 0) : true;
}

int main(int argc, char **argv)
{
    const char *busid = (argc > 1) ? argv[1] : "0000:01:00.0";
    const char *img = (argc > 2) ? argv[2] : "/tmp/h349probe/h349_base.bin";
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
    /* h351 ARM SELECTOR (11.86.5 + the source recon): A = (0,0) vendor TEST
     * harness control; B = (1,0) h349 form A; C = (1,1) vendor PRODUCTION
     * shape (one command covering the whole launch). All keep b2b = 0.
     * Default B so the h349 behaviour is unchanged. */
    const char *arm_env = getenv("GAUDI_RPY_ARM");
    if (arm_env == NULL || arm_env[0] == '\0') arm_env = "B";
    if (strcmp(arm_env, "A") != 0 && strcmp(arm_env, "B") != 0 && strcmp(arm_env, "C") != 0) {
        printf("[rpy] STOP: GAUDI_RPY_ARM=%s is not A|B|C (no submit made)\n", arm_env);
        return 1;
    }
    const bool arm_is_a = (strcmp(arm_env, "A") == 0);
    const bool arm_is_c = (strcmp(arm_env, "C") == 0);
    const uint32_t arm_alloc_bits = arm_is_a ? ARM_A_ALLOC : (arm_is_c ? ARM_C_ALLOC : ARM_B_ALLOC);
    const uint32_t arm_rel_bits   = arm_is_a ? ARM_A_REL   : (arm_is_c ? ARM_C_REL   : ARM_B_REL);
    /* h355: GAUDI_RPY_B2B=1 sets dword0 bit 25 (b2b_exec_with_no_fence) on the
     * REP-0 alloc barrier only; the release-only barrier keeps bit 25 = 0 so it
     * stays 0x10800a06. rel/alloc are unchanged from the selected arm. */
    const char *b2b_env = getenv("GAUDI_RPY_B2B");
    const bool b2b_bit = (b2b_env != NULL && strcmp(b2b_env, "1") == 0);
    /* h505 E2: GAUDI_RPY_E2ZB=1 inserts the (0,0) barrier after rep0's alloc
     * unit (see the g_e2zb comment). Requires with_alloc, i.e. arm B/C. */
    {
        const char *zb_env = getenv("GAUDI_RPY_E2ZB");
        if (zb_env != NULL && strcmp(zb_env, "1") == 0) {
            g_e2zb = 1;
            printf("[rpy] E2ZB: rep0 carries the explicit (1,0) alloc unit PLUS a "
                   "(0,0) barrier unit (the decomposed vendor form)\n");
        }
    }
    printf("[rpy] ARM %s: rep0 alloc=%u rel=%u b2b=%u (%s)\n", arm_env, arm_alloc_bits, arm_rel_bits,
           b2b_bit ? 1u : 0u,
           arm_is_a ? "vendor TEST-harness control"
                    : (arm_is_c ? "vendor PRODUCTION shape" : "h349 form A"));
    /* The trailing release-only barrier is attempted LAST by default (the
     * falsifier); GAUDI_RPY_FINAL_RELEASE=0 drops it for the no-release arm. */
    const char *rel_env = getenv("GAUDI_RPY_FINAL_RELEASE");
    const bool do_release = !(rel_env != NULL && strcmp(rel_env, "0") == 0);
    /* h475 N-sweep: the dispatch count. Default 16 (the h470 arm). */
    {
        const char *reps_env = getenv("GAUDI_RPY_REPS");
        if (reps_env != NULL && reps_env[0] != '\0') {
            char *endp = NULL;
            const long v = strtol(reps_env, &endp, 10);
            if (endp == reps_env || *endp != '\0' ||
                v < 1 || v > (long)FORM_A_REPS) {
                printf("[rpy] STOP: GAUDI_RPY_REPS=%s is not 1..%u (no submit made)\n",
                       reps_env, (unsigned)FORM_A_REPS);
                return 1;
            }
            g_reps = (unsigned)v;
        }
        printf("[rpy] dispatch count N=%u (GAUDI_RPY_REPS; default %u)\n",
               g_reps, (unsigned)FORM_A_REPS);
    }
    /* h495 item 2 (arm C): how many DESCRIPTORS sit inside the one static ECB
     * list.  Native's normal form -- recipe_ecb.cpp:369-430, mme_signal_info.cpp
     * :25-34 (signalEn0 on the last descriptor only) -- is N descriptors in one
     * list, one DISPATCH, one barrier.  This probe has carried exactly one per
     * list since h289.  Tiles are laid out CB_AOFF + i*CB_STRIDE, each writing
     * its own 0x40000-byte C slice, so C itself becomes the per-descriptor
     * witness that §11.101/§11.102 wrongly assumed it already was. */
    {
        const char *t_env = getenv("GAUDI_RPY_TILES");
        if (t_env != NULL && t_env[0] != '\0') {
            char *endp = NULL;
            const long v = strtol(t_env, &endp, 10);
            if (endp == t_env || *endp != '\0' || v < 1 || v > (long)MAX_TILES) {
                printf("[rpy] STOP: GAUDI_RPY_TILES=%s is not 1..%u (no submit made)\n",
                       t_env, (unsigned)MAX_TILES);
                return 1;
            }
            g_tiles = (unsigned)v;
        }
        {
            const char *cb_env = getenv("GAUDI_RPY_C_TILE");
            if (cb_env != NULL && cb_env[0] != '\0') {
                char *endp = NULL;
                const long v = strtol(cb_env, &endp, 10);
                if (endp == cb_env || *endp != '\0' || v < 0 || v > 1) {
                    printf("[rpy] STOP: GAUDI_RPY_C_TILE=%s is not 0..1 (no submit made)\n", cb_env);
                    return 1;
                }
                g_ctile_base = (unsigned)v;
            }
        }
        {
            const char *sm_env = getenv("GAUDI_RPY_SAME");
            if (sm_env != NULL && sm_env[0] != '\0' && sm_env[0] != '0') g_same = 1;
            {
                const char *yl_env = getenv("GAUDI_RPY_YIELD");
                if (yl_env != NULL && yl_env[0] != '\0' && yl_env[0] != '0') g_yield = 1;
            }
            const char *sw_env = getenv("GAUDI_RPY_SWAP");
            if (sw_env != NULL && sw_env[0] != '\0' && sw_env[0] != '0') g_swap = 1;
        }
        if (g_swap) printf("[rpy] descriptor->C-slice mapping REVERSED (GAUDI_RPY_SWAP)\n");
        if (g_same) printf("[rpy] ALL descriptors write C slice 0 (GAUDI_RPY_SAME)\n");
        printf("[rpy] descriptors per static ECB list=%u (GAUDI_RPY_TILES; default 1)\n", g_tiles);
        if (g_ctile_base != 0u)
            printf("[rpy] C base shifted by %u tile(s) = 0x%x bytes (GAUDI_RPY_C_TILE)\n",
                   g_ctile_base, g_ctile_base * C_TILE_BYTES);
        if (g_tiles != 1u)
            printf("[rpy] NOTE tiles=%u: the h336 STATIC-list goldens below are SKIPPED -- a "
                   "multi-descriptor list is deliberately a different shape (report: %s)\n",
                   g_tiles, "SKIP(tiles>1)");
    }

    /* h495 arm D: two published static chunks, one descriptor each.  This needs
     * two CBs (tiles == 2) because each chunk's descriptor pushes its own CB and
     * each CB writes its own 0x40000-byte C slice. */
    {
        const char *e2 = getenv("GAUDI_RPY_ENG2");
        if (e2 != NULL && e2[0] != '\0' && e2[0] != '0') g_eng2 = 1;
        if (g_eng2) {
            if (g_tiles != MAX_TILES) {
                printf("[rpy] arm D forces GAUDI_RPY_TILES=%u (each chunk needs its own CB)\n",
                       (unsigned)MAX_TILES);
                g_tiles = MAX_TILES;
            }
            {
                const char *ssc = getenv("GAUDI_RPY_SSC");
                if (ssc != NULL && ssc[0] != '\0') g_ssc = (ssc[0] == '0') ? 0u : 1u;
            }
            printf("[rpy] arm D: TWO-CHUNK static list, chunk 1 @ image+0x%x -> CB 0x%x; "
                   "single_static_chunk=%u static_ecb_list_eng_offset=1 (chunks)\n",
                   STA_OFF + ECB_LIST_2CHUNK_SIZE, CB_AOFF + CB_STRIDE, g_ssc);
        }
    }

    /* Item 0's bytes on the C side: emit the builder's 256-B pair card-free and
     * assert it equals the EXTERNAL goldens BEFORE anything touches the device.
     * h361: the dynamic golden is the captured production WorkDist list
     * (h267 g0_0_dynamic.bin); the static golden is the unchanged h336 control.
     * Both are measured captures, not this emitter's output. */
    uint8_t dyn_b[ECB_LIST_2CHUNK_SIZE], sta_b[ECB_LIST_2CHUNK_SIZE];
    uint8_t sta_b1[ECB_LIST_2CHUNK_SIZE];   /* h495 arm D: second engine's chunk */
    h340_build_dynamic_2chunk(dyn_b);
    /* arm D publishes one descriptor per chunk, so chunk 0 is always the
     * single-descriptor golden; every other mode keeps its tile count. */
    h340_build_static_2chunk_n(sta_b, g_eng2 ? 1u : g_tiles);
    memset(sta_b1, 0, sizeof(sta_b1));
    if (g_eng2) h340_build_static_2chunk_one(sta_b1, 1u);
    {
        char md_d[33], md_s[33];
        md5_hex(dyn_b, sizeof(dyn_b), md_d);
        md5_hex(sta_b, sizeof(sta_b), md_s);
        printf("[lst] lists mode=%s\n", mode);
        print_hex("builder dynamic", dyn_b, sizeof(dyn_b));
        print_hex("builder static", sta_b, sizeof(sta_b));
        printf("[lst] builder dynamic md5=%s\n", md_d);
        printf("[lst] builder static  md5=%s\n", md_s);
        const bool gd = strcmp(md_d, GOLDEN_DYN_MD5) == 0;
        const bool gs = (g_tiles == 1u || g_eng2) ? (strcmp(md_s, GOLDEN_STA_MD5) == 0) : true;
        printf("[lst] builder md5 == golden (dyn h267 WorkDist / sta h336 control): dyn=%s sta=%s\n",
               gd ? "MATCH" : "MISMATCH", gs ? "MATCH" : "MISMATCH");
        /* h361 GATE0: decode the emitted WorkDist fields, not just the hash. */
        uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0;
        memcpy(&w0, dyn_b + 0, 4);  memcpy(&w1, dyn_b + 4, 4);
        memcpy(&w2, dyn_b + 8, 4);  memcpy(&w3, dyn_b + 12, 4);
        memcpy(&w4, dyn_b + 16, 4); memcpy(&w5, dyn_b + 20, 4);
        const unsigned s_ai = (w2 >> 5) & 0x7u, s_sz = (w2 >> 8) & 0x3FFu,
                       s_gc = (w2 >> 18) & 0x3FFFu, s_y = (w2 >> 4) & 0x1u;
        const unsigned w_dc = (w4 >> 5) & 0x7u, w_y = (w4 >> 4) & 0x1u;
        const bool wd_ok = (w0 == 0x00010020u) && (w1 == 0x00000101u) &&
                           (w2 == 0x00002453u) && (w3 == DYN_BLOB_AOFF) &&
                           (w4 == 0x00000032u) && (w5 == 0x00007401u) &&
                           (s_ai == DYN_ADDR_BASE_IDX) && (s_sz == 36u) && (s_gc == 0u) &&
                           (s_y == 1u) && (w_dc == 1u) && (w_y == 1u);
        printf("[lst] GATE0 dynamic WorkDist words: 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x "
               "(sched_dma addr_index=%u size=%u gc_ctxt_offset=%u yield=%u; "
               "wd_fence dma_completion=%u yield=%u) -> %s\n",
               w0, w1, w2, w3, w4, w5, s_ai, s_sz, s_gc, s_y, w_dc, w_y,
               wd_ok ? "PASS" : "FAIL");
        if (!gd || !gs || !wd_ok ||
            memcmp(dyn_b, GOLDEN_DYN, sizeof(GOLDEN_DYN)) != 0 ||
            !sta_bytes_are_golden(sta_b)) {
            printf("[rpy] STOP: builder bytes != golden (no submit made)\n");
            return 1;
        }
        printf("[lst] builder 256-B pair == GOLDEN (dyn WorkDist / sta h336) bytes: MATCH\n");
    }

    g_fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, busid);
    printf("[rpy] fd=%d\n", g_fd);
    if (g_fd < 0) return 1;
    struct hl_debug_args m;
    memset(&m, 0, sizeof(m));
    m.op = HL_DEBUG_OP_SET_MODE; m.enable = 1;
    printf("[rpy] setmode %d\n", hlthunk_debug(g_fd, &m));
    fflush(stdout);

    /* h495 arm E: the register block alone.  No scal_init, no buffer, no PDMA,
     * no submit -- the fd and the debug mode are the only device state, so a
     * fault here is attributable to the register window itself and nothing else
     * (§11.103.2 spent a reset learning that lesson with five accesses at once).
     * Usage: GAUDI_RPY_REGS_ONLY=1 ./h495_sob_probe <busid> <img>            */
    {
        const char *e = getenv("GAUDI_RPY_REGS_ONLY");
        if (e != NULL && e[0] != '\0' && e[0] != '0') {
            printf("[rpy] arm E: register block only -- no alloc, no PDMA, no submit\n");
            witness_regs("cold");
            printf("[rpy] arm E done: 0 allocations, 0 submits; closing\n");
            fflush(stdout);
            hlthunk_close(g_fd);
            return 0;
        }
    }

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
        /* non-circular check on the captured CARRIER: its pristine dynamic
         * slot is still the h336 shell (GOLDEN_DYN_SHELL) and its static slot,
         * patched with our 768-B descriptor, is the h336 static control
         * (GOLDEN_STA). h361 does NOT expect the image's dynamic slot to equal
         * the new WorkDist golden -- the builder's chunk is published over it
         * at submit time. */
        uint8_t patched_dyn[256], patched_sta[256];
        memcpy(patched_dyn, src_dyn, 256);
        memcpy(patched_sta, src_sta, 256);
        sd = (sd & ~(0x1FFFu << 16)) | ((CB_LEN & 0x1FFFu) << 16);
        so = CB_AOFF;
        memcpy(patched_sta + 4, &sd, 4);
        memcpy(patched_sta + 8, &so, 4);
        const bool img_dyn = memcmp(patched_dyn, GOLDEN_DYN_SHELL, 256) == 0;
        const bool img_sta = sta_bytes_are_golden(patched_sta);
        const bool img_ok  = img_dyn && img_sta;
        printf("[rpy] anchored image: pristine dynamic == h336 shell=%s, patched static == h336 "
               "control=%s -> %s\n",
               img_dyn ? "MATCH" : "MISMATCH", img_sta ? "MATCH" : "MISMATCH",
               img_ok ? "PASS" : "FAIL");
        if (!img_ok) {
            printf("[rpy] STOP: the anchored image is not the captured h340 carrier (no submit made)\n");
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
        const uint32_t sob32 = 0xFC101000u; /* smsync::sob_addr(0, 0x400) low 32 */
        unsigned n = 0, t;
        /* h495 arm C: one descriptor (and therefore one CB) per tile, each with
         * its own C slice, all referenced from the ONE static ECB list. */
        for (t = 0; t < g_tiles; t++) {
            const unsigned slot = g_same ? 0u
                : ((g_swap && g_tiles > 1u) ? (g_tiles - 1u - t) : t);
            const uint64_t c_va = bio.device_address + C_OFF +
                (uint64_t)(slot + g_ctile_base) * C_TILE_BYTES;
            h289_build_mul_desc(desc, a_va, b_va, c_va, sob32);
            n = h289_build_cb(cb, desc);
            if (n != CB_LEN) { printf("[rpy] STOP: CB %u != %u (no submit made)\n", n, CB_LEN); return 5; }
            /* h495 arm G: what is the 17.4 us fixed cost made of?  Same submit,
             * same static entry, different CB content.  The completion group
             * still advances (alloc + dispatch barrier), so the wall time is the
             * CP/ARC cost of executing THIS buffer; with no command the engine
             * never starts, and with no descriptor it never gets one.        */
            {
                const char *cm = getenv("GAUDI_RPY_CB_MODE");
                const uint32_t nop_pair[2] = { 0u, 0x0A000000u };
                unsigned o;
                if (cm == NULL || cm[0] == '\0') cm = "full";
                if (strcmp(cm, "nocmd") == 0) {
                    memcpy(cb + 8u + H289_DESC_DW * 4u, nop_pair, 8);
                    if (t == 0) printf("[rpy] CB mode=nocmd: 728-B poke, no WREG_32\n");
                } else if (strcmp(cm, "short") == 0) {
                    uint8_t t2[1024];
                    const uint32_t h0 = 8u;
                    const uint32_t h1 = (2u << 24) | ((H289_MME_DESC_REG & 0xFFFFu) << 8);
                    memset(t2, 0, sizeof(t2));
                    memcpy(t2, &h0, 4); memcpy(t2 + 4, &h1, 4);
                    memcpy(t2 + 8, desc, 32);                  /* 32-B descriptor */
                    for (o = 40; o + 8 <= CB_LEN; o += 8) memcpy(t2 + o, nop_pair, 8);
                    memcpy(cb, t2, CB_LEN);
                    if (t == 0) printf("[rpy] CB mode=short: 32-B poke, no WREG_32\n");
                } else if (strcmp(cm, "nop") == 0) {
                    for (o = 0; o + 8 <= CB_LEN; o += 8) memcpy(cb + o, nop_pair, 8);
                    if (t == 0) printf("[rpy] CB mode=nop: no descriptor, no command\n");
                } else if (strcmp(cm, "full") != 0) {
                    printf("[rpy] STOP: GAUDI_RPY_CB_MODE=%s is not full|nocmd|short|nop\n", cm);
                    return 5;
                } else if (t == 0) {
                    printf("[rpy] CB mode=full: 728-B poke + WREG_32 (the baseline)\n");
                }
            }
            memcpy(image + CB_OFF + (size_t)t * CB_STRIDE, cb, n);
            printf("[rpy] tile %u: CB at region+0x%x C=0x%llx ", t, CB_AOFF + t * CB_STRIDE,
                   (unsigned long long)c_va);
            printf("desc va dwords: %08x %08x %08x %08x %08x %08x %08x %08x\n",
                   desc[0x008 / 4], desc[0x00C / 4], desc[0x010 / 4], desc[0x014 / 4],
                   desc[0x018 / 4], desc[0x01C / 4], desc[0x020 / 4], desc[0x024 / 4]);
        }
        printf("[rpy] operands A=0x%llx B=0x%llx C=0x%llx; cb_len=%u; tiles=%u\n",
               (unsigned long long)a_va, (unsigned long long)b_va,
               (unsigned long long)(bio.device_address + C_OFF), n, g_tiles);
        /* h475 ENGAGEMENT PROOF (source-first, before the sweep): decode the
         * sync contract this descriptor actually carries. Source: mme.h:248-286
         * (MmeSyncObject), mme_signal_info.cpp:82-150 (getSignalMask = all
         * outer loops -> one signal per descriptor), :264-272 (soValue=1,
         * soOp=1), :256-263 (slave signaling), mme_descriptor_generator.cpp:
         * 866-874 (a slave SO addr is valid only when signalEnX && slaveSignalEn
         * && slaveXUseSlaveSOAddr). These words come from h289_desc.h:122-127,
         * the same vendor shape h402 uses. */
        {
            const uint32_t s0 = desc[0x140 / 4], v0 = desc[0x148 / 4], v1 = desc[0x150 / 4];
            printf("[sobdesc] dw0@0x140=0x%08x signalMask0=%u signalEn0=%u signalMask1=%u "
                   "signalEn1=%u masterWaitFence=%u slaveSendFence=%u slaveSignalEn=%u "
                   "slave0UseSlaveSO=%u slave1UseSlaveSO=%u slave0UseMasterSO+4=%u "
                   "slave1UseMasterSO+4=%u\n",
                   s0, s0 & 0x3Fu, (s0 >> 6) & 1u, (s0 >> 8) & 0x3Fu, (s0 >> 14) & 1u,
                   (s0 >> 15) & 1u, (s0 >> 16) & 1u, (s0 >> 17) & 1u,
                   (s0 >> 18) & 1u, (s0 >> 19) & 1u, (s0 >> 20) & 1u, (s0 >> 21) & 1u);
            printf("[sobdesc] so0Val@0x148=0x%08x soValue=%u soOp=%u | so1Val@0x150=0x%08x "
                   "soValue=%u soOp=%u\n",
                   v0, v0 & 0x7FFFu, (v0 >> 31) & 1u, v1, v1 & 0x7FFFu, (v1 >> 31) & 1u);
            const uint32_t b0 = desc[0x020 / 4], b1 = desc[0x024 / 4];
            printf("[sobdesc] brains dw @0x020=0x%08x @0x024=0x%08x", b0, b1);
            for (unsigned i = 0; i < 4; i++)
                printf(" %02x(masterEn=%u slaveEn=%u)", (b0 >> (8 * i)) & 0xffu,
                       ((b0 >> (8 * i)) >> 6) & 1u, ((b0 >> (8 * i)) >> 7) & 1u);
            for (unsigned i = 0; i < 4; i++)
                printf(" %02x(masterEn=%u slaveEn=%u)", (b1 >> (8 * i)) & 0xffu,
                       ((b1 >> (8 * i)) >> 6) & 1u, ((b1 >> (8 * i)) >> 7) & 1u);
            printf("\n");
        }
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

    /* h358: pre-submit verification of the completion-side window. The
     * absolute form (CFG_BASE + sm_base_addr + 0x1E000 + 0x350) must read
     * rc=0 BEFORE the first submit; a read fault closes the lane, and no
     * offset is swept. Zero submits are made by this block. */
    uint64_t cqpi_base = 0;
    {
        scal_completion_group_infoV2_t cg2;
        memset(&cg2, 0, sizeof(cg2));
        const int rc2 = scal_completion_group_get_infoV2(cg, &cg2);
        if (rc2 == 0) {
            /* h358 measured on the card: the Gaudi2 runtime returns sm_base_addr
             * ALREADY absolute (0x1000007FFC700000 = CFG_BASE + dcore3's OBJS
             * 0x4700000), while the gaudi3 source builds a bare offset. Accept
             * both: prefix CFG_BASE only when the value is offset-style. */
            uint64_t smb = cg2.sm_base_addr;
            if (smb < CFG_BASE) smb += CFG_BASE;
            cqpi_base = smb + SM_GLBL_DELTA + SM_CQ_PI_0;
        }
        printf("[cqpi] pre-submit getinfoV2 rc=%d dcore=%u sm_base_addr=0x%llx -> base=0x%llx\n",
               rc2, cg2.dcore, (unsigned long long)cg2.sm_base_addr,
               (unsigned long long)cqpi_base);
        uint32_t probe[CQPI_WORDS];
        memset(probe, 0, sizeof(probe));
        const int prc = (cqpi_base != 0) ? rd(cqpi_base, probe, sizeof(probe)) : -999;
        printf("[cqpi] pre-submit probe rc=%d first8:", prc);
        for (unsigned i = 0; i < 8; i++) printf(" %08x", probe[i]);
        printf("\n");
        fflush(stdout);
        if (prc != 0) {
            printf("[rpy] STOP: the completion-side window did not read (rc=%d); no submit made\n",
                   prc);
            scal_destroy(s); hlthunk_close(g_fd); return 7;
        }
    }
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
     * Item 0's THREE assertions, all evaluated on the bytes that would be
     * submitted; a drift stops the run before the first PDMA chunk:
     *   GATE1  the 256-B ECB pair == the h336 measured control (md5 AND bytes);
     *   GATE2  rep 0's alloc dword0 == 0x11000A06 and reps 1..15 carry no
     *          alloc-barrier opcode (6) and none of the bytes 06 0a 80 11;
     *   GATE3  [h351] the 12 bytes at the unit's own offset == the form-A
     *          unit, and the bytes after it are none or the ring-pad NOP.
     * Witness is C + MME_CTRL, never the CQ words. */
    {
        bool ok = true;
        char md[33], mdp[33];
        md5_hex(dyn_b, sizeof(dyn_b), md);
        md5_hex(sta_b, sizeof(sta_b), mdp);
        const bool gd = strcmp(md, GOLDEN_DYN_MD5) == 0;
        const bool gs = (g_tiles == 1u || g_eng2) ? (strcmp(mdp, GOLDEN_STA_MD5) == 0) : true;
        const bool bd = memcmp(dyn_b, GOLDEN_DYN, sizeof(GOLDEN_DYN)) == 0;
        const bool bs = sta_bytes_are_golden(sta_b);
        printf("[lst] GATE builder dyn md5=%s first32:", md);
        for (unsigned i = 0; i < 32; i++) printf(" %02x", dyn_b[i]);
        printf("\n");
        printf("[lst] GATE builder sta md5=%s first32:", mdp);
        for (unsigned i = 0; i < 32; i++) printf(" %02x", sta_b[i]);
        printf("\n");
        printf("[lst] GATE1 builder pair md5==golden: dyn=%s sta=%s; bytes==GOLDEN: dyn=%s sta=%s -> %s\n",
               gd ? "PASS" : "FAIL", gs ? "PASS" : "FAIL", bd ? "PASS" : "FAIL", bs ? "PASS" : "FAIL",
               (gd && gs && bd && bs) ? "PASS" : "FAIL");
        ok &= gd && gs && bd && bs;

        /* h495 arm D: chunk 1 must be the SAME 256-B form with only the
         * descriptor's addr_offset moved to the second CB.  Assert the moved
         * word and byte-identity everywhere else; a typo in the chunk would
         * otherwise look like an engine that refused to run. */
        if (g_eng2) {
            uint32_t c0_w0 = 0, c0_off = 0, c1_w0 = 0, c1_off = 0;
            memcpy(&c0_w0, sta_b + 4, 4);  memcpy(&c0_off, sta_b + 8, 4);
            memcpy(&c1_w0, sta_b1 + 4, 4); memcpy(&c1_off, sta_b1 + 8, 4);
            const bool head1 = memcmp(sta_b, sta_b1, 8) == 0;
            const bool tail1 = memcmp(sta_b + 12, sta_b1 + 12,
                                      ECB_LIST_2CHUNK_SIZE - 12u) == 0;
            const bool c1_ok = head1 && tail1 && (c1_w0 == c0_w0) &&
                               (c0_off == CB_AOFF) && (c1_off == CB_AOFF + CB_STRIDE) &&
                               (c1_off != c0_off);
            printf("[lst] GATE-D chunk0 md5=%s chunk1 first16:", mdp);
            for (unsigned i = 0; i < 16; i++) printf(" %02x", sta_b1[i]);
            printf("\n[lst] GATE-D chunk0 desc_w0=0x%08x cb=0x%x | chunk1 desc_w0=0x%08x cb=0x%x "
                   "(head/tail identical=%u/%u) -> %s\n",
                   c0_w0, c0_off, c1_w0, c1_off, head1 ? 1u : 0u, tail1 ? 1u : 0u,
                   c1_ok ? "PASS" : "FAIL");
            ok &= c1_ok;
        }

        /* h361: the anchored image carries the pristine h336 SHELL in its
         * dynamic slot (the builder's WorkDist chunk is published over it at
         * submit time) and the h336 static control after the descriptor patch. */
        const bool img_dyn = memcmp(image + DYN_OFF, GOLDEN_DYN_SHELL, 256) == 0;
        const bool img_sta = sta_bytes_are_golden(image + STA_OFF);
        printf("[lst] GATE anchored image: dynamic==h336 shell=%s static==h336 control=%s -> %s\n",
               img_dyn ? "PASS" : "FAIL", img_sta ? "PASS" : "FAIL",
               (img_dyn && img_sta) ? "PASS" : "FAIL");
        ok &= img_dyn && img_sta;

        /* ---- the form-A program exactly as the live arm would submit it:
         * the launch is appended AFTER the three PDMA chunk pairs in the same
         * CCB (h340: pi 72/144/216, then the launch starts at 216). Model that
         * ring position card-free so the gate measures the bytes that would
         * actually be submitted, not a 0-based idealisation. ---- */
        static uint8_t prog[CCB_SIZE];
        const unsigned gcalign = si.command_alignment ? si.command_alignment : 256u;
        const unsigned gpsz = (unsigned)(sizeof(struct sched_arc_cmd_pdma_batch_transfer_t) +
            sizeof(((struct sched_arc_cmd_pdma_batch_transfer_t *)0)->batch_params[0]));
        unsigned gstart[FORM_A_REPS], gend[FORM_A_REPS];
        unsigned goff = 0, galloc_off = 0, grel_off = 0;
        uint32_t galloc_dw0 = 0, grel_dw0 = 0;
        for (int c = 0; c < 3; c++) {   /* img-chunk #0, img-chunk #1, operands */
            goff = ring_align_for(goff, gcalign, gpsz); goff += gpsz;
            goff = ring_align_for(goff, gcalign, gpsz); goff += gpsz;
        }
        const unsigned gprog_start = goff;
        const uint32_t gwant_re0 = alloc_barrier_word(cgi.index_in_scheduler, 5,
                                                      arm_rel_bits != 0u, arm_alloc_bits != 0u,
                                                      b2b_bit);
        memset(prog, 0, sizeof(prog));
        for (unsigned r = 0; r < g_reps; r++) {
            gstart[r] = goff;
            append_launch_formA(prog, &goff, gcalign, bir.device_address + 0x8000,
                                bir.core_address, cgi.index_in_scheduler,
                                /*with_alloc=*/r == 0,
                                /*rel=*/(r == 0) && (arm_rel_bits != 0u),
                                /*alloc=*/(r == 0) && (arm_alloc_bits != 0u),
                                /*b2b=*/(r == 0) && b2b_bit,
                                (r == 0) ? &galloc_off : NULL);
            if (r == 0) {
                memcpy(&galloc_dw0, prog + galloc_off, 4);
            }
            gend[r] = goff;
        }
        if (do_release) {
            grel_off = goff;
            grel_dw0 = append_alloc_unit(prog, &goff, gcalign, cgi.index_in_scheduler,
                                         /*rel=*/true, /*alloc=*/false, /*b2b=*/false, NULL);
        }
        const unsigned l0 = gend[0] - gstart[0];
        const unsigned l1 = (g_reps > 1u) ? (gend[1] - gstart[1]) : 0u;   /* h475: N=1 has no rep1 */

        /* diagnostic, not the assertion: the same builder from offset 0. The
         * mandated GATE3 below is measured at the REAL ring position. */
        {
            static uint8_t progz[CCB_SIZE];
            unsigned zo = 0, zs, zl0, zl1;
            memset(progz, 0, sizeof(progz));
            zs = zo;
            append_launch_formA(progz, &zo, gcalign, bir.device_address + 0x8000,
                                bir.core_address, cgi.index_in_scheduler,
                                /*with_alloc=*/true,
                                /*rel=*/arm_rel_bits != 0u,
                                /*alloc=*/arm_alloc_bits != 0u, /*b2b=*/b2b_bit, NULL);
            zl0 = zo - zs;
            zs = zo;
            append_launch_formA(progz, &zo, gcalign, bir.device_address + 0x8000,
                                bir.core_address, cgi.index_in_scheduler,
                                /*with_alloc=*/false, /*rel=*/false, /*alloc=*/false,
                                /*b2b=*/b2b_bit, NULL);
            zl1 = zo - zs;
            printf("[lst] GATE3 diagnostic offset0: rep0=%u rep1=%u delta=%u\n", zl0, zl1, zl0 - zl1);
        }

        /* the emitted spans, recorded for the falsifier ("record the emitted
         * bytes") -- rep0 carries the 12-B alloc unit (and any ring pad it
         * causes), rep1 carries none. */
        printf("[lst] GATE bytes rep0[%u] @%u:", l0, gstart[0]);
        for (unsigned i = 0; i < l0; i++) printf(" %02x", prog[gstart[0] + i]);
        printf("\n");
        if (g_reps > 1u) {
            printf("[lst] GATE bytes rep1[%u] @%u:", l1, gstart[1]);
            for (unsigned i = 0; i < l1; i++) printf(" %02x", prog[gstart[1] + i]);
            printf("\n");
        } else {
            printf("[lst] GATE bytes rep1: SKIP (N=1, no rep1)\n");
        }

        /* rep 0 carries exactly one alloc unit (TWO under E2ZB: the (1,0)
         * explicit alloc + the inserted (0,0) barrier), and the first is the
         * ARM's word. h351 adds the dword0 DECODE (11.86.5): opcode / cg /
         * target / rel / alloc / b2b / ngrp, asserted against the arm's row. */
        unsigned rep0_op6 = 0, op6_dw[2] = {0, 0}, op6_at[2] = {0, 0};
        for (unsigned o = 0; o + 4 <= l0; o += 4) {
            uint32_t dw;
            memcpy(&dw, prog + gstart[0] + o, 4);
            if ((dw & 0x1Fu) == SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2) {
                if (rep0_op6 < 2u) { op6_dw[rep0_op6] = dw; op6_at[rep0_op6] = o; }
                rep0_op6++;
            }
        }
        unsigned d_op = 0, d_cg = 0, d_tgt = 0, d_rel = 0, d_alloc = 0, d_b2b = 0, d_ngrp = 0;
        decode_alloc_dw0(galloc_dw0, &d_op, &d_cg, &d_tgt, &d_rel, &d_alloc, &d_b2b, &d_ngrp);
        const bool dec_ok = (d_op == SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2) &&
                            (d_cg == (cgi.index_in_scheduler & 0xFu)) &&
                            (d_tgt == 5u) &&
                            (d_rel == arm_rel_bits) &&
                            (d_alloc == arm_alloc_bits) &&
                            (d_b2b == (b2b_bit ? 1u : 0u)) &&
                            (d_ngrp == 1u);
        printf("[lst] GATE2 DWORD0 arm=%s decode: opcode=%u cg=%u target=%u rel=%u alloc=%u "
               "b2b=%u ngrp=%u (want opcode=6 cg=%u target=5 rel=%u alloc=%u b2b=%u ngrp=1) -> %s\n",
               arm_env, d_op, d_cg, d_tgt, d_rel, d_alloc, d_b2b, d_ngrp,
               cgi.index_in_scheduler & 0xFu, arm_rel_bits, arm_alloc_bits, b2b_bit ? 1u : 0u,
               dec_ok ? "PASS" : "FAIL");
        /* h505 E2ZB: the SECOND op-6 in rep 0 must be the (0,0) barrier word
         * with the same cg/target and the 01 00 00 00 trailer 8 B later. */
        bool e2_gate = true;
        if (g_e2zb) {
            const uint32_t zwant = alloc_barrier_word(cgi.index_in_scheduler, 5,
                                                      false, false, false);
            uint8_t ztail = 0xAA;
            if (gstart[0] + op6_at[1] + 12u <= gstart[0] + l0)
                ztail = prog[gstart[0] + op6_at[1] + 8u];
            e2_gate = (op6_dw[1] == zwant) && (ztail == 0x01u) &&
                      (op6_at[1] == op6_at[0] + 12u);
            printf("[lst] GATE2-E2 second op6 @+%u dword0=0x%08x (want 0x%08x) trailer=%02x "
                   "(want 01) gap=%u (want 12) -> %s\n",
                   op6_at[1], op6_dw[1], zwant, ztail, op6_at[1] - op6_at[0],
                   e2_gate ? "PASS" : "FAIL");
        }
        const unsigned want_op6 = g_e2zb ? 2u : 1u;
        const bool a2 = (galloc_dw0 == gwant_re0) && (rep0_op6 == want_op6) && dec_ok && e2_gate;
        printf("[lst] GATE2 rep0 alloc dword0=0x%08x (want 0x%08x, opcode6 units=%u/%u); "
               "rep0_len=%u rep1_len=%u span_delta=%u (diagnostic, NOT the assertion) -> %s\n",
               galloc_dw0, gwant_re0, rep0_op6, want_op6, l0, l1, l0 - l1, a2 ? "PASS" : "FAIL");
        ok &= a2;
        printf("[lst] GATE program_start=%u (after 3 PDMA chunk pairs)\n", gprog_start);

        /* reps 1..15 must contain neither alloc-barrier opcode 6 nor h340's
         * 06 0a 80 11 bytes; the scan is over their exact emitted spans. */
        unsigned bad_op = 0, bad_seq = 0, scanned = 0;
        for (unsigned r = 1; r < g_reps; r++) {
            const uint8_t *p = prog + gstart[r];
            const unsigned len = gend[r] - gstart[r];
            scanned += len;
            for (unsigned o = 0; o + 4 <= len; o += 4) {
                uint32_t dw;
                memcpy(&dw, p + o, 4);
                if ((dw & 0x1Fu) == SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2) bad_op++;
            }
            for (unsigned o = 0; o + 4 <= len; o++) {
                if (memcmp(p + o, "\x06\x0a\x80\x11", 4) == 0) bad_seq++;
            }
        }
        const bool a3 = (bad_op == 0 && bad_seq == 0);
        printf("[lst] GATE2 reps1..%u no alloc opcode6=%u no 06 0a 80 11=%u over %u bytes -> %s%s\n",
               (g_reps > 0u) ? g_reps - 1u : 0u, bad_op, bad_seq, scanned, a3 ? "PASS" : "FAIL",
               (g_reps > 1u) ? "" : " (N=1: vacuous)");
        ok &= a3;
        /* ---- GATE3 (h351 CORRECTED): the unit's OWN CONTENT, not a span.
         * At the live ring offset, rep 0's inserted bytes must be exactly the
         * 12-B unit = dword0 | 4 zero bytes (the engine-group dword) | trailer
         * 01 00 00 00. dword0 is the ARM's word: A = 0x10000A06 (alloc 0),
         * B = 0x11000A06 (alloc 1). A 0-BASED span comparison is what made
         * h349 red: at ring offset 216 the dispatch would cross the 256-B
         * command-packet boundary, so ring_pad_to appends a 4-B
         * `05 00 00 00` NOP and the measured span is 16. The NOP is classed
         * as padding here, and is NOT part of the unit. ---- */
        /* ---- h361 GATE4: the WorkDist's addressing prerequisite, asserted on
         * the emitted program. rep 0's first command is UPDATE_RECIPE_BASE_V2
         * with num_recipe_addrs = 2, index0 = 0, index1 = 2 (DYNAMIC), both
         * bases equal to the region recipe base. Without base 2 the sched_dma
         * resolves to VA 0 -- h327's fault (11.84).
         * Layout (this compiler, confirmed on the emitted bytes): the 2-byte
         * recipe_base_indices union packs into the HIGH half of dword0
         * (index0 = bits 16..19, index1 = bits 20..23); engine_group_type[4]
         * follows at +4; recipe_base_addr starts at offsetof = 8. ---- */
        const size_t uao = offsetof(struct sched_arc_cmd_update_recipe_base_v2_t, recipe_base_addr);
        uint32_t u_hdr = 0;
        uint64_t u_b0 = 0, u_b1 = 0;
        memcpy(&u_hdr, prog + gstart[0] + 0, 4);
        memcpy(&u_b0,  prog + gstart[0] + uao, 8);
        memcpy(&u_b1,  prog + gstart[0] + uao + 8, 8);
        const uint32_t u_idxs = (u_hdr >> 16) & 0xFFFFu;
        const unsigned u_op = u_hdr & 0x1Fu, u_n = (u_hdr >> 5) & 0x7u, u_ng = (u_hdr >> 8) & 0xFFu;
        const unsigned u_i0 = u_idxs & 0xFu, u_i1 = (u_idxs >> 4) & 0xFu;
        const uint64_t u_want = bir.device_address + 0x8000;
        const bool u_ok = (u_op == SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2) &&
                          (u_n == 2u) && (u_ng == 1u) && (u_i0 == 0u) &&
                          (u_i1 == DYN_ADDR_BASE_IDX) && (u_b0 == u_want) && (u_b1 == u_want);
        printf("[lst] GATE4 update_recipe words: hdr=0x%08x indices=0x%04x base0=0x%llx "
               "base1=0x%llx (num_recipe_addrs=%u index0=%u index1=%u, want 2/0/2 and both "
               "bases==0x%llx) -> %s\n",
               u_hdr, u_idxs, (unsigned long long)u_b0, (unsigned long long)u_b1,
               u_n, u_i0, u_i1, (unsigned long long)u_want, u_ok ? "PASS" : "FAIL");
        ok &= u_ok;

        /* ---- GATE3 (h351 CORRECTED, adapted to h361's two-base prefix): the
         * unit's OWN CONTENT, not a span. rep 0's inserted bytes must be exactly
         * the 12-B unit = dword0 | 4 zero bytes (the engine-group dword) |
         * trailer 01 00 00 00. dword0 is the ARM's word: A = 0x10000A06
         * (alloc 0), B = 0x11000A06 (alloc 1). h361's longer UPDATE command
         * moves the ring pad BEFORE the unit (8 B: 0x25 = NOP, padding_count 1)
         * so the unit lands at 256 and is immediately followed by the opcode-7
         * dispatch. Assert the unit's bytes, the legal lead pad and the next
         * opcode; the span delta remains a diagnostic only. ---- */
        uint8_t UNIT12[12];
        memset(UNIT12, 0, sizeof(UNIT12));
        memcpy(UNIT12, &gwant_re0, 4);
        UNIT12[8] = 0x01;
        const unsigned unit_len = (unsigned)sizeof(UNIT12);
        const bool unit_ok = (galloc_off + unit_len <= gstart[0] + l0) &&
                             memcmp(prog + galloc_off, UNIT12, unit_len) == 0;
        const unsigned prefix_end = gstart[0] + (unsigned)(uao + 16) + 8;
        const unsigned lead = galloc_off - prefix_end;
        uint32_t leadw0 = 0, leadw1 = 0;
        if (lead >= 8u) {
            memcpy(&leadw0, prog + galloc_off - 8, 4);
            memcpy(&leadw1, prog + galloc_off - 4, 4);
        } else if (lead >= 4u) {
            memcpy(&leadw0, prog + galloc_off - 4, 4);
        }
        const bool lead_ok = (lead == 0u) ||
                             (lead == 8u && leadw0 == 0x00000025u && leadw1 == 0x00000000u);
        const char *leadcls = (lead == 0u)                                  ? "none"
                            : (lead == 8u && leadw0 == 0x00000025u)         ? "ring pad NOP 0x25 + 0"
                            :                                                 "UNEXPECTED";
        uint32_t nextw = 0;
        if (galloc_off + unit_len + 4u <= gstart[0] + l0)
            memcpy(&nextw, prog + galloc_off + unit_len, 4);
        const unsigned next_op = nextw & 0x1Fu;
        /* h505 E2ZB: the (0,0) unit follows the (1,0) unit, so the next opcode
         * is another op-6, not the dispatch; GATE2-E2 above owns its bytes. */
        const bool next_ok = g_e2zb
            ? (next_op == SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2)
            : (next_op == SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3);
        const unsigned next_want = g_e2zb
            ? (unsigned)SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2
            : (unsigned)SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
        const unsigned span = l0 - l1;
        const bool a4 = unit_ok && lead_ok && next_ok;
        printf("[lst] GATE3 unit @%u len=%u bytes:", galloc_off, unit_len);
        for (unsigned i = 0; i < unit_len; i++) printf(" %02x", prog[galloc_off + i]);
        printf(" -> %s\n", unit_ok ? "PASS" : "FAIL");
        printf("[lst] GATE3 lead_pad=%u lead_words=0x%08x 0x%08x class=%s; next_opcode=%u "
               "(want %u) -> %s (span_delta=%u, diagnostic only)\n",
               lead, leadw0, leadw1, leadcls, next_op, next_want,
               (lead_ok && next_ok) ? "PASS" : "FAIL", span);
        ok &= a4;

        /* h495 arm D: prove the SUBMITTED dispatch packet -- not a struct in a
         * header -- carries the arm's two fields.  dword0 bit 14 is
         * single_static_chunk; dword1 = static_ecb_list_offset:16 |
         * static_ecb_list_eng_offset:16, both in 256-B chunks. */
        if (g_eng2) {
            uint32_t d0 = 0, d1 = 0;
            bool found = false;
            for (unsigned o = 0; o + 12u <= l0; o += 4) {
                uint32_t dw;
                memcpy(&dw, prog + gstart[0] + o, 4);
                if ((dw & 0x1Fu) == SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3) {
                    d0 = dw;
                    memcpy(&d1, prog + gstart[0] + o + 4, 4);
                    found = true;
                    break;
                }
            }
            const unsigned ssc_bit = (d0 >> 14) & 1u;
            const unsigned s_off = d1 & 0xFFFFu, e_off = (d1 >> 16) & 0xFFFFu;
            const bool okd = found && (ssc_bit == g_ssc) && (s_off == 1u) && (e_off == 1u);
            printf("[lst] GATE-D submitted dispatch dword0=0x%08x dword1=0x%08x "
                   "(single_static_chunk=%u static_ecb_list_offset=%u eng_offset=%u, want %u/1/1)"
                   " -> %s\n", d0, d1, ssc_bit, s_off, e_off, g_ssc, okd ? "PASS" : "FAIL");
            ok &= okd;
        }
        if (do_release) {
            printf("[lst] GATE release-only barrier at +%u dword0=0x%08x (want 0x%08x) -> %s\n",
                   grel_off, grel_dw0, FINAL_RELEASE_DW0,
                   (grel_dw0 == FINAL_RELEASE_DW0) ? "PASS" : "FAIL");
            ok &= (grel_dw0 == FINAL_RELEASE_DW0);
        } else {
            printf("[lst] GATE release-only barrier disabled (GAUDI_RPY_FINAL_RELEASE=0)\n");
        }
        printf("[lst] GATE program_bytes=%u reps=%u%s\n", goff, g_reps,
               do_release ? " +release" : "");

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
        if (g_eng2) {
            memcpy(image + STA_OFF + ECB_LIST_2CHUNK_SIZE, sta_b1, ECB_LIST_2CHUNK_SIZE);
            printf("[rpy] published static chunk 1 @ image+0x%x (%u B) -> CB 0x%x\n",
                   STA_OFF + ECB_LIST_2CHUNK_SIZE, ECB_LIST_2CHUNK_SIZE, CB_AOFF + CB_STRIDE);
            if (memcmp(image + STA_OFF + ECB_LIST_2CHUNK_SIZE, sta_b1, ECB_LIST_2CHUNK_SIZE) != 0) {
                printf("[rpy] STOP: chunk-1 overwrite did not take (no submit made)\n");
                scal_destroy(s); hlthunk_close(g_fd); return 7;
            }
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
    witness_cg(0, "before", cg, cqpi_base);
    witness_sob(0, "before");

    /* ---- FORM A (11.86.3): ONE allocate (rep 0), N dispatches with NO
     * per-rep alloc/release, ONE host wait for target+N. ---- */
    const unsigned calign = si.command_alignment ? si.command_alignment : 256u;
    unsigned rep_start[FORM_A_REPS], rep_end[FORM_A_REPS];
    unsigned rel_off = 0;
    uint32_t rel_dw0 = 0;
    for (unsigned r = 0; r < g_reps; r++) {
        rep_start[r] = off;
        append_launch_formA(P, &off, calign, bir.device_address + 0x8000, bir.core_address,
                            cgi.index_in_scheduler, /*with_alloc=*/r == 0,
                            /*rel=*/(r == 0) && (arm_rel_bits != 0u),
                            /*alloc=*/(r == 0) && (arm_alloc_bits != 0u),
                            /*b2b=*/(r == 0) && b2b_bit, NULL);
        rep_end[r] = off;
    }
    if (do_release) {
        rel_off = off;
        rel_dw0 = append_alloc_unit(P, &off, calign, cgi.index_in_scheduler,
                                    /*rel=*/true, /*alloc=*/false, /*b2b=*/false, NULL);
        printf("[rpy] final release-only barrier at +%u dword0=0x%08x\n", rel_off, rel_dw0);
    }
    {
        unsigned rep0_op6 = 0, d_op = 0, d_cg = 0, d_tgt = 0, d_rel = 0, d_alloc = 0, d_b2b = 0, d_ngrp = 0;
        uint32_t dw0 = 0;
        for (unsigned o = 0; o + 4 <= rep_end[0] - rep_start[0]; o += 4) {
            uint32_t dw;
            memcpy(&dw, P + rep_start[0] + o, 4);
            if ((dw & 0x1Fu) == SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2) rep0_op6++;
        }
        memcpy(&dw0, P + rep_start[0] + 24, 4);   /* prelude is 24 B; unit follows */
        decode_alloc_dw0(dw0, &d_op, &d_cg, &d_tgt, &d_rel, &d_alloc, &d_b2b, &d_ngrp);
        printf("[rpy] ARM %s submitted dword0=0x%08x opcode6_units=%u decode: opcode=%u cg=%u "
               "target=%u rel=%u alloc=%u b2b=%u ngrp=%u\n",
               arm_env, dw0, rep0_op6, d_op, d_cg, d_tgt, d_rel, d_alloc, d_b2b, d_ngrp);
    }
    printf("[rpy] form A program %u bytes: %u reps (rep0=%u rep1=%u delta=%d), "
           "rep0 alloc bits=%u, %s; descriptor target region+0x%x\n",
           off, g_reps, rep_end[0] - rep_start[0],
           (g_reps > 1u) ? (rep_end[1] - rep_start[1]) : 0u,
           (g_reps > 1u) ? (int)((rep_end[0] - rep_start[0]) - (rep_end[1] - rep_start[1]))
                         : (int)(rep_end[0] - rep_start[0]),
           arm_alloc_bits,
           do_release ? "release-only 0x10800a06 LAST" : "no final release",
           CB_AOFF);
    fflush(stdout);

    /* h627: dump the WHOLE submitted command buffer -- the three PDMA chunk
     * pairs (6 x 36 B = 216 B) followed by the launch and its release-only
     * barrier.  `P` is the command-buffer host address; `off` is its length. */
    if (getenv("GAUDI_RPY_DUMP") != NULL) {
        unsigned di;
        printf("[rpy] program hex (%u B):", off);
        for (di = 0; di < off; di++) printf(" %02x", P[di]);
        printf("\n");
    }
    fflush(stdout);

    double form_a_wall_ms = -1.0;
    int form_a_wait = -99;
    /* h495 arm A: the native wait.  The vendor contract is one completion-group
     * increment per LAUNCH (recipe_launcher.cpp:400-403 getIncrementedLongSo),
     * never one per dispatch; the program carries two barrier packets.  Default
     * stays g_reps so the h475/h485 arms reproduce byte-for-byte;
     * GAUDI_RPY_WAIT_DELTA=2 is the native target. */
    int wait_delta = (int)g_reps;
    {
        const char *wd = getenv("GAUDI_RPY_WAIT_DELTA");
        if (wd != NULL && wd[0] != '\0') {
            wait_delta = atoi(wd);
            if (wait_delta < 1) wait_delta = 1;
        }
    }
    {
        struct timespec ta0, ta1;
        clock_gettime(CLOCK_MONOTONIC, &ta0);
        rc = scal_stream_submit(st, off, si.submission_alignment);
        /* h495 arm F: time the ENGINE, not the barrier.  The completion group
         * advances per BARRIER (2 per submit), so the CG wait cannot say when N
         * dispatches finished.  The descriptor's SO advances 2 per completed
         * dispatch, so polling it to its cap is the engine's own clock.  The
         * cap observed on this part is 6 dispatches => SOB 12.               */
        {
            const char *e = getenv("GAUDI_RPY_SOB_WAIT");
            if (rc == 0 && e != NULL && e[0] != '\0' && e[0] != '0') {
                const uint32_t want = (2u * g_reps > 12u) ? 12u : 2u * g_reps;
                struct timespec b0, b1;
                uint32_t v = 0;
                double el = 0.0;
                clock_gettime(CLOCK_MONOTONIC, &b0);
                for (;;) {
                    if (rd(SOB_ADDR, &v, 4) != 0) break;
                    if (v >= want) break;
                    clock_gettime(CLOCK_MONOTONIC, &b1);
                    el = (double)(b1.tv_sec - b0.tv_sec) * 1e3 +
                         (double)(b1.tv_nsec - b0.tv_nsec) / 1e6;
                    if (el > 200.0) break;
                }
                clock_gettime(CLOCK_MONOTONIC, &b1);
                el = (double)(b1.tv_sec - b0.tv_sec) * 1e3 +
                     (double)(b1.tv_nsec - b0.tv_nsec) / 1e6;
                printf("[rpy] SOB-WAIT reps=%u want=%u reached=%u elapsed=%.4f ms "
                       "(%.4f ms/dispatch; 2*512*256*256/elapsed = %.2f TFLOPS)\n",
                       g_reps, want, v, el, el / (double)g_reps,
                       6.7108864e7 * (double)g_reps / (el * 1e9));
                fflush(stdout);
            }
        }
        form_a_wait = (rc == 0) ?
            scal_completion_group_wait(cg, target + wait_delta, 5000000) : -99;
        clock_gettime(CLOCK_MONOTONIC, &ta1);
        form_a_wall_ms = (double)(ta1.tv_sec - ta0.tv_sec) * 1e3 +
                         (double)(ta1.tv_nsec - ta0.tv_nsec) / 1e6;
        printf("[rpy] launch submit %d (pi=%u); wait rc=%d (target %d, delta %d); wall=%.4f ms\n",
               rc, off, form_a_wait, target + wait_delta, wait_delta, form_a_wall_ms);
        fflush(stdout);
        if (form_a_wait == 0) target += wait_delta;
    }

    usleep(1000000);
    witness(1, "t=1s");
    witness_cg(1, "t=1s", cg, cqpi_base);
    witness_sob(1, "t=1s");
    usleep(4000000);
    witness(2, "t=5s");
    witness_cg(2, "t=5s", cg, cqpi_base);
    witness_sob(2, "t=5s");

    int w = form_a_wait;
    printf("[rpy] launch wait rc=%d (target %d)\n", w, target);

    /* ---- h351 COUNTER PROBE: how many of the N dispatches retired? The CG
     * counter is monotone, so the highest target that retires is the count.
     * Only probed when the single N-wait failed (the cutoff case); each probe
     * costs at most 100 ms and the loop stops at the first success. This turns
     * "it timed out" into a number, which is what distinguishes h340's rep-6
     * cutoff from any other. ---- */
    int retired = (form_a_wait == 0) ? (int)g_reps : -1;
    if (form_a_wait != 0) {
        for (int k = (int)g_reps; k >= 1; k--) {
            if (scal_completion_group_wait(cg, target + k, 100000) == 0) { retired = k; break; }
        }
        printf("[rpy] CG counter probe: target=%d retired=%d of %u (highest CG target reached)\n",
               target, retired, g_reps);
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
    /* h358 summary: the branch table reads off these three numbers. */
    {
        unsigned m1 = 0, m5 = 0;
        for (unsigned i = 0; i < CQPI_WORDS; i++) {
            if (g_cqpi[1][i] != g_cqpi[0][i]) m1++;
            if (g_cqpi[2][i] != g_cqpi[0][i]) m5++;
        }
        printf("[cgw] summary: current_value before=%llu t1=%llu t5=%llu | "
               "CQ_PI moved before->t1=%u before->t5=%u | t1->t5 counter_delta=%lld\n",
               (unsigned long long)g_cg_ctr[0], (unsigned long long)g_cg_ctr[1],
               (unsigned long long)g_cg_ctr[2], m1, m5,
               (long long)g_cg_ctr[2] - (long long)g_cg_ctr[1]);
        for (unsigned i = 0; i < CQPI_WORDS; i++)
            if (g_cqpi[2][i] != g_cqpi[0][i])
                printf("[cgw] summary: CQ_PI word[%u] +0x%03X before=0x%08x t1=0x%08x t5=0x%08x\n",
                       i, (unsigned)(SM_CQ_PI_0 + i * 4u), g_cqpi[0][i], g_cqpi[1][i],
                       g_cqpi[2][i]);
        fflush(stdout);
    }

    /* h470 S1: the descriptor's own completion count next to the host counter
     * and the CQ producer index. These are the three numbers the four
     * pre-registered branches (11.99.4) read off; the driver parser is the
     * only place a branch is named. */
    printf("[sob] summary: pre=%u t1=%u t5=%u rc=%d cg_pre=%llu cg_t1=%llu cg_t5=%llu "
           "cq_pi_pre=0x%08x cq_pi_t1=0x%08x cq_pi_t5=0x%08x\n",
           g_sob[0], g_sob[1], g_sob[2],
           (g_sob_rc[0] != 0 || g_sob_rc[1] != 0 || g_sob_rc[2] != 0) ? 1 : 0,
           (unsigned long long)g_cg_ctr[0], (unsigned long long)g_cg_ctr[1],
           (unsigned long long)g_cg_ctr[2],
           g_cqpi[0][0], g_cqpi[1][0], g_cqpi[2][0]);
    fflush(stdout);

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
            /* h495 arm C: one line per tile. With tiles > 1 every element must be
             * 1536.0 (no sentinel left); with tiles == 1 tile 0 is the written
             * half and tile 1 must remain untouched sentinel. */
            if (g_tiles > 1u) {
                const unsigned per = n32k / g_tiles;
                for (unsigned t = 0; t < g_tiles; t++) {
                    unsigned ok = 0, sent = 0;
                    for (unsigned i = t * per; i < (t + 1u) * per && i < n32k; i++) {
                        if (h[i] == 0x6600u) ok++;
                        else if (h[i] == 0xBC00u) sent++;
                    }
                    printf("[rpy] tile %u [%u..%u): 1536.0=%u/%u sentinel=%u\n",
                           t, t * per, (t + 1u) * per, ok, per, sent);
                }
            }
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

    /* ---- FORM A price (11.86.3): one submit, one wait, wall/N. ----
     * Falsifier 5 (stale SOB): form A never frees the set, so the SOB is not
     * known to be re-armed -- a wall/N below the engine bound (0.155 us at the
     * 432.5 TFLOPS geometry model) is a stale-SOB underestimate, not a record. */
    {
        const double flops = 2.0 * 512.0 * 256.0 * 256.0; /* 67.108864 MFLOP */
        if (rc == 0 && form_a_wait == 0 && form_a_wall_ms > 0.0) {
            const double per_rep_ms = form_a_wall_ms / (double)g_reps;
            const double tf_per_rep = flops / ((per_rep_ms * 1e-3) * 1e12);
            printf("[rpy] MME form A: reps=%u submit=1 wait=1 wall=%.4f ms wall_per_rep=%.4f ms "
                   "TFLOPS_per_rep=%.4f (2*512*256*256/wall_per_rep)\n",
                   g_reps, form_a_wall_ms, per_rep_ms, tf_per_rep);
            printf("[rpy] MME shape: dimK 256 x dimC 256 x dimW 512, dense fp16 in/out, "
                   "C 131072 f16; TPC same-shape baseline: not measured\n");
            if (per_rep_ms < 0.000155) {
                printf("[rpy] WARN wall/N=%.6f ms is under the 0.000155 ms engine bound "
                       "-- stale-SOB underestimate (falsifier 5), not an engine rate\n",
                       per_rep_ms);
            }
        } else {
            printf("[rpy] MME form A: no completed submit+wait pair (submit rc=%d wait=%d)\n",
                   rc, form_a_wait);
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
