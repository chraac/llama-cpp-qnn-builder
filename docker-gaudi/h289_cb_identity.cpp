/* h289_cb_identity.cpp -- card-free proof (FALSIFIER C) that the CB the card
 * replay will submit is byte-identical to what the tree's own builder emits
 * for the same descriptor.
 *
 *   reference : ggml::gaudi::cb::builder (ggml/src/ggml-gaudi/gaudi-cb.cpp)
 *               p.wreg_bulk(0xB008, desc, 182, barrier::none);
 *               p.wreg32 (0xB004, 0x3FF, barrier::none);
 *               p.align_to(64);
 *   candidate : h289_build_cb() from h289_desc.h -- the exact emitter compiled
 *               into h289_card_mme_replay.c.
 *
 * Descriptor: h289_build_mul_desc() (the bringup build_mul_desc copy) with
 * FIXED sentinel operand VAs so the comparison is reproducible; the card run
 * substitutes the real scal device VAs (only the 8 address-bearing dwords
 * differ). sob32 is the real dcore0 SOB 0x400 value, 0xFC101000.
 */
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>

#include "gaudi-cb.h"
#include "h289_desc.h"

static bool write_file(const char *path, const void *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return false; }
    const bool ok = fwrite(p, 1, n, f) == n;
    fclose(f);
    return ok;
}

int main(int argc, char **argv)
{
    const char *outdir = (argc > 2) ? argv[2] : ".";
    const uint64_t a_va = 0x1001600152040000ull;
    const uint64_t b_va = 0x1001600152060000ull;
    const uint64_t c_va = 0x1001600152080000ull;
    const uint32_t sob32 = 0xFC101000u;

    uint32_t desc[H289_DESC_DW];
    h289_build_mul_desc(desc, a_va, b_va, c_va, sob32);

    ggml::gaudi::cb::builder p;
    p.wreg_bulk(H289_MME_DESC_REG, desc, H289_DESC_DW, ggml::gaudi::cb::barrier::none);
    p.wreg32(H289_MME_CMD_REG, H289_MME_CMD_VAL, ggml::gaudi::cb::barrier::none);
    p.align_to(64);
    const std::vector<uint8_t> &ref = p.bytes();

    uint8_t mine[4096];
    const unsigned n = h289_build_cb(mine, desc);

    printf("[id] desc_dw=%u desc_bytes=%u a=0x%llx b=0x%llx c=0x%llx sob=0x%08x\n",
           H289_DESC_DW, H289_DESC_DW * 4u, (unsigned long long)a_va,
           (unsigned long long)b_va, (unsigned long long)c_va, sob32);
    printf("[id] header dwords: ref %08x %08x | mine %08x %08x\n",
           *(const uint32_t *)&ref[0], *(const uint32_t *)&ref[4],
           *(const uint32_t *)mine, *(const uint32_t *)&mine[4]);
    printf("[id] tail dwords: ref %08x %08x | mine %08x %08x\n",
           *(const uint32_t *)&ref[184 * 4], *(const uint32_t *)&ref[185 * 4],
           *(const uint32_t *)&mine[184 * 4], *(const uint32_t *)&mine[185 * 4]);
    printf("[id] lengths: ref=%zu mine=%u\n", ref.size(), n);

    bool same = (ref.size() == n) && memcmp(ref.data(), mine, n) == 0;
    if (same) {
        printf("[id] RESULT=BYTE_IDENTICAL\n");
    } else {
        size_t bad = 0, first = 0;
        size_t lim = ref.size() < n ? ref.size() : n;
        for (size_t i = 0; i < lim; i++) {
            if (ref[i] != mine[i]) { if (!bad) first = i; bad++; }
        }
        printf("[id] RESULT=MISMATCH diff_bytes=%zu first_at=%zu\n", bad, first);
    }

    /* the same descriptor through the prescribed barrier::eng variant, so the
     * report can name the only delta if the choice is questioned */
    ggml::gaudi::cb::builder q;
    q.wreg_bulk(H289_MME_DESC_REG, desc, H289_DESC_DW, ggml::gaudi::cb::barrier::none);
    q.wreg32(H289_MME_CMD_REG, H289_MME_CMD_VAL, ggml::gaudi::cb::barrier::eng);
    q.align_to(64);
    const std::vector<uint8_t> &eng = q.bytes();
    printf("[id] eng-variant len=%zu bytes_differing_from_ref=%zu (last WREG32 ctl bit 29)\n",
           eng.size(), [&] {
               size_t d = 0;
               for (size_t i = 0; i < eng.size() && i < ref.size(); i++) d += eng[i] != ref[i];
               return d;
           }());

    std::string rp = std::string(outdir) + "/h289_cb_ref.bin";
    std::string mp = std::string(outdir) + "/h289_cb_mine.bin";
    write_file(rp.c_str(), ref.data(), ref.size());
    write_file(mp.c_str(), mine, n);
    /* dump the full CB so the card log's own dump can be compared dword-wise */
    printf("[id] cbdwords:");
    for (size_t i = 0; i < n / 4; i++) printf(" %08x", ((const uint32_t *)mine)[i]);
    printf("\n");
    return same ? 0 : 1;
}
