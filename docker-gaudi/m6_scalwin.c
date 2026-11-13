/* h244b: read the QMAN register windows after scal's own init (the path that
 * works), not after the hand-rolled fw_bringup chain. Read-only on top of
 * scal_init; prints named dwords and per-window non-zero counts. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "scal.h"
#include "habanalabs/hlthunk.h"

static int g_fd;

static int rd(uint64_t addr, void *buf, uint32_t n) {
    struct hl_debug_params_read_block p;
    memset(&p, 0, sizeof p);
    p.cfg_address  = addr;
    p.user_address = (uint64_t)(uintptr_t) buf;
    p.size         = n;
    struct hl_debug_args a;
    memset(&a, 0, sizeof a);
    a.input_ptr  = (uint64_t)(uintptr_t) &p;
    a.input_size = sizeof p;
    a.op         = HL_DEBUG_OP_READBLOCK;
    return hlthunk_debug(g_fd, &a);
}

static const struct { uint32_t off; const char * name; } regs[] = {
    { 0xA080, "PQ_PI_0" },          { 0xA090, "PQ_CI_0" },
    { 0xA1B0, "CQ_TSIZE_STS_4" },   { 0xA1C4, "CQ_PTR_LO_STS_4" },
    { 0xA368, "CP_STS_0" },         { 0xA378, "CP_STS_4" },
    { 0xA38C, "CP_CUR_INST_LO_4" }, { 0xA3A0, "CP_CUR_INST_HI_4" },
    { 0xA404, "CP_IN_DATA_LO_4" },  { 0xA418, "CP_IN_DATA_HI_4" },
    { 0xA860, "CQ_IFIFO_CI_0" },    { 0xA870, "CQ_IFIFO_CI_4" },
    { 0xA878, "CQ_CTL_CI_0" },      { 0xA888, "CQ_CTL_CI_4" },
    { 0xB000, "MME_CTRL" },         { 0xB004, "MME_CMD" },
};

static void sample(const char * tag, uint64_t base) {
    printf("[SW] %s base=0x%llx:", tag, (unsigned long long) base);
    for (unsigned i = 0; i < sizeof(regs)/sizeof(regs[0]); i++) {
        if (regs[i].off == 0xB000 && strstr(tag, "tpc")) continue;
        if (regs[i].off == 0xB004 && strstr(tag, "tpc")) continue;
        uint32_t v = 0;
        const int rc = rd(base + regs[i].off, &v, 4);
        printf(" %s=0x%08x%s", regs[i].name, v, rc ? "!" : "");
    }
    printf("\n");
    uint32_t nonzero = 0;
    for (uint32_t off = 0xA000; off < 0xD000; off += 0x1000) {
        uint32_t buf[0x400];
        if (rd(base + off, buf, sizeof buf) != 0) { printf("[SW] %s +0x%x rc!=0\n", tag, off); continue; }
        for (unsigned i = 0; i < sizeof(buf)/4; i++) if (buf[i]) nonzero++;
    }
    printf("[SW] %s non-zero dwords over +0xA000..+0xCFFF: %u\n", tag, nonzero);
    fflush(stdout);
}

int main(int argc, char ** argv) {
    const char * busid = argc > 1 ? argv[1] : "0000:01:00.0";
    const bool do_init = !(argc > 2 && strcmp(argv[2], "raw") == 0);
    g_fd = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, busid);
    printf("[SW] fd=%d init=%d\n", g_fd, (int) do_init);
    if (g_fd < 0) return 1;
    struct hl_debug_args m;
    memset(&m, 0, sizeof m);
    m.op = HL_DEBUG_OP_SET_MODE;
    m.enable = 1;
    printf("[SW] setmode rc=%d\n", hlthunk_debug(g_fd, &m));

    scal_handle_t s = NULL;
    if (do_init) {
        const int rc = scal_init(g_fd, ":/default.json", &s, NULL);
        printf("[SW] scal_init rc=%d handle=%p\n", rc, (void *) s);
        if (rc != 0) { hlthunk_close(g_fd); return 2; }
    }

    sample("tpc0", 0x1000007FFC000000ull);
    sample("mme0", 0x1000007FFC0C0000ull);

    if (s != NULL) {
        printf("[SW] teardown\n");
        scal_destroy(s);
    }
    hlthunk_close(g_fd);
    printf("[SW] done\n");
    return 0;
}
