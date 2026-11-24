// h868 arm B -- inject scal_init between the vendor test's fd open and its
// first device allocation, WITHOUT touching the vendor test's bytes.
//
// The vendor dma test opens its own fd inside hltests_setup; scal_init claims
// the whole DRAM for FullPool and must run after that open and before the
// first hlthunk_device_memory_alloc (the backend's own ordering:
// gaudi-scal-operands.cpp, scal_init(fd, ":/default.json", &sh, nullptr)).
// An LD_PRELOAD over hlthunk_open is the least-invasive place to do it.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>

typedef int (*hlthunk_open_fn)(int device_name, const char *busid);
typedef int (*scal_init_fn)(int fd, const char *cfg, void **scal, void *fwCfg);

// full copy of struct hl_debug_args (the backend's gaudi-hlthunk-shim.h)
struct hl_debug_args {
    unsigned long long input_ptr;
    unsigned long long output_ptr;
    unsigned       input_size;
    unsigned       output_size;
    unsigned       op;        // 7 = GAUDI_HL_DEBUG_OP_SET_MODE
    unsigned       reg_idx;
    unsigned       enable;    // 1 enter, 0 leave
    unsigned       ctx_id;
};
extern int hlthunk_debug(int fd, struct hl_debug_args * debug);

int hlthunk_open(int device_name, const char *busid) {
    static hlthunk_open_fn real = 0;
    if (!real) {
        real = (hlthunk_open_fn) dlsym(RTLD_NEXT, "hlthunk_open");
    }
    const int fd = real ? real(device_name, busid) : -1;
    static int done = 0;
    if (fd >= 0 && !done) {
        done = 1;
        // h295's order: the device must be in DEBUG MODE before scal_init.
        struct hl_debug_args dbg;
        for (unsigned i = 0; i < sizeof(dbg); i++) ((unsigned char *) &dbg)[i] = 0;
        dbg.op = 7;  // GAUDI_HL_DEBUG_OP_SET_MODE
        dbg.enable = 1;
        const int drc = hlthunk_debug(fd, &dbg);
        fprintf(stderr, "[h868-preload] hlthunk_debug(SET_MODE,1) rc=%d\n", drc);
        void *h = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
        if (!h) {
            fprintf(stderr, "[h868-preload] dlopen libscal.so FAILED: %s\n", dlerror());
            return fd;
        }
        scal_init_fn init = (scal_init_fn) dlsym(h, "scal_init");
        if (!init) {
            fprintf(stderr, "[h868-preload] dlsym scal_init FAILED\n");
            return fd;
        }
        void *sh = 0;
        const int rc = init(fd, ":/default.json", &sh, 0);
        fprintf(stderr, "[h868-preload] scal_init(fd=%d) rc=%d sh=%p\n", fd, rc, sh);
    }
    return fd;
}
