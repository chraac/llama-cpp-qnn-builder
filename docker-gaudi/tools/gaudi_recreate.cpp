// h272 recreate driver: create and destroy one Gaudi backend context N times in
// a single process and report host RSS + the number of live per-fd arena chunks.
//
// This is the pre-card half of the h272 "recreate" gate. It uses only the public
// ggml backend surface plus four proc addresses the backend registry exposes:
//   ggml_backend_gaudi_arena_stats     void (*)(int * fds, int * chunks)
//   ggml_backend_gaudi_arena_chunks    unsigned long long (*)(int fd)
//   ggml_backend_gaudi_arena_touch     unsigned long long (*)(int fd)
//   ggml_backend_gaudi_device_fd       int (*)(int32_t device)
// `touch` allocates a 256-B table in the fd's arena through a throwaway dispatch
// state, so each cycle leaves exactly one 768 MiB arena chunk behind; a correct
// `ggml_backend_gaudi_context::free()` must release it (chunks back to 0). With
// no touch, the row proves context lifecycle does not leak host memory.
//
// Build (inside the builder image; DEV is the llama.cpp dev checkout, OUT is the
// build_gaudi tree that the card sync ships):
//   g++ -std=c++17 -O2 -o "$OUT/gaudi_recreate" gaudi_recreate.cpp \
//       -I"$DEV/ggml/include" -L"$OUT" -lggml-gaudi -lggml -lggml-base \
//       -pthread -Wl,-rpath,'$ORIGIN'
// Run on the card (build_gaudi is mounted read-only at /mnt/build_gaudi):
//   ./run_device.sh --host <user@card> -- ./gaudi_recreate 6
//
// Exit 0 = every cycle initialized, every touched arena was released, and no
// cycle failed. Exit 1 = init failure or an arena chunk survived free.

#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef void (*arena_stats_fn)(int *, int *);
typedef unsigned long long (*arena_chunks_fn)(int);
typedef unsigned long long (*arena_touch_fn)(int);
typedef int (*device_fd_fn)(int32_t);

static long proc_status_kb(const char * key) {
    FILE * f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return -1;
    }
    char line[256];
    long val = -1;
    const size_t klen = std::strlen(key);
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, key, klen) == 0) {
            val = std::atol(line + klen);
            break;
        }
    }
    std::fclose(f);
    return val;
}

static void report(const char * tag, int cycle, arena_stats_fn stats, arena_chunks_fn chunks, int fd) {
    int fds = -1;
    int nchunks = -1;
    if (stats != nullptr) {
        stats(&fds, &nchunks);
    }
    const long rss = proc_status_kb("VmRSS:");
    const long vm  = proc_status_kb("VmSize:");
    std::printf("cycle %d %-10s VmRSS=%ld kB VmSize=%ld kB arena_fds=%d arena_chunks=%d fd_chunks=%llu\n",
                cycle, tag, rss, vm, fds, nchunks,
                chunks != nullptr && fd >= 0 ? chunks(fd) : 0ULL);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    const int cycles = argc > 1 ? std::atoi(argv[1]) : 6;
    const int device = argc > 2 ? std::atoi(argv[2]) : 0;
    if (cycles <= 0) {
        std::fprintf(stderr, "usage: %s [cycles=6] [device=0]\n", argv[0]);
        return 2;
    }

    const int32_t dev_count = ggml_backend_gaudi_get_device_count();
    std::printf("gaudi_recreate: devices=%d cycles=%d device=%d\n", dev_count, cycles, device);
    if (device < 0 || device >= dev_count) {
        std::fprintf(stderr, "gaudi_recreate: no Gaudi device %d (is the card up?)\n", device);
        return 1;
    }

    ggml_backend_reg_t reg = ggml_backend_gaudi_reg();
    arena_stats_fn  stats  = (arena_stats_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_arena_stats");
    arena_chunks_fn chunks = (arena_chunks_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_arena_chunks");
    arena_touch_fn  touch  = (arena_touch_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_arena_touch");
    device_fd_fn    devfd  = (device_fd_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_device_fd");
    if (stats == nullptr || devfd == nullptr) {
        std::fprintf(stderr, "gaudi_recreate: backend is missing the h272 arena diagnostics\n");
        return 1;
    }
    const int fd = devfd(device);
    std::printf("gaudi_recreate: proc fd=%d hooks: stats=1 chunks=%d touch=%d\n", fd, chunks != nullptr, touch != nullptr);
    report("baseline", -1, stats, chunks, fd);

    for (int i = 0; i < cycles; ++i) {
        ggml_backend_t b = ggml_backend_gaudi_init(device);
        if (b == nullptr) {
            std::fprintf(stderr, "gaudi_recreate: cycle %d: init failed\n", i);
            return 1;
        }
        if (touch != nullptr) {
            const unsigned long long va = touch(fd);
            if (va == 0) {
                std::fprintf(stderr, "gaudi_recreate: cycle %d: arena touch failed\n", i);
                return 1;
            }
        }
        report("after-init", i, stats, chunks, fd);
        ggml_backend_free(b);
        report("after-free", i, stats, chunks, fd);
        if (chunks != nullptr && chunks(fd) != 0) {
            std::fprintf(stderr, "gaudi_recreate: cycle %d: %llu arena chunk(s) survived free\n",
                         i, chunks(fd));
            return 1;
        }
    }

    report("final", cycles, stats, chunks, fd);
    std::printf("gaudi_recreate: PASS (%d cycles)\n", cycles);
    return 0;
}
