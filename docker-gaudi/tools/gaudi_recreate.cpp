// h272 recreate driver: create and destroy Gaudi backend contexts in a single
// process and report host RSS + the per-device arena state.
//
// h278 extends it with the two-context arm the h272 multi-context cell was
// hand-run for: create context A, create context B on the SAME device/fd, free
// A, then use B (allocate from the shared arena again / re-read its stats) and
// confirm A's free did not release the arena. The arena lives on the device
// object and release_fd_arena refuses while any context (or weight repack
// entry) still points into it.
//
// This is the pre-card half of the h272 "recreate" gate. It uses only the public
// ggml backend surface plus proc addresses the backend registry exposes:
//   ggml_backend_gaudi_arena_stats     void (*)(int * fds, int * chunks, ...)
//   ggml_backend_gaudi_arena_chunks    unsigned long long (*)(int fd)
//   ggml_backend_gaudi_arena_contexts  int (*)(int fd)          [h278, live_contexts]
//   ggml_backend_gaudi_arena_touch     unsigned long long (*)(int fd)
//   ggml_backend_gaudi_device_fd       int (*)(int32_t device)
// `touch` allocates a 256-B table in the device's arena through a throwaway
// dispatch state, so each cycle leaves one arena chunk behind; a correct
// `ggml_backend_gaudi_context::free()` must release it when it was the last
// context (chunks back to 0). With no touch, the row proves context lifecycle
// does not leak host memory.
//
// Usage:
//   gaudi_recreate [cycles=6] [device=0]        # single-context recreate cycle
//   gaudi_recreate --contexts N --free K --use K [--device D]
//       N contexts on one device, all touched; free context K (1-based), keep
//       using the arena through the shared device, then free the rest. K must be
//       in [1, N] and contexts >= 2.
//
// Build (inside the builder image; DEV is the llama.cpp dev checkout, OUT is the
// build_gaudi tree that the card sync ships):
//   g++ -std=c++17 -O2 -o "$OUT/gaudi_recreate" gaudi_recreate.cpp \
//       -I"$DEV/ggml/include" -L"$OUT" -lggml-gaudi -lggml -lggml-base \
//       -pthread -Wl,-rpath,'$ORIGIN'
// Run on the card (build_gaudi is mounted read-only at /mnt/build_gaudi):
//   ./run_device.sh --host <user@card> -- ./gaudi_recreate 6
// Run card-free against the CI stub:
//   GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so ./gaudi_recreate --contexts 2 --free 1 --use 2
//
// Exit 0 = every step matched its expectation (init, touch, the two-context
// guard, and the final arena release). Exit 1 = a failed init or a wrong arena
// state. Exit 2 = usage.

#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef void (*arena_stats_fn)(int *, int *);
typedef unsigned long long (*arena_chunks_fn)(int);
typedef int (*arena_contexts_fn)(int);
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

struct hooks {
    arena_stats_fn    stats;
    arena_chunks_fn   chunks;
    arena_contexts_fn contexts;
    arena_touch_fn    touch;
};

static void report(const char * tag, int cycle, const hooks & h, int fd) {
    int fds = -1;
    int nchunks = -1;
    if (h.stats != nullptr) {
        h.stats(&fds, &nchunks);
    }
    const long rss = proc_status_kb("VmRSS:");
    const long vm  = proc_status_kb("VmSize:");
    const int  live_ctx = (h.contexts != nullptr && fd >= 0) ? h.contexts(fd) : -1;
    std::printf("cycle %d %-16s VmRSS=%ld kB VmSize=%ld kB arena_fds=%d arena_chunks=%d "
                "fd_chunks=%llu live_contexts=%d\n",
                cycle, tag, rss, vm, fds, nchunks,
                h.chunks != nullptr && fd >= 0 ? h.chunks(fd) : 0ULL, live_ctx);
    std::fflush(stdout);
}

static bool expect(const char * step, const char * what, long long got, long long want) {
    if (got != want) {
        std::fprintf(stderr, "gaudi_recreate: %s: %s = %lld, expected %lld\n", step, what, got, want);
        return false;
    }
    return true;
}

// The two-context arm: N contexts share one device/fd and one arena. Freeing one
// must not release the arena while another is alive; the survivors must keep
// allocating from it; the last free releases it.
static int run_two_context(int contexts, int free_one, int use_one, int device, const hooks & h) {
    if (contexts < 2 || contexts > 8) {
        std::fprintf(stderr, "gaudi_recreate: --contexts must be in [2, 8]\n");
        return 2;
    }
    if (free_one < 1 || free_one > contexts || use_one < 1 || use_one > contexts || use_one == free_one) {
        std::fprintf(stderr, "gaudi_recreate: --free/--use must be distinct indices in [1, %d]\n", contexts);
        return 2;
    }

    const int32_t dev_count = ggml_backend_gaudi_get_device_count();
    std::printf("gaudi_recreate: two-context contexts=%d free=%d use=%d device=%d devices=%d\n",
                contexts, free_one, use_one, device, dev_count);
    if (device < 0 || device >= dev_count) {
        std::fprintf(stderr, "gaudi_recreate: no Gaudi device %d\n", device);
        return 1;
    }

    ggml_backend_reg_t reg = ggml_backend_gaudi_reg();
    device_fd_fn       devfd = (device_fd_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_device_fd");
    if (devfd == nullptr || h.stats == nullptr) {
        std::fprintf(stderr, "gaudi_recreate: backend is missing the h272 arena diagnostics\n");
        return 1;
    }
    if (h.contexts == nullptr) {
        // The plan's falsifier: name the proc the arm needs, then stop rather
        // than silently report a partial row.
        std::fprintf(stderr, "gaudi_recreate: no ggml_backend_gaudi_arena_contexts proc — "
                             "the two-context arm needs live_contexts; rebuild the backend (h278) or hand-run\n");
        return 1;
    }
    const int fd = devfd(device);
    std::printf("gaudi_recreate: proc fd=%d hooks: stats=1 chunks=%d contexts=%d touch=%d\n", fd,
                h.chunks != nullptr, h.contexts != nullptr, h.touch != nullptr);
    if (fd < 0) {
        std::fprintf(stderr, "gaudi_recreate: device %d has no usable fd\n", device);
        return 1;
    }
    report("baseline", -1, h, fd);
    if (!expect("baseline", "live_contexts", h.contexts(fd), 0)) {
        return 1;  // a leaked context from a previous step would do this
    }

    ggml_backend_t ctx[8] = { nullptr };
    for (int i = 0; i < contexts; ++i) {
        ctx[i] = ggml_backend_gaudi_init(device);
        if (ctx[i] == nullptr) {
            std::fprintf(stderr, "gaudi_recreate: init %d failed\n", i + 1);
            return 1;
        }
        report("after-init", i + 1, h, fd);
        if (!expect("after-init", "live_contexts", h.contexts(fd), i + 1)) {
            return 1;
        }
    }

    // Every context touches the shared arena once; the chunk is per device.
    for (int i = 0; i < contexts; ++i) {
        if (h.touch != nullptr && h.touch(fd) == 0) {
            std::fprintf(stderr, "gaudi_recreate: arena touch for context %d failed\n", i + 1);
            return 1;
        }
    }
    report("after-touch", contexts, h, fd);
    if (!expect("after-touch", "fd_chunks>0", h.chunks(fd) > 0 ? 1 : 0, 1)) {
        return 1;
    }

    // Free the chosen context. The arena must survive: other contexts share it.
    ggml_backend_free(ctx[free_one - 1]);
    ctx[free_one - 1] = nullptr;
    report("after-free", free_one, h, fd);
    if (!expect("after-free", "live_contexts", h.contexts(fd), contexts - 1)) {
        return 1;
    }
    if (!expect("after-free", "arena kept alive", h.chunks(fd) > 0 ? 1 : 0, 1)) {
        return 1;
    }

    // Use the survivor: allocate from the shared arena again. A release that
    // unmapped the survivors' VAs would be visible here (a fresh chunk would
    // appear where the live one should be reused, or the alloc would fail).
    const unsigned long long nu = h.touch != nullptr ? h.touch(fd) : 1ULL;
    report("after-use", use_one, h, fd);
    if (nu == 0) {
        std::fprintf(stderr, "gaudi_recreate: use(context %d): arena allocation failed after free(context %d)\n",
                     use_one, free_one);
        return 1;
    }
    if (!expect("after-use", "fd_chunks>0", h.chunks(fd) > 0 ? 1 : 0, 1)) {
        return 1;
    }

    // Free the rest; the last free releases the arena.
    int remaining = contexts - 1;
    for (int i = 0; i < contexts; ++i) {
        if (ctx[i] == nullptr) {
            continue;
        }
        ggml_backend_free(ctx[i]);
        ctx[i] = nullptr;
        --remaining;
        report("after-free-rest", i + 1, h, fd);
        if (!expect("after-free-rest", "live_contexts", h.contexts(fd), remaining)) {
            return 1;
        }
    }
    if (!expect("final", "live_contexts", h.contexts(fd), 0)) {
        return 1;
    }
    if (!expect("final", "arena released", h.chunks(fd), 0)) {
        return 1;
    }
    report("final", contexts, h, fd);
    std::printf("gaudi_recreate: PASS (two-context: A/B share the arena; free(A) kept it; free(B) released it)\n");
    return 0;
}

int main(int argc, char ** argv) {
    int  cycles   = 6;
    int  device   = 0;
    int  contexts = 0;
    int  free_one = 0;
    int  use_one  = 0;
    bool two      = false;
    int  positional = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--contexts") == 0 && i + 1 < argc) {
            contexts = std::atoi(argv[++i]);
            two      = true;
        } else if (std::strcmp(argv[i], "--free") == 0 && i + 1 < argc) {
            free_one = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--use") == 0 && i + 1 < argc) {
            use_one = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (argv[i][0] == '-') {
            std::fprintf(stderr, "gaudi_recreate: unknown option %s\n", argv[i]);
            return 2;
        } else if (positional == 0) {
            cycles = std::atoi(argv[i]);
            positional++;
        } else {
            device = std::atoi(argv[i]);
            positional++;
        }
    }

    if (two && use_one == 0) {
        // default the survivor to any context that is not the freed one
        use_one = (free_one == 1) ? 2 : 1;
    }

    const int32_t dev_count = ggml_backend_gaudi_get_device_count();
    std::printf("gaudi_recreate: devices=%d device=%d%s\n", dev_count, device,
                two ? " mode=two-context" : " mode=cycle");
    if (device < 0 || device >= dev_count) {
        std::fprintf(stderr, "gaudi_recreate: no Gaudi device %d (is the card up?)\n", device);
        return 1;
    }

    ggml_backend_reg_t reg = ggml_backend_gaudi_reg();
    hooks h = {
        /* .stats    = */ (arena_stats_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_arena_stats"),
        /* .chunks   = */ (arena_chunks_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_arena_chunks"),
        /* .contexts = */ (arena_contexts_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_arena_contexts"),
        /* .touch    = */ (arena_touch_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_arena_touch"),
    };

    if (two) {
        return run_two_context(contexts, free_one, use_one, device, h);
    }

    // ---- single-context recreate cycle (h272) ----
    device_fd_fn devfd = (device_fd_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gaudi_device_fd");
    if (h.stats == nullptr || devfd == nullptr) {
        std::fprintf(stderr, "gaudi_recreate: backend is missing the h272 arena diagnostics\n");
        return 1;
    }
    const int fd = devfd(device);
    std::printf("gaudi_recreate: proc fd=%d hooks: stats=1 chunks=%d contexts=%d touch=%d\n", fd,
                h.chunks != nullptr, h.contexts != nullptr, h.touch != nullptr);
    report("baseline", -1, h, fd);

    for (int i = 0; i < cycles; ++i) {
        ggml_backend_t b = ggml_backend_gaudi_init(device);
        if (b == nullptr) {
            std::fprintf(stderr, "gaudi_recreate: cycle %d: init failed\n", i);
            return 1;
        }
        if (h.touch != nullptr) {
            const unsigned long long va = h.touch(fd);
            if (va == 0) {
                std::fprintf(stderr, "gaudi_recreate: cycle %d: arena touch failed\n", i);
                return 1;
            }
        }
        report("after-init", i, h, fd);
        ggml_backend_free(b);
        report("after-free", i, h, fd);
        if (h.chunks != nullptr && h.chunks(fd) != 0) {
            std::fprintf(stderr, "gaudi_recreate: cycle %d: %llu arena chunk(s) survived free\n",
                         i, h.chunks(fd));
            return 1;
        }
    }

    report("final", cycles, h, fd);
    std::printf("gaudi_recreate: PASS (%d cycles)\n", cycles);
    return 0;
}
