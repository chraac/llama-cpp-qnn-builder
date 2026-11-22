// h758 item 4 -- card-free (CI stub) round-trip for the chunked DEVICE buft.
//
// The fallback design: a finite get_max_size on the gaudi device buft makes
// ggml's alloc_buffer_n planner (ggml-backend.cpp:57-89) flush planned buffers
// at TENSOR boundaries, allocate N real gaudi buffers and wrap them in a
// multi_buffer (ggml-backend.cpp:150-157). This probe asserts that contract
// directly with a small ceiling (GGML_GAUDI_DEVICE_MAX_ALLOC_MB=4):
//
//   A. below the ceiling  -> exactly ONE real buffer (multi_buffer must not fire)
//   B. above the ceiling  -> a multi_buffer; every tensor->buffer is a real
//                            sub-buffer with a non-NULL get_base, tensor->data
//                            lies inside it, and set->get is byte-exact at
//                            head / mid / tail.
//
// No card, no model. Builds and links against /mnt/build_gaudi only.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// internal symbol (ggml-backend-impl.h); exported from libggml
extern "C" bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer);

static int g_fail = 0;

static void check(bool ok, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::printf("%s: ", ok ? "ok" : "FAIL");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
    if (!ok) {
        ++g_fail;
    }
}

static const size_t T_BYTES = 1024 * 1024;  // 1 MiB per tensor

// one phase: allocate n tensors of 1 MiB in a no_alloc ctx from the device buft
static void phase(const char * label, ggml_backend_buffer_type_t buft, int n, bool expect_multi) {
    std::printf("--- phase %s: %d x 1 MiB = %d MiB, expect %s ---\n",
                label, n, n, expect_multi ? "multi_buffer" : "ONE buffer");

    struct ggml_init_params ip = {
        /*.mem_size   =*/ (size_t) (n + 8) * ggml_tensor_overhead() + 8192,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    check(ctx != nullptr, "%s: ggml_init", label);
    if (ctx == nullptr) {
        return;
    }

    std::vector<ggml_tensor *> ts;
    for (int i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, T_BYTES / sizeof(float));
        char name[32];
        std::snprintf(name, sizeof(name), "h758_%s_%02d", label, i);
        ggml_set_name(t, name);
        ts.push_back(t);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    check(buf != nullptr, "%s: alloc_ctx_tensors_from_buft", label);
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }

    const bool multi = ggml_backend_buffer_is_multi_buffer(buf);
    check(multi == expect_multi, "%s: is_multi_buffer == %d (got %d)", label, (int) expect_multi, (int) multi);

    // distinct real sub-buffers + per-tensor placement
    std::vector<ggml_backend_buffer_t> subs;
    bool place_ok = true;
    for (ggml_tensor * t : ts) {
        check(t->buffer != nullptr, "%s: %s has a buffer", label, t->name);
        check(t->buffer != buf || !expect_multi, "%s: %s binds a real sub-buffer", label, t->name);
        if (t->buffer != nullptr &&
            std::find(subs.begin(), subs.end(), t->buffer) == subs.end()) {
            subs.push_back(t->buffer);
        }
        void * base = t->buffer ? ggml_backend_buffer_get_base(t->buffer) : nullptr;
        const size_t bsz = t->buffer ? ggml_backend_buffer_get_size(t->buffer) : 0;
        const bool inside = base != nullptr && (const char *) t->data >= (const char *) base &&
                            (const char *) t->data + ggml_nbytes(t) <= (const char *) base + bsz;
        if (!inside) {
            place_ok = false;
            check(false, "%s: %s data inside its buffer (base=%p data=%p nbytes=%zu bsz=%zu)",
                  label, t->name, base, t->data, ggml_nbytes(t), bsz);
        }
    }
    check(place_ok, "%s: every tensor->data lies inside a real buffer with a non-NULL get_base", label);
    if (expect_multi) {
        check((int) subs.size() > 1, "%s: split into >1 real sub-buffer (got %zu)", label, subs.size());
        check(ggml_backend_buffer_get_base(buf) == nullptr, "%s: wrapper get_base is NULL", label);
    } else {
        check(subs.size() == 1, "%s: exactly ONE real sub-buffer (got %zu)", label, subs.size());
    }

    // set -> get, whole tensor and head/mid/tail windows
    std::vector<uint8_t> src(T_BYTES), dst(T_BYTES);
    size_t roundtrip_ok = 0, window_ok = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        ggml_tensor * t = ts[i];
        for (size_t b = 0; b < T_BYTES; ++b) {
            src[b] = (uint8_t) (b * 131u + i * 17u + 0x5a);
        }
        std::memset(dst.data(), 0, T_BYTES);
        ggml_backend_tensor_set(t, src.data(), 0, T_BYTES);
        ggml_backend_tensor_get(t, dst.data(), 0, T_BYTES);
        if (std::memcmp(src.data(), dst.data(), T_BYTES) == 0) {
            ++roundtrip_ok;
        }

        const size_t win = 64;
        const size_t offs[3] = { 0, T_BYTES / 2 - win / 2, T_BYTES - win };
        bool w_ok = true;
        for (size_t o : offs) {
            // `data` is the host-side base; `o` is the DEVICE offset. So the
            // host buffer is read/written at [0,win) and compared there.
            for (size_t b = 0; b < win; ++b) {
                src[b] = (uint8_t) (0x11u + b * 7u + o);
            }
            std::memset(dst.data(), 0, win);
            ggml_backend_tensor_set(t, src.data(), o, win);
            ggml_backend_tensor_get(t, dst.data(), o, win);
            if (std::memcmp(src.data(), dst.data(), win) != 0) {
                w_ok = false;
            }
        }
        if (w_ok) {
            ++window_ok;
        }
    }
    check(roundtrip_ok == ts.size(), "%s: whole-tensor set->get byte-exact %zu/%zu", label, roundtrip_ok, ts.size());
    check(window_ok == ts.size(), "%s: head/mid/tail window set->get byte-exact %zu/%zu", label, window_ok, ts.size());

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("GAUDI0");
    if (dev == nullptr) {
        std::printf("FAIL: no GAUDI0 device (stub not loaded? set GGML_GAUDI_FAKE)\n");
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            std::printf("  device[%zu] = %s\n", i, ggml_backend_dev_name(ggml_backend_dev_get(i)));
        }
        return 1;
    }
    std::printf("device: %s\n", ggml_backend_dev_name(dev));

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    check(backend != nullptr, "ggml_backend_dev_init(GAUDI0)");
    if (backend == nullptr) {
        return 1;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t cap = ggml_backend_buft_get_max_size(buft);
    std::printf("buft: %s  get_max_size = %zu B (%.2f MiB)\n",
                ggml_backend_buft_name(buft), cap, cap / 1024.0 / 1024.0);
    check(cap != SIZE_MAX && cap > 0, "get_max_size is finite (>0)");

    // knob sanity: the env value must be what the buft reports
    const char * env = getenv("GGML_GAUDI_DEVICE_MAX_ALLOC_MB");
    if (env != nullptr && env[0] != '\0') {
        const unsigned long long mb = strtoull(env, nullptr, 10);
        check(cap == (size_t) mb * 1024 * 1024, "get_max_size matches GGML_GAUDI_DEVICE_MAX_ALLOC_MB=%s", env);
    }

    // A: 2 MiB <= cap -> one buffer; B: 64 MiB > cap -> multi_buffer
    phase("below", buft, 2, false);
    phase("above", buft, 64, true);

    ggml_backend_free(backend);

    std::printf("RESULT: %s (%d failure%s)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
