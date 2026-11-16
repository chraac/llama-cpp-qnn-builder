// h359 Item 2 -- the GRAPH-path proof for the four live dispatch names.
//
// h354 proved the handlers with a DIRECT descriptor dispatch through
// create_launcher(AUTO). This driver instead builds a real ggml graph, allocates
// it on the GAUDI backend, and calls ggml_backend_graph_compute, so the shipped
// ggml -> supports_op -> gaudi-ops -> launcher path selects the kernel. Under
// GGML_GAUDI_FAKE + GGML_GAUDI_STUB_COMPUTE=1 the mock launcher CPU-computes
// and GGML_GAUDI_DUMP_DESC=1 prints the selected name
// ("[gaudi-desc] mock hdr kernel=<name>"). The absence of
// "gaudi-mock: no CPU compute for kernel <name>" then proves the handler ran.
//
// Shapes (selected from gaudi-ops.cpp / gaudi-q8-kernel-name.h):
//   add_bcast_f32                 ADD a{64,4} + rank-1 b{64}, strict bcast
//   gemv_q4_0_lanes_tok_zw4_csplit MUL_MAT q4_0 w{64,4} x{64,4}: n_tok=4, nrb=1
//   gemv_q8_0_lanes_bc            MUL_MAT q8_0 w{64,4} x{64,1}: decode, nrb=1
//   gemv_q6_k_tok4_uj2            MUL_MAT q6_k w{256,4} x{256,4}: K%256==0, n_tok=4
//
// No card: every buffer is the stub's host-backed "device" memory.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include <cstdio>
#include <vector>

static int g_failed = 0;

static ggml_context * mk_ctx() {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, /*no_alloc=*/ true };
    return ggml_init(ip);
}

static void fill_f32(ggml_tensor * t, float base) {
    std::vector<float> v(ggml_nelements(t));
    for (size_t i = 0; i < v.size(); i++) {
        v[i] = base + 0.125f * (float) (i % 7);
    }
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
}

static void zero_tensor(ggml_tensor * t) {
    std::vector<unsigned char> z(ggml_nbytes(t), 0);
    ggml_backend_tensor_set(t, z.data(), 0, z.size());
}

static void report(const char * label, const char * shape, bool supports, enum ggml_status st) {
    const bool ok = supports && st == GGML_STATUS_SUCCESS;
    std::printf("[H359 GRAPH] case=%s %s supports=%d status=%s -> %s\n", label, shape, supports ? 1 : 0,
                st == GGML_STATUS_SUCCESS ? "SUCCESS" : (st == GGML_STATUS_FAILED ? "FAILED" : "ERROR"),
                ok ? "PASS" : "FAIL");
    if (!ok) {
        g_failed++;
    }
}

// One graph node, one backend compute; the buffer and the context (which owns
// the graph objects) are freed at the end of each case.
static void case_add_bcast(ggml_backend_t be) {
    ggml_context * ctx = mk_ctx();
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);  // rank-1 broadcast
    ggml_tensor * y = ggml_add(ctx, a, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (buf == nullptr) {
        std::printf("[H359 GRAPH] case=add_bcast_f32 ALLOC FAILED\n");
        g_failed++;
        ggml_free(ctx);
        return;
    }
    fill_f32(a, 1.0f);
    fill_f32(b, -2.0f);
    bool supports = ggml_backend_supports_op(be, y);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    enum ggml_status st = supports ? ggml_backend_graph_compute(be, gf) : GGML_STATUS_FAILED;
    report("add_bcast_f32", "a{64,4}+b{64} rank1", supports, st);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void case_mul_mat(ggml_backend_t be, const char * label, ggml_type wt, int64_t k, int64_t n,
                         int64_t n_tok) {
    ggml_context * ctx = mk_ctx();
    ggml_tensor * w = ggml_new_tensor_2d(ctx, wt, k, n);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (buf == nullptr) {
        std::printf("[H359 GRAPH] case=%s ALLOC FAILED\n", label);
        g_failed++;
        ggml_free(ctx);
        return;
    }
    zero_tensor(w);
    fill_f32(x, 0.5f);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "w{%lld,%lld} x{%lld,%lld} n_tok=%lld", (long long) k,
                  (long long) n, (long long) k, (long long) n_tok, (long long) n_tok);
    bool supports = ggml_backend_supports_op(be, y);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    enum ggml_status st = supports ? ggml_backend_graph_compute(be, gf) : GGML_STATUS_FAILED;
    report(label, shape, supports, st);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_t be = ggml_backend_gaudi_init(0);
    if (be == nullptr) {
        std::printf("[H359 GRAPH] gaudi backend init FAILED\n");
        return 2;
    }
    std::printf("[H359 GRAPH] backend=%s\n", ggml_backend_name(be));

    case_add_bcast(be);
    case_mul_mat(be, "gemv_q4_0_lanes_tok_zw4_csplit", GGML_TYPE_Q4_0, 64, 4, 4);
    case_mul_mat(be, "gemv_q8_0_lanes_bc",              GGML_TYPE_Q8_0, 64, 4, 1);
    case_mul_mat(be, "gemv_q6_k_tok4_uj2",              GGML_TYPE_Q6_K, 256, 4, 4);

    ggml_backend_free(be);
    std::printf("[H359 GRAPH] OVERALL %s\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
