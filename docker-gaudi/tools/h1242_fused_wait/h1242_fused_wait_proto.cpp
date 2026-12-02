// h1242 -- card-free prototype of the fused wait_idx + program chunk.
//
// REAL: the packet bytes. The wait_idx CB, the partition program CB, the tail
// signal CB and the fused CB are built by the dev tree's own emitters
// (gaudi-cb.cpp's cb::builder and gaudi-tpc-desc.h's tpc::build_program),
// compiled read-only from h:/code/cpp/ml/llama.cpp/ggml/src/ggml-gaudi
// (dev fbc873694; gaudi-launch-hlthunk.cpp is unchanged since ebcf9fa8d1).
//
// MODELLED: the launcher's chunk ledger and push sites. Every push below names
// the gaudi-launch-hlthunk.cpp line it re-states. Nothing here touches a
// device, an ELF, or the dev tree.
//
// Usage: h1242_fused_wait_proto.exe [--write-golden]
//   exit 0 = every check PASS; 1 = a check FAILED.

#include "gaudi-cb.h"
#include "gaudi-tpc-desc.h"

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4201)  // nameless struct/union in the vendored uapi header
#endif
#include "vendor/gaudi2_packets.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ggml::gaudi;

namespace {

constexpr uint32_t kTpcExecute = tpc::tpc_execute;  // gaudi-tpc-desc.h:65

// ---------------------------------------------------------------------------
// 1. the chunk ledger -- the launcher's counters, re-stated
// ---------------------------------------------------------------------------
struct chunk_rec {
    uint64_t               va;
    uint32_t               size;
    uint32_t               qid;
    std::vector<uint8_t>   bytes;  // prototype-only: the golden diff needs them
};

struct ledger {
    std::vector<chunk_rec> chunks;  // batch_chunks_ (:3052) -> g_l10.chunks (:5271)
    uint64_t chunks_all_      = 0;  // :3825, :3840
    uint64_t pub_chunks_      = 0;  // :4009
    uint64_t wait_chunks_     = 0;  // :4830 (separately pushed wait chunks)
    uint64_t sig_tail_chunks_ = 0;  // :4772
    uint64_t behalf_chunks_   = 0;  // :4832, :1970
    uint64_t data_blocks_     = 0;  // batch_push_data (:3922) -- NOT a counted chunk
    uint64_t fused_built      = 0;  // prototype-only
    uint64_t arena_off        = 0;
    uint64_t data_off         = 0;

    static constexpr uint64_t kArenaVa = 0x7FFD000000ull;  // arena_sram_va_ stand-in
    // prototype: data blocks get their own base so their VAs (embedded in the
    // wait half as tensor[1]) do not depend on the chunk push order -- the
    // launcher shares one arena, but the identity claim is about packet bytes
    static constexpr uint64_t kDataVa = 0x7FFC000000ull;

    uint64_t op_chunks() const { return chunks_all_ - pub_chunks_ - wait_chunks_; }  // :775

    // batch_push (:3813-3828): a counted chunk. On the arena path every push
    // goes through arena_push_keyed (:3862), which records a batch_chunks_ entry
    // on a hit (:3885) AND on a miss (:3908) and counts chunks_all_ (:3840).
    bool batch_push(std::vector<uint8_t> cb, uint32_t qid) {
        chunks.push_back({ kArenaVa + arena_off, (uint32_t) cb.size(), qid, std::move(cb) });
        arena_off += (chunks.back().size + 63) & ~63ull;
        chunks_all_++;
        return true;
    }
    // batch_push_data (:3922-3931) -> arena_push(bytes, n, UINT32_MAX) (:3931)
    // -> arena_push_keyed: the `qid != UINT32_MAX` guards (:3884, :3907) keep it
    // OUT of batch_chunks_, and chunks_all_ is never touched on that path.
    uint64_t batch_push_data(const std::vector<uint32_t> & words) {
        if (words.empty()) {
            return 0;
        }
        const uint64_t va = kDataVa + data_off;
        data_off += (words.size() * 4 + 63) & ~63ull;
        data_blocks_++;
        return va;
    }
};

// the pass's publish bookkeeping (h29): one pending word per queue
struct pass_state {
    std::unordered_map<uint32_t, std::set<uint32_t>> waited;  // batch_waited_ (:1581, :1627)
    std::unordered_map<uint32_t, uint64_t>         pending;   // batch_pub_pending_ (:2825)

    uint64_t pub_take(uint32_t qid) {  // :4022 -- destructive
        const auto it = pending.find(qid);
        if (it == pending.end()) {
            return 0;
        }
        const uint64_t v = it->second;
        pending.erase(it);
        return v;
    }
    void pub_put(uint32_t qid, uint64_t va) { pending[qid] = va; }  // :2016
};

// batch_op_rec: the partitions a launcher op ran on (:1594-1598)
struct op_rec {
    uint32_t              parts = 0;
    std::vector<uint32_t> qids;
    uint64_t              slots = 0;  // mailbox base of the op's completion words
};

// one launch as the ops layer hands it to the launcher (gaudi_launch_desc,
// gaudi-launch.h:151-166 -- note: NO n_tok field)
struct op_spec {
    const char * name;
    uint32_t     parts;  // resolved partition count (parts_hint already applied, :1127)
    uint32_t     items;  // index_space[0]
    uint32_t     cols;   // index_space[1]: n_tok for the GEMV bodies (gaudi-ops.cpp:4734)
    bool         hinted; // d.parts_hint != 0
    uint64_t     kernel_va;
};

constexpr uint64_t kWaitIdxVa = 0x200000000000ull + 0x10000;  // wait_idx ELF (stand-in VA)
constexpr uint64_t kSignalVa  = 0x200000000000ull + 0x14000;  // signal ELF
constexpr uint64_t kMailVa    = 0x300000000000ull;            // mail_va_
constexpr uint64_t kWaitSeqVa = 0x300000001000ull;            // batch_wait_va_
constexpr uint32_t kMailWords = 64;                           // batch_mail_words_ (tensor size only)
constexpr uint32_t kMaxSlots  = 24;                           // batch_max_slots (one word per partition)

// The knob and its gate. The plan says "n_tok == 1 decode passes ONLY". The
// launcher has no n_tok; the pure decode predicate available inside it is
// `parts_hint != 0 && index_space[1] <= 1`: the hint is set at exactly two
// sites -- gaudi-ops.cpp:4718 under q4_blk128 (n_tok == 1 by :1488) and :4805
// under use_splitk, whose split_k requires n_tok > 1 (:4482-4483) unless the
// GGML_GAUDI_Q8 split-K knob forces it -- and both leave index_space[1] = n_tok
// (:4734). `cols <= 1` alone would leak onto the column-split prefill body
// (q4t_split sets dim1 = 1 at every n_tok), which is what plant D shows.
enum class gate_mode { off, hinted_single_col, cols_only /* the leak plant */ };

bool fuse_gate(gate_mode g, const op_spec & d) {
    switch (g) {
        case gate_mode::off:               return false;
        case gate_mode::hinted_single_col: return d.hinted && d.cols <= 1;
        case gate_mode::cols_only:         return d.cols <= 1;  // WRONG: prefill split body leaks
    }
    return false;
}

// the fused-CB variants the golden test discriminates
enum class fusion_variant {
    correct,           // wait half (carry on wd.tensors[3]) ++ program half (EMPTY carry record)
    carry_on_program,  // the plan's literal "the carry on the program half" -- breaks publish-before-spin
    drop_wait,         // a "fusion" that just deletes the wait
    no_eng_barrier,    // wait half's kTpcExecute without the eng barrier
    tid_swap,          // partitions 3 and 4 exchange tid_base (the tooling plant)
};

// ---------------------------------------------------------------------------
// 2. the CB builders -- the launcher's descriptors, byte for byte
// ---------------------------------------------------------------------------

// batch_push_wait_idx's program (:4798-4819). `idx_va` 0 = no index list.
std::vector<uint8_t> build_wait_idx_cb(uint64_t idx_va, uint32_t idx_n, uint64_t carry, uint32_t so_addr,
                                       bool eng_barrier = true) {
    tpc::desc wd  = {};
    wd.tensors[0] = tpc::make_tensor_1d(kMailVa, kMailWords, 4);
    wd.tensors[1] = idx_va == 0 ? tpc::tensor_desc{} : tpc::make_tensor_1d(idx_va, idx_n, 4);
    wd.tensors[2] = tpc::make_tensor_1d(kWaitSeqVa, 1, 4);
    wd.tensors[3] = carry != 0 ? tpc::make_tensor_1d(carry, 1, 4) : tpc::tensor_desc{};
    wd.so.message = 0u;
    wd.so.addr    = so_addr;
    wd.k.kernel_base_lo = (uint32_t) (kWaitIdxVa & 0xFFFFFFFFu);
    wd.k.kernel_base_hi = (uint32_t) (kWaitIdxVa >> 32);
    wd.k.tid[0][1]      = 1;
    wd.k.kernel_config  = tpc::default_kernel_config(0);
    cb::builder b;
    tpc::build_program(b, wd, kWaitIdxVa, nullptr, 0, eng_barrier);
    return b.bytes();
}

// batch_push_publish's program (:3985-4000): the per-queue tail signal
std::vector<uint8_t> build_signal_cb(uint64_t word_va, uint32_t so_addr) {
    tpc::desc sd  = {};
    sd.tensors[0] = tpc::make_tensor_1d(word_va, 1, 4);
    sd.tensors[1] = tpc::make_tensor_1d(kWaitSeqVa, 1, 4);
    sd.so.message = 0u;
    sd.so.addr    = so_addr;
    sd.k.kernel_base_lo = (uint32_t) (kSignalVa & 0xFFFFFFFFu);
    sd.k.kernel_base_hi = (uint32_t) (kSignalVa >> 32);
    sd.k.tid[0][1]      = 1;
    sd.k.kernel_config  = tpc::default_kernel_config(0);
    cb::builder b;
    tpc::build_program(b, sd, kSignalVa, nullptr, 0, true);
    return b.bytes();
}

std::vector<uint8_t> align64(std::vector<uint8_t> cb) {  // b.align_to(64) (:4826, :1887, :4005)
    cb.resize((cb.size() + 63) & ~size_t(63), 0);
    return cb;
}

// the op's program template (:1736-1788, pub_behalf_ form: mail, wait-seq,
// EMPTY carry record) built once per op (:1878-1879), then the per-partition
// patch words (:1948-1976).
struct program_template {
    std::vector<uint8_t> tmpl;
    tpc::program_layout lay;
    uint32_t            n_tensors;
};

program_template build_program_template(const op_spec & d, uint32_t n_tensors) {
    tpc::desc pd = {};
    pd.so.addr  = gaudi_so_addr(0, 0);  // partition 0's slot
    pd.k.tid[0][1] = 1;
    pd.k.kernel_base_lo = (uint32_t) (d.kernel_va & 0xFFFFFFFFu);
    pd.k.kernel_base_hi = (uint32_t) (d.kernel_va >> 32);
    pd.k.kernel_config  = tpc::default_kernel_config(0);
    for (uint32_t t = 0; t < n_tensors; t++) {
        pd.tensors[t] = tpc::make_tensor_1d(0x400000000000ull + 0x100000ull * t, 1024, t == 0 ? 1u : 4u);
    }
    pd.tensors[n_tensors]     = tpc::make_tensor_1d(kMailVa, kMailWords, 4);
    pd.tensors[n_tensors + 1] = tpc::make_tensor_1d(kWaitSeqVa, 1, 4);
    pd.tensors[n_tensors + 2] = tpc::tensor_desc{};  // EMPTY = "carries no publish" (:1781)
    const uint64_t luts[4] = { 0x200100000000ull, 0x200110000000ull, 0x200120000000ull, 0x200130000000ull };
    cb::builder prog;
    prog.reserve(0x2000);
    program_template t;
    t.lay        = tpc::build_program(prog, pd, d.kernel_va, luts, 0, true);
    t.tmpl       = align64(prog.bytes());
    t.n_tensors  = n_tensors;
    return t;
}

void put32(std::vector<uint8_t> & cb, uint32_t off, uint32_t v) {  // the `put` lambda (:1949-1951)
    memcpy(cb.data() + off, &v, sizeof(v));
}

// the per-partition program CB (:1948-1985)
std::vector<uint8_t> build_partition_cb(const program_template & pt, uint32_t so_addr, uint32_t tid_base,
                                        uint32_t tid_size, uint64_t carry) {
    std::vector<uint8_t> cb = pt.tmpl;
    put32(cb, pt.lay.at(tpc::program_layout::so_addr), so_addr);
    put32(cb, pt.lay.at(tpc::program_layout::tid0_base), tid_base);
    put32(cb, pt.lay.at(tpc::program_layout::tid0_size), tid_size);
    if (carry != 0) {  // :1966-1971: patch the whole 1-word record
        const tpc::tensor_desc td = tpc::make_tensor_1d(carry, 1, 4);
        memcpy(cb.data() + pt.lay.at(tpc::program_layout::tensor_off(pt.n_tensors + 2)), &td, sizeof(td));
    }
    return cb;
}

// the fused chunk: [wait_idx packets] ++ [program packets], 64-B aligned as
// ONE chunk. The wait half is the exact batch_push_wait_idx stream and the
// program half is the exact per-partition stream; nothing is re-encoded.
std::vector<uint8_t> build_fused_cb(const std::vector<uint8_t> & wait_half,
                                    const std::vector<uint8_t> & program_half) {
    std::vector<uint8_t> cb;
    cb.reserve(wait_half.size() + program_half.size() + 64);
    cb.insert(cb.end(), wait_half.begin(), wait_half.end());
    cb.insert(cb.end(), program_half.begin(), program_half.end());
    return align64(std::move(cb));
}

// ---------------------------------------------------------------------------
// 3. the packet walk (what the CI stub's journal would count: opcodes)
// ---------------------------------------------------------------------------
struct pkt_view {
    uint8_t  opcode;
    bool     eng, msg;
    uint32_t reg_offset;
    uint32_t value;      // wreg32 value / wreg_bulk size64
    size_t   off, size;
};

std::vector<pkt_view> walk(const std::vector<uint8_t> & cb) {
    std::vector<pkt_view> out;
    size_t off = 0;
    while (off + 8 <= cb.size()) {
        uint32_t w0 = 0, ctl = 0;
        memcpy(&w0, cb.data() + off, 4);
        memcpy(&ctl, cb.data() + off + 4, 4);
        const uint8_t op = (uint8_t) ((ctl >> 24) & 0x1F);
        if (op == 0) {
            break;  // padding
        }
        pkt_view p{};
        p.opcode = op;
        p.eng    = ((ctl >> 29) & 1) != 0;
        p.msg    = ((ctl >> 31) & 1) != 0;
        p.off    = off;
        p.value  = w0;
        switch (op) {
            case PACKET_WREG_32:
                p.size = 8; p.reg_offset = (ctl >> 8) & 0xFFFF; break;
            case PACKET_WREG_BULK:
                p.size = 8 + (size_t) (w0 & 0xFFFF) * 8; p.reg_offset = (ctl >> 8) & 0xFFFF; break;
            case PACKET_LIN_DMA: p.size = 24; break;
            case PACKET_CP_DMA:
            case PACKET_MSG_LONG:
            case PACKET_LOAD_AND_EXE: p.size = 16; break;
            case PACKET_MSG_SHORT:
            case PACKET_FENCE:
            case PACKET_NOP: p.size = 8; break;
            default:
                return out;  // unknown opcode: stop (the stub rejects malformed streams too)
        }
        if (off + p.size > cb.size()) {
            break;
        }
        out.push_back(p);
        off += p.size;
    }
    return out;
}


size_t stream_len(const std::vector<uint8_t> & cb);

void dump_cb(const char * tag, const std::vector<uint8_t> & cb) {
    const std::vector<pkt_view> pk = walk(cb);
    printf("    %s: %zu B, stream_len %zu, packets %zu\n", tag, cb.size(), stream_len(cb), pk.size());
    size_t i = 0;
    for (const pkt_view & p : pk) {
        if (i < 6 || i + 4 > pk.size()) {
            printf("      #%zu off %4zu size %3zu opcode 0x%x reg 0x%04x value 0x%08x eng %d\n", i, p.off, p.size,
                   p.opcode, p.reg_offset, p.value, p.eng ? 1 : 0);
        } else if (i == 6) {
            printf("      ...\n");
        }
        i++;
    }
    const size_t n = stream_len(cb);
    printf("      trailing %zu B after the last packet:", cb.size() - n);
    for (size_t k = n; k < cb.size() && k < n + 24; k++) {
        printf(" %02x", cb[k]);
    }
    printf("\n");
}

size_t stream_len(const std::vector<uint8_t> & cb) {  // bytes up to the end of the last packet
    const std::vector<pkt_view> pk = walk(cb);
    return pk.empty() ? 0 : pk.back().off + pk.back().size;
}

std::vector<size_t> launch_ends(const std::vector<uint8_t> & cb) {  // end offset of each kTpcExecute
    std::vector<size_t> v;
    for (const pkt_view & p : walk(cb)) {
        if (p.opcode == PACKET_WREG_32 && p.reg_offset == kTpcExecute) {
            v.push_back(p.off + p.size);
        }
    }
    return v;
}

// tensor record i of the ONE descriptor inside a launch stream: the bulk packet
// writes descriptor bytes 4.. so record i sits at lay.bulk - 4 + 0x50 * i
// (gaudi-tpc-desc.h:269-274)
tpc::tensor_desc tensor_record(const std::vector<uint8_t> & s, uint32_t i) {
    tpc::tensor_desc t{};
    for (const pkt_view & p : walk(s)) {
        if (p.opcode == PACKET_WREG_BULK && p.reg_offset == tpc::qm_tensor_0 + 4) {
            const size_t rec = p.off + 8 - 4 + 0x50 * (size_t) i;
            if (rec + sizeof(t) <= s.size()) {
                memcpy(&t, s.data() + rec, sizeof(t));
            }
            break;
        }
    }
    return t;
}

bool record_empty(const tpc::tensor_desc & t) {
    return t.base_addr_lo == 0 && t.base_addr_hi == 0 && t.config == 0 && t.dim[0][0] == 0;
}

uint64_t icache_before(const std::vector<pkt_view> & pk, size_t exe_index) {
    uint32_t lo = 0, hi = 0;
    size_t   n  = 0;
    for (const pkt_view & p : pk) {
        if (p.opcode != PACKET_WREG_32) {
            continue;
        }
        if (p.reg_offset == tpc::icache_base_lo) {
            lo = p.value;
        } else if (p.reg_offset == tpc::icache_base_hi) {
            hi = p.value;
        } else if (p.reg_offset == kTpcExecute) {
            if (n == exe_index) {
                return ((uint64_t) hi << 32) | lo;
            }
            n++;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. the launch: the launcher's two push sites for one op
// ---------------------------------------------------------------------------
struct wait_desc {
    uint64_t idx_va = 0;
    uint32_t idx_n  = 0;
    uint64_t carry  = 0;
    bool     pushed = false;  // a wait chunk exists for this partition
};

void emit_op(ledger & L, pass_state & S, std::vector<op_rec> & recs, const op_spec & d,
             const std::vector<uint32_t> & deps, gate_mode gate,
             fusion_variant variant = fusion_variant::correct) {
    const bool     fuse     = fuse_gate(gate, d);
    // the fusion-shaped variants exist only on the fused path; the tid_swap
    // plant is a patch-site bug and applies on both paths
    const fusion_variant fv = fuse ? variant : (variant == fusion_variant::tid_swap ? variant : fusion_variant::correct);
    const uint32_t rows_per = (d.items + d.parts - 1) / d.parts;  // :1169
    op_rec         rec;
    rec.parts = d.parts;
    rec.slots = kMailVa + (uint64_t) recs.size() * kMaxSlots * 4;  // (mail_pos()*max_ops + op)*max_slots (:1591)
    const uint32_t n_tensors = 2;  // GEMV: weights + activation -> dst

    // ---- site A: the wait chunk, one per partition/queue (:1539-1703) ----
    std::vector<wait_desc> wd(d.parts);
    if (!deps.empty()) {
        for (uint32_t part = 0; part < d.parts; part++) {
            const uint32_t qid     = part;  // tpc_ids_[part]: one TPC (one QMAN) per partition
            const uint32_t tid_base = part * rows_per;
            if (tid_base >= d.items) {
                continue;  // :1499
            }
            std::vector<uint32_t> widx;
            std::set<uint32_t> *  waited = nullptr;
            {
                const auto itw = S.waited.find(qid);
                if (itw != S.waited.end()) {
                    waited = &itw->second;
                }
            }
            for (uint32_t dep : deps) {
                if (waited != nullptr && waited->count(dep) != 0) {
                    continue;  // filter 2 (:1587): this queue already waited on the dep
                }
                const op_rec &  r    = recs[dep];
                const uint64_t base = (r.slots - kMailVa) / 4;
                for (uint32_t p = 0; p < r.parts && p < r.qids.size(); p++) {
                    if (r.qids[p] == qid) {
                        continue;  // filter 1 (:1595): same queue, FIFO already orders it
                    }
                    widx.push_back((uint32_t) (base + p));
                }
                if (waited == nullptr) {
                    waited = &S.waited[qid];  // :1627
                }
                waited->insert(dep);
            }
            // :1631-1636: publish whatever the last chunk on this queue left
            // pending, BEFORE the spin -- a queue that blocks here has already
            // published its predecessor, so publish-on-behalf cannot cycle.
            const uint64_t carry = S.pub_take(qid);
            if (widx.empty() && carry == 0) {
                continue;  // :4788-4790
            }
            wait_desc & w = wd[part];
            w.carry  = carry;
            w.idx_n  = (uint32_t) widx.size();
            w.idx_va = widx.empty() ? 0 : L.batch_push_data(widx);  // :4793-4794 -- NOT a counted chunk
            w.pushed = true;
            if (!fuse) {
                std::vector<uint8_t> cb = build_wait_idx_cb(w.idx_va, w.idx_n, w.carry, gaudi_so_addr(0, part),
                                                           fv != fusion_variant::no_eng_barrier);
                L.batch_push(align64(std::move(cb)), qid);  // :4827
                L.wait_chunks_++;                           // :4830
                if (w.carry != 0) {
                    L.behalf_chunks_++;                     // :4832
                }
            }
        }
    }

    // ---- site B: the program chunk, one per partition (:1920-2017) ----
    const program_template pt = build_program_template(d, n_tensors);
    for (uint32_t part = 0; part < d.parts; part++) {
        const uint32_t qid     = part;
        const uint32_t tid_base = part * rows_per;
        const uint32_t tid_size = tid_base >= d.items ? 0 : std::min(rows_per, d.items - tid_base);
        if (tid_size == 0) {
            continue;  // :1499
        }
        uint32_t tid_base_p = tid_base;
        if (variant == fusion_variant::tid_swap && (part == 3 || part == 4)) {
            tid_base_p = (part == 3 ? 4u : 3u) * rows_per;  // partition 3 runs partition 4's rows, and vice versa
        }
        const uint64_t pub_va = rec.slots + (uint64_t) part * sizeof(int32_t);  // :1922
        // :1927: the op chunk takes the queue's pending word only when no wait
        // chunk on this queue took it (pub_take is destructive)
        const uint64_t carry = S.pub_take(qid);
        wait_desc       w    = wd[part];
        uint64_t        carry_prog = 0;
        if (fv == fusion_variant::carry_on_program && w.pushed) {
            carry_prog = w.carry;  // THE WRONG FUSION: the predecessor's word moves after the spin
            w.carry    = 0;
        } else {
            carry_prog = w.pushed ? 0 : carry;  // :1966-1971 (op chunk publishes when it carries)
        }
        std::vector<uint8_t> prog_cb = build_partition_cb(pt, gaudi_so_addr(0, part), tid_base_p, tid_size,
                                                          carry_prog);
        if (fuse && w.pushed) {
            std::vector<uint8_t> fused;
            if (fv == fusion_variant::drop_wait) {
                fused = align64(prog_cb);  // THE CHEAT: ordering deleted
            } else {
                fused = build_fused_cb(build_wait_idx_cb(w.idx_va, w.idx_n, w.carry, gaudi_so_addr(0, part),
                                                         fv != fusion_variant::no_eng_barrier),
                                       prog_cb);
            }
            L.batch_push(std::move(fused), qid);  // ONE counted chunk where the off path pushes two (:2006)
            L.fused_built++;
            if (w.carry != 0) {
                L.behalf_chunks_++;  // the wait half published it before the spin (:4832)
            }
        } else {
            L.batch_push(std::move(prog_cb), qid);  // :2006 batch_push_keyed
            if (carry_prog != 0) {
                L.behalf_chunks_++;  // :1970
            }
        }
        S.pub_put(qid, pub_va);  // :2016: this partition's word is pending on its queue
        rec.qids.push_back(qid);
    }
    recs.push_back(std::move(rec));
}

// batch_publish_tails (:4761-4776): one signal chunk per queue that still owns a word
void emit_tails(ledger & L, pass_state & S) {
    std::vector<uint32_t> qs;
    for (const auto & kv : S.pending) {
        qs.push_back(kv.first);
    }
    std::sort(qs.begin(), qs.end());  // deterministic order (the map's iteration order is not)
    for (uint32_t q : qs) {
        const uint64_t word = S.pending[q];
        if (word == 0) {
            continue;
        }
        std::vector<uint8_t> cb = build_signal_cb(word, gaudi_so_addr(0, q));
        L.batch_push(align64(std::move(cb)), q);  // :4006
        L.pub_chunks_++;                          // :4009
        L.sig_tail_chunks_++;                     // :4772
    }
    S.pending.clear();
}

// ---------------------------------------------------------------------------
// 5. scenarios, hashes, checks
// ---------------------------------------------------------------------------
struct layer_spec {
    uint32_t parts_gate_up;  // the hinted class's partition count
    uint32_t cols;           // n_tok of this pass
    bool     hinted;         // GGML_GAUDI_Q4_DECODE_PARTS set (hint on the Q4 blk128 decode GEMV)
    uint32_t pairs;          // gate/up pairs in the pass (1 = one layer's MLP per pass)
};

const uint64_t kOpVa = 0x200000000000ull + 0x20000;

// one decode pass shaped like the 27B's MLP split: norm -> gate, up (the Q4_0
// blk128 GEMV, the hinted class) -> silu -> mul -> down. Partitions follow
// h1238 item 2d: gate/up 12 -> 17 at =18 (34 items, rows_per 3 -> 2); the
// others keep the shipped policy (8 for the elementwise pair, 12 for the
// 12288-wide down).
void run_pass(ledger & L, pass_state & S, const layer_spec & ls, gate_mode gate, fusion_variant variant) {
    std::vector<op_rec> recs;
    emit_op(L, S, recs, { "ffn_norm", 8, 5120, ls.cols, false, kOpVa }, {}, gate, variant);
    for (uint32_t pair = 0; pair < ls.pairs; pair++) {
        const uint32_t norm = (uint32_t) recs.size() - 1;
        emit_op(L, S, recs, { "ffn_gate_q4blk128", ls.parts_gate_up, 34, ls.cols, ls.hinted, kOpVa + 0x1000 },
                { norm }, gate, variant);
        emit_op(L, S, recs, { "ffn_up_q4blk128", ls.parts_gate_up, 34, ls.cols, ls.hinted, kOpVa + 0x1000 },
                { norm }, gate, variant);
        const uint32_t gate_i = (uint32_t) recs.size() - 2, up_i = (uint32_t) recs.size() - 1;
        emit_op(L, S, recs, { "silu", 8, 5120, ls.cols, false, kOpVa + 0x2000 }, { gate_i }, gate, variant);
        const uint32_t act = (uint32_t) recs.size() - 1;
        emit_op(L, S, recs, { "mul", 8, 5120, ls.cols, false, kOpVa + 0x3000 }, { act, up_i }, gate, variant);
        const uint32_t prod = (uint32_t) recs.size() - 1;
        emit_op(L, S, recs, { "ffn_down_q4blk128", 12, 24, ls.cols, false, kOpVa + 0x4000 }, { prod }, gate, variant);
    }
    emit_tails(L, S);
}

uint64_t fnv1a(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ b[i]) * 1099511628811ull;
    }
    return h;
}

std::string stream_hash(const ledger & L) {
    uint64_t h = 1469598103934665603ull;
    for (const chunk_rec & c : L.chunks) {
        h = fnv1a(&c.qid, sizeof(c.qid), h);
        h = fnv1a(&c.size, sizeof(c.size), h);
        h = fnv1a(c.bytes.data(), c.bytes.size(), h);
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) h);
    return buf;
}

int g_fail = 0;
void check(bool ok, const char * what, const std::string & detail = "") {
    printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) {
        g_fail = 1;
    }
}

// the fused-chunk structural golden (what tests/cb_golden/fused_wait pins):
// two tpc_execute launches, both eng-barriered, icache = wait_idx then the
// program kernel, the predecessor's word (carry) on the WAIT half only.
bool fused_structure_ok(const std::vector<uint8_t> & cb, uint32_t n_tensors, bool expect_carry, std::string & why) {
    const std::vector<pkt_view>   pk   = walk(cb);
    const std::vector<size_t>     ends = launch_ends(cb);
    if (ends.size() != 2) {
        why = "expected 2 tpc_execute launches in the fused chunk, found " + std::to_string(ends.size());
        return false;
    }
    for (size_t k = 0; k < 2; k++) {
        if (icache_before(pk, k) != (k == 0 ? kWaitIdxVa : kOpVa + 0x1000)) {
            why = "launch #" + std::to_string(k) + " does not point at the expected kernel (0x" +
                  std::to_string((unsigned long long) icache_before(pk, k)) + ")";
            return false;
        }
    }
    size_t k = 0;
    for (const pkt_view & p : pk) {
        if (p.opcode == PACKET_WREG_32 && p.reg_offset == kTpcExecute) {
            if (!p.eng) {
                why = "tpc_execute #" + std::to_string(k) + " lacks the eng barrier (no kernel boundary)";
                return false;
            }
            k++;
        }
    }
    const std::vector<uint8_t> wait_stream(cb.begin(), cb.begin() + (long) ends[0]);
    const std::vector<uint8_t> prog_stream(cb.begin() + (long) ends[0], cb.end());
    const tpc::tensor_desc carry_wait = tensor_record(wait_stream, 3);
    const tpc::tensor_desc carry_prog = tensor_record(prog_stream, n_tensors + 2);
    if (record_empty(carry_wait) == expect_carry) {
        why = std::string("wait half carry record is ") + (record_empty(carry_wait) ? "EMPTY" : "present") +
              ", expected " + (expect_carry ? "present" : "EMPTY");
        return false;
    }
    if (!record_empty(carry_prog)) {
        why = "program half carries a publish record: the carry moved AFTER the spin (publish-before-spin, :1631-1635, broken)";
        return false;
    }
    return true;
}

struct golden_row {
    std::string name;
    uint64_t    total, pub, wait, op, data, fused;
    std::string hash;
};

void print_row(const golden_row & r) {
    printf("  %-30s chunks %4llu = pub %3llu + wait %4llu + op %4llu | data blocks %3llu | fused %3llu | %s\n",
           r.name.c_str(), (unsigned long long) r.total, (unsigned long long) r.pub, (unsigned long long) r.wait,
           (unsigned long long) r.op, (unsigned long long) r.data, (unsigned long long) r.fused, r.hash.c_str());
}

golden_row summarize(const char * name, const ledger & L) {
    golden_row r{};
    r.name  = name;
    r.total = L.chunks_all_;
    r.pub   = L.pub_chunks_;
    r.wait  = L.wait_chunks_;
    r.op    = L.op_chunks();
    r.data  = L.data_blocks_;
    r.fused = L.fused_built;
    r.hash  = stream_hash(L);
    return r;
}

ledger run(const layer_spec & ls, gate_mode g, fusion_variant v = fusion_variant::correct) {
    ledger     L;
    pass_state S;
    run_pass(L, S, ls, g, v);
    return L;
}

struct census {
    double prog, wait, data, tail, total;
};

// the per-kind census of an added partition: (17 - 12) by kind, over the added partitions
census per_added(const ledger & a, const ledger & b, uint32_t added_parts) {
    census c{};
    c.prog  = (double) (b.op_chunks() - a.op_chunks()) / added_parts;
    c.wait  = (double) (b.wait_chunks_ - a.wait_chunks_) / added_parts;
    c.data  = (double) (b.data_blocks_ - a.data_blocks_) / added_parts;
    c.tail  = (double) (b.pub_chunks_ - a.pub_chunks_) / added_parts;
    c.total = (double) (b.chunks_all_ - a.chunks_all_) / added_parts;
    return c;
}

}  // namespace

int main(int argc, char ** argv) {
    const bool   write_golden = argc > 1 && strcmp(argv[1], "--write-golden") == 0;
    const char * golden_path  = "golden.txt";
    printf("h1242 fused wait_idx+program prototype (real cb::builder + tpc::build_program; modelled ledger)\n");
    printf("sizeof(tpc::desc) = 0x%zx bytes; tpc_execute reg 0x%x\n\n", sizeof(tpc::desc), kTpcExecute);

    const layer_spec L12{ 12, 1, true, 1 };
    const layer_spec L17{ 17, 1, true, 1 };
    const uint32_t   added = (17 - 12) * 2;  // gate + up

    printf("1. census per added partition, knob OFF -- must reproduce the card's 2.50 (h1238d, 9b8728e16d: +511,254 / 320 steps / 640)\n");
    const ledger off12 = run(L12, gate_mode::off), off17 = run(L17, gate_mode::off);
    print_row(summarize("off, gate/up 12 (one pair)", off12));
    print_row(summarize("off, gate/up 17 (one pair)", off17));
    const census c_off = per_added(off12, off17, added);
    printf("  added partitions %u: COUNTED chunks per added partition = program %.2f + wait %.2f + data %.2f + tail %.2f = %.2f\n"
           "   (index data blocks: %.2f per added partition -- never a counted chunk)\n", added,
           c_off.prog, c_off.wait, 0.0, c_off.tail, c_off.total, c_off.data);
    check(c_off.total > 2.4 && c_off.total < 2.6, "census sums to 2.4-2.6 (plan item 0 gate)",
          "x = 0.00: the index data block is never a counted chunk; y = 0.50 is the per-queue tail signal");

    printf("\n2. census per added partition, knob ON (fused) -- the plan's stub gate <= 1.6\n");
    const ledger on12 = run(L12, gate_mode::hinted_single_col), on17 = run(L17, gate_mode::hinted_single_col);
    print_row(summarize("on,  gate/up 12 (one pair)", on12));
    print_row(summarize("on,  gate/up 17 (one pair)", on17));
    const census c_on = per_added(on12, on17, added);
    printf("  added partitions %u: COUNTED chunks per added partition = program %.2f + wait %.2f + data %.2f + tail %.2f = %.2f\n"
           "   (index data blocks: %.2f per added partition -- never a counted chunk)\n", added,
           c_on.prog, c_on.wait, 0.0, c_on.tail, c_on.total, c_on.data);
    check(c_on.total <= 1.6, "stub gate: added chunks per added partition <= 1.6 with the knob");
    check(c_on.wait == 0.0, "the fusion absorbs every wait chunk of an added partition");
    check(c_on.data == c_off.data && c_on.tail == c_off.tail, "data blocks and tail signals unchanged by the fusion");
    check(off17.chunks_all_ - on17.chunks_all_ == on17.fused_built && on17.fused_built == 34,
          "each fused chunk removes exactly one counted chunk (34 = 17 gate + 17 up)");

    printf("\n3. owner rule -- n_tok != 1 and un-hinted launches untouched\n");
    {
        layer_spec pp{ 17, 512, false, 1 };  // pp512: the hint site is n_tok == 1 only (gaudi-ops.cpp:4717)
        const ledger c = run(pp, gate_mode::off), d = run(pp, gate_mode::hinted_single_col);
        check(stream_hash(c) == stream_hash(d) && d.fused_built == 0 && d.chunks_all_ == c.chunks_all_,
              "pp512 pass (cols 512, no hint): knob on is byte-identical, chunk count identical", stream_hash(c).c_str());
        layer_spec sp{ 12, 1, false, 1 };  // the column-split prefill body: dim1 = 1 at every n_tok (:4734)
        const ledger e = run(sp, gate_mode::off), f = run(sp, gate_mode::hinted_single_col);
        check(stream_hash(e) == stream_hash(f) && f.fused_built == 0,
              "column-split prefill body (cols 1, no hint): byte-identical with the knob on");
        // the un-hinted ops of a hinted pass keep today's chunks: 8 + 8 + 8 + 12 programs, their waits, the tails
        const uint64_t hinted_ops_off = off17.chunks_all_ - on17.chunks_all_;
        check(hinted_ops_off == 34 && on17.wait_chunks_ == off17.wait_chunks_ - 34,
              "the pass's un-hinted ops (norm, silu, mul, down) keep their program AND wait chunks");
        // split-K prefill launch: hinted (24) AND cols > 1 -- must NOT fuse
        ledger     g, h;
        pass_state Sg, Sh;
        std::vector<op_rec> rg, rh;
        emit_op(g, Sg, rg, { "q8_splitk_prefill", 24, 96, 512, true, kOpVa + 0x9000 }, {}, gate_mode::hinted_single_col);
        emit_op(h, Sh, rh, { "q8_splitk_prefill", 24, 96, 512, true, kOpVa + 0x9000 }, {}, gate_mode::off);
        emit_tails(g, Sg);
        emit_tails(h, Sh);
        check(stream_hash(g) == stream_hash(h) && g.fused_built == 0,
              "split-K prefill launch (hinted 24, cols 512): not fused under hinted_single_col");
    }

    printf("\n4. the fused chunk's structure (real bytes)\n");
    {
        ledger     L;
        pass_state S;
        std::vector<op_rec> recs;
        emit_op(L, S, recs, { "ffn_norm", 8, 5120, 1, false, kOpVa }, {}, gate_mode::hinted_single_col);
        emit_op(L, S, recs, { "ffn_gate_q4blk128", 17, 34, 1, true, kOpVa + 0x1000 }, { 0 },
                gate_mode::hinted_single_col);
        emit_op(L, S, recs, { "ffn_up_q4blk128", 17, 34, 1, true, kOpVa + 0x1000 }, { 0 },
                gate_mode::hinted_single_col);
        // fused: 0..7 norm programs; 8..24 gate fused (q0..q16); 25..41 up fused
        // unfused (two loops, :1493 then :1920): norm 0..7 | gate waits 8..24 | gate progs 25..41 | up waits 42..58 | up progs 59..75
        const size_t i_gate16 = 8 + 16, i_up16 = 25 + 16;
        check(L.chunks.size() == 42 && L.fused_built == 34, "34 fused chunks (17 gate + 17 up) in a 42-chunk pass");
        std::string why;
        bool        ok = fused_structure_ok(L.chunks[i_gate16].bytes, 2, false, why);
        check(ok, "gate p16 (new queue): wait_idx launch, then program, both eng-barriered, carry EMPTY", why.c_str());
        const tpc::tensor_desc idx16 = tensor_record(
            std::vector<uint8_t>(L.chunks[i_gate16].bytes.begin(),
                                 L.chunks[i_gate16].bytes.begin() + (long) launch_ends(L.chunks[i_gate16].bytes)[0]),
            1);
        check(!record_empty(idx16) && idx16.dim[0][0] == 8, "gate p16 wait half: index list of 8 producer words (data block VA, not inlined)", "");
        ok = fused_structure_ok(L.chunks[i_up16].bytes, 2, true, why);
        check(ok, "up p16 (queue already waited): wait_idx publish-only, carry PRESENT on the wait half", why.c_str());
        const tpc::tensor_desc up_idx = tensor_record(
            std::vector<uint8_t>(L.chunks[i_up16].bytes.begin(),
                                 L.chunks[i_up16].bytes.begin() + (long) launch_ends(L.chunks[i_up16].bytes)[0]),
            1);
        check(record_empty(up_idx), "up p16 wait half: EMPTY index record (filter 2, :1587) -- it exists only to publish");
        // byte identity against the knob-off halves
        ledger     L2;
        pass_state S2;
        std::vector<op_rec> r2;
        emit_op(L2, S2, r2, { "ffn_norm", 8, 5120, 1, false, kOpVa }, {}, gate_mode::off);
        emit_op(L2, S2, r2, { "ffn_gate_q4blk128", 17, 34, 1, true, kOpVa + 0x1000 }, { 0 }, gate_mode::off);
        check(L2.chunks.size() == 42 && L2.wait_chunks_ == 17, "unfused reference (norm + gate): 42 chunks = 8 + 17 waits + 17 programs");
        const std::vector<uint8_t> & w16 = L2.chunks[8 + 16].bytes;       // gate p16 wait (unfused)
        const std::vector<uint8_t> & p16 = L2.chunks[25 + 16].bytes;      // gate p16 program (unfused)
        if (getenv("H1242_DUMP")) { dump_cb("unfused wait p16", w16); dump_cb("unfused prog p16", p16); dump_cb("fused p16", L.chunks[i_gate16].bytes); }
        std::vector<uint8_t> cat(w16.begin(), w16.begin() + (long) stream_len(w16));
        cat.insert(cat.end(), p16.begin(), p16.end());
        cat = align64(std::move(cat));
        check(cat == L.chunks[i_gate16].bytes, "fused bytes == wait_idx CB ++ partition CB (pure concatenation, nothing re-encoded)", "");
        printf("      gate p16 fused chunk %u B (wait half %zu B + program half %zu B); packets: ",
               L.chunks[i_gate16].size, stream_len(w16), (size_t) stream_len(p16));
        {
            int w32 = 0, bulk = 0;
            for (const pkt_view & p : walk(L.chunks[i_gate16].bytes)) {
                if (p.opcode == PACKET_WREG_32) w32++;
                if (p.opcode == PACKET_WREG_BULK) bulk++;
            }
            printf("%d wreg32 + %d wreg_bulk; unfused pair %u + %u B\n", w32, bulk, (unsigned) w16.size(),
                   (unsigned) p16.size());
        }
        check(L.chunks[i_gate16].size <= 0x2000 && L.chunks[i_up16].size <= 0x2000,
              "fused CB fits the 0x2000 slot (:1908) and the 64-B arena granule");
    }

    printf("\n5. golden diff -- knob-off bytes identical; the tid_base plant\n");
    {
        const ledger a = run(L17, gate_mode::off);
        const bool inv = stream_hash(a) == stream_hash(run(L17, gate_mode::off, fusion_variant::carry_on_program)) &&
                        stream_hash(a) == stream_hash(run(L17, gate_mode::off, fusion_variant::drop_wait)) &&
                        stream_hash(a) == stream_hash(run(L17, gate_mode::off, fusion_variant::no_eng_barrier));
        check(inv, "knob OFF ignores every fusion-shaped variant: bytes identical", stream_hash(a).c_str());
        check(stream_hash(a) != stream_hash(run(L17, gate_mode::off, fusion_variant::tid_swap)),
              "tooling falsifier: the tid_base plant changes the knob-OFF golden too");
        const ledger c = run(L17, gate_mode::hinted_single_col), d = run(L17, gate_mode::hinted_single_col, fusion_variant::tid_swap);
        check(stream_hash(c) != stream_hash(d), "tooling falsifier: the tid_base plant CHANGES the golden (knob on)",
              stream_hash(d).c_str());
    }

    printf("\n6. planted defects (every line below must read FAIL-side, i.e. PASS here means the defect was caught)\n");
    {
        ledger     L;
        pass_state S;
        std::vector<op_rec> recs;
        emit_op(L, S, recs, { "ffn_norm", 8, 5120, 1, false, kOpVa }, {}, gate_mode::hinted_single_col);
        emit_op(L, S, recs, { "ffn_gate_q4blk128", 17, 34, 1, true, kOpVa + 0x1000 }, { 0 },
                gate_mode::hinted_single_col, fusion_variant::carry_on_program);
        emit_op(L, S, recs, { "ffn_up_q4blk128", 17, 34, 1, true, kOpVa + 0x1000 }, { 0 },
                gate_mode::hinted_single_col, fusion_variant::carry_on_program);
        std::string why;
        const bool ok = fused_structure_ok(L.chunks[25 + 16].bytes, 2, true, why);
        check(!ok, "plant A -- the plan's literal 'the carry on the program half' FAILS the golden:", why.c_str());
        if (!ok) {
            printf("        -> the failing line: [FAIL] up p16 fused chunk: wait_idx publish-only, carry PRESENT on the wait half -- %s\n",
                   why.c_str());
        }
    }
    {
        ledger     L;
        pass_state S;
        std::vector<op_rec> recs;
        emit_op(L, S, recs, { "ffn_norm", 8, 5120, 1, false, kOpVa }, {}, gate_mode::hinted_single_col);
        emit_op(L, S, recs, { "ffn_gate_q4blk128", 17, 34, 1, true, kOpVa + 0x1000 }, { 0 },
                gate_mode::hinted_single_col, fusion_variant::drop_wait);
        std::string why;
        const bool ok = fused_structure_ok(L.chunks[8 + 16].bytes, 2, false, why);
        check(!ok, "plant B -- a 'fusion' that drops the wait FAILS the golden:", why.c_str());
    }
    {
        ledger     L;
        pass_state S;
        std::vector<op_rec> recs;
        emit_op(L, S, recs, { "ffn_norm", 8, 5120, 1, false, kOpVa }, {}, gate_mode::hinted_single_col);
        emit_op(L, S, recs, { "ffn_gate_q4blk128", 17, 34, 1, true, kOpVa + 0x1000 }, { 0 },
                gate_mode::hinted_single_col, fusion_variant::no_eng_barrier);
        std::string why;
        const bool ok = fused_structure_ok(L.chunks[8 + 16].bytes, 2, false, why);
        check(!ok, "plant C -- wait half without the eng barrier FAILS the golden:", why.c_str());
    }
    {
        const ledger a = run(L12, gate_mode::off);
        const layer_spec split{ 12, 1, false, 1 };  // q4t_split prefill: dim1 = 1 at every n_tok (:4734), no hint
        const ledger b = run(split, gate_mode::cols_only);
        check(stream_hash(a) != stream_hash(b) && b.fused_built > 0,
              "plant D -- the gate `cols <= 1` alone LEAKS onto a dim1 = 1 prefill body: the pp512 chunk census would move");
        const ledger c = run(split, gate_mode::hinted_single_col);
        check(stream_hash(a) == stream_hash(c) && c.fused_built == 0,
              "  ...while hinted_single_col leaves that body byte-identical", stream_hash(c).c_str());
    }

    printf("\n7. the tail-signal share is per QUEUE per PASS: y = 5 queues / (10 added partitions x pairs per pass)\n");
    {
        for (uint32_t pairs : { 1u, 2u, 4u }) {
            const layer_spec a{ 12, 1, true, pairs }, b{ 17, 1, true, pairs };
            const census co = per_added(run(a, gate_mode::off), run(b, gate_mode::off), added * pairs);
            const census cn = per_added(run(a, gate_mode::hinted_single_col), run(b, gate_mode::hinted_single_col), added * pairs);
            printf("  %u pair(s)/pass:  off  %.2f + %.2f + %.2f = %.2f   on  %.2f + %.2f = %.2f\n", pairs, co.prog, co.wait,
                   co.tail, co.total, cn.prog, cn.tail, cn.total);
        }
        printf("  card: 64 layers -> 64 passes per step carrying one gate/up pair each -> +5 tails x 64 = 320/step = 0.50/partition\n");
    }

    printf("\n8. golden (%s)\n", golden_path);
    {
        char line[512];
        snprintf(line, sizeof(line), "off12 %s %llu\noff17 %s %llu\non12 %s %llu\non17 %s %llu\n",
                 stream_hash(off12).c_str(), (unsigned long long) off12.chunks_all_, stream_hash(off17).c_str(),
                 (unsigned long long) off17.chunks_all_, stream_hash(on12).c_str(), (unsigned long long) on12.chunks_all_,
                 stream_hash(on17).c_str(), (unsigned long long) on17.chunks_all_);
        if (write_golden) {
            if (FILE * f = fopen(golden_path, "w")) {
                fputs(line, f);
                fclose(f);
            }
            printf("  written:\n  %s", line);
            check(true, "golden written");
        } else {
            char buf[512] = {};
            if (FILE * f = fopen(golden_path, "r")) {
                buf[fread(buf, 1, sizeof(buf) - 1, f)] = 0;
                fclose(f);
            }
            check(strcmp(buf, line) == 0, "golden diff: stream hashes + chunk counts match golden.txt", line);
        }
    }

    printf("\n%s (failures: %d)\n", g_fail ? "PROTOTYPE: SOME CHECK FAILED" : "PROTOTYPE: ALL CHECKS PASS", g_fail);
    return g_fail;
}
