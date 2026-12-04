// h1222 S1 -- where inside scal_init does a user command submission stop
// completing?  (mme-code-research.md 11.179 B; plans/h1222.)
//
// Two modes, selected by H1222_S1_MODE:
//
//   replay (default)  Record every successful hlthunk_command_submission
//                     scal's init makes (a ring of 32, each record holding
//                     every execute chunk), and REPLAY the trigger
//                     workload's CS -- every chunk, same qid / cb_size /
//                     flags -- twice: once from the hlthunk_wait_for_cs that
//                     has just seen it COMPLETE (still inside scal_init) and
//                     once after scal_init returns.
//
//                     The trigger is, by default, the FIRST completed
//                     submission after H1222_S1_CORE_RUNS successful
//                     HL_ENGINE_CORE_RUN calls (default 2). Scal::runCores
//                     (common/scal_rt.cpp:512-552) issues CORE_RUN then
//                     submits one fence program per core QMAN; runCores is
//                     called twice, configSchedulers (:1947) then
//                     configEngines (:2727), so the 2nd CORE_RUN anchors the
//                     multi-chunk fence that is the last submission of
//                     scal_init. H1222_S1_AFTER, if exported and non-empty,
//                     overrides the anchor with an absolute 1-based index.
//
//                     The trigger's chunks are user-alloc CBs: scal maps a
//                     host buffer with hlthunk_host_memory_map and submits
//                     its device VA + offset (scal_qman_gaudi2.cpp
//                     submitQmanWkld:46,82). We therefore interpose
//                     hlthunk_host_memory_map too and keep a VA ->
//                     host-pointer table, so the CB bytes can be copied out
//                     of host memory.
//
//                     runCores adds the fence with addProgram(program, qid)
//                     (upperCP defaults to false), so each chunk is a 16-B
//                     CpDma packet whose program follows at +c_cl_size (128)
//                     in the same mapping (scal_qman_gaudi2.cpp:94-101). A
//                     CpDma chunk is recorded as [128-B packet slot | program
//                     padded to 128] and replayed self-contained: the packet's
//                     src_addr is rewritten to the replay buffer, so neither
//                     replay depends on scal's original mapping (unmapped
//                     before scal_init returns). Upper-CP chunks are copied
//                     as cb_size bytes and are not patched.
//
//                     rung_h696_mixed resolves scal_init with
//                     dlsym(hscal, "scal_init"), which LD_PRELOAD symbol
//                     interposition cannot see -- but that dlsym call itself
//                     goes through the executable's PLT, so this shim
//                     interposes dlsym and returns a wrapper for that name.
//
//   nop              h1222's original probe, byte for byte: interpose
//                     hlthunk_engines_command and, right after each of the
//                     first four successful calls, submit a 64-B NOP-only
//                     CB on H1222_S1_QID (default 4) and wait for it.
//
// Failed submissions are ignored; only rc == 0 is recorded. A replay that
// stays BUSY is left pending -- there is no CS abort in the public API, so
// the rung's fd close resets the device. No retry is ever made, and nothing
// is submitted after a BUSY/TIMEDOUT inside-init replay.
//
//   H1222_S1_MODE        replay (default) | nop
//   H1222_S1_CORE_RUNS   CORE_RUNs to anchor the trigger (default 2)
//   H1222_S1_AFTER       optional absolute 1-based trigger index (overrides)
//   H1222_S1_TIMEOUT_US  wait budget per replay (default 1000000)
//   H1222_S1_QID         queue index of the nop probe (default 4)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

// ---- thunk API at the card's pin (the backend's gaudi-hlthunk-shim.h:127-161) ----
struct hl_cs_chunk {
    union {
        uint64_t cb_handle;
        uint64_t signal_seq_arr;
        uint64_t encaps_signal_seq;
    };
    uint32_t queue_index;
    union {
        uint32_t cb_size;
        uint32_t num_signal_seq_arr;
        uint32_t encaps_signal_offset;
    };
    uint32_t cs_chunk_flags;
    uint32_t collective_engine_id;
    uint32_t pad[10];
};

struct hlthunk_cs_in {
    void *   chunks_restore;
    void *   chunks_execute;
    uint32_t num_chunks_restore;
    uint32_t num_chunks_execute;
    uint32_t flags;
};

struct hlthunk_cs_out {
    uint64_t seq;
    uint32_t status;
    uint16_t sob_count_before_submission;
};

extern int      hlthunk_command_submission(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out);
extern int      hlthunk_wait_for_cs(int fd, uint64_t seq, uint64_t timeout_us, uint32_t * status);
extern uint64_t hlthunk_host_memory_map(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size);
extern int      hlthunk_engines_command(int fd, const uint32_t * engine_ids, uint32_t num_engines, int command);

#define HL_CS_CHUNK_FLAGS_USER_ALLOC_CB 0x1
#define HL_WAIT_CS_STATUS_COMPLETED     0
#define HL_WAIT_CS_STATUS_BUSY          1
#define HL_WAIT_CS_STATUS_ABORTED       2
#define HL_WAIT_CS_STATUS_TIMEDOUT      3
#define HL_ENGINE_CORE_RUN              2   // runCores(): configSchedulers and configEngines

#define H1222_RING        32u
#define H1222_MAX_CHUNKS  64u
#define H1222_CB_COPY_CAP 0x10000u   // 64 KiB per chunk: a larger CB is recorded, not copied
#define H1222_MAPS        256u
#define H1222_CPDMA_PKT_SIZE 16u     // sizeof(struct packet_cp_dma)
#define H1222_CPDMA_ALIGN    128u    // scal_base.h c_cl_size: program follows at +128
#define H1222_PACKET_CP_DMA  5u      // ctl bits 24..28 (PACKET_CP_DMA)

// internal do_replay results beyond the four CS statuses
#define H1222_REPLAY_ALLOC_FAILED  0xFFFFFFFCu
#define H1222_REPLAY_SUBMIT_FAILED 0xFFFFFFFDu
#define H1222_REPLAY_MAP_FAILED    0xFFFFFFFEu
#define H1222_REPLAY_NO_BYTES      0xFFFFFFFFu

typedef void * (*dlsym_fn_t)(void *, const char *);
typedef int (*cmd_fn_t)(int, struct hlthunk_cs_in *, struct hlthunk_cs_out *);
typedef int (*wait_fn_t)(int, uint64_t, uint64_t, uint32_t *);
typedef uint64_t (*host_map_fn_t)(int, void *, uint64_t, uint64_t);
typedef int (*engines_fn_t)(int, const uint32_t *, uint32_t, int);
typedef int (*scal_init_fn_t)(int, const char *, void **, void *);

static int probe(int fd, int tag);  // the nop-mode probe, defined at the end

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000ull + (uint64_t) (ts.tv_nsec / 1000);
}

// little-endian packet fields (the Gaudi host is x86-64; decoded explicitly so
// the code does not depend on the host's byte order)
static uint32_t rd_u32le(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static uint64_t rd_u64le(const uint8_t * p) {
    return (uint64_t) rd_u32le(p) | ((uint64_t) rd_u32le(p + 4) << 32);
}

static void wr_u64le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        p[i] = (uint8_t) (v >> (8 * i));
    }
}

static const char * status_name(uint32_t s) {
    switch (s) {
        case HL_WAIT_CS_STATUS_COMPLETED: return "COMPLETED";
        case HL_WAIT_CS_STATUS_BUSY:      return "BUSY";
        case HL_WAIT_CS_STATUS_ABORTED:   return "ABORTED";
        case HL_WAIT_CS_STATUS_TIMEDOUT:  return "TIMEDOUT";
        case H1222_REPLAY_ALLOC_FAILED:   return "ALLOC_FAILED";
        case H1222_REPLAY_SUBMIT_FAILED:  return "SUBMIT_FAILED";
        case H1222_REPLAY_MAP_FAILED:     return "MAP_FAILED";
        case H1222_REPLAY_NO_BYTES:       return "NO_BYTES";
        default: return "?";
    }
}

// 0 = the original nop probe, 1 = the default record/replay path
static int mode_replay(void) {
    static int m = -1;
    if (m < 0) {
        const char * e = getenv("H1222_S1_MODE");
        m = (e != NULL && strcmp(e, "nop") == 0) ? 0 : 1;
    }
    return m;
}

// H1222_S1_AFTER is an absolute override only when explicitly exported
static int after_is_set(void) {
    const char * e = getenv("H1222_S1_AFTER");
    return e != NULL && e[0] != '\0';
}

static unsigned long long after_workload(void) {
    static unsigned long long v = 0;
    static int init = 0;
    if (!init) {
        const char * e = getenv("H1222_S1_AFTER");
        v = (e != NULL && e[0] != '\0') ? strtoull(e, NULL, 0) : 0ull;
        init = 1;
    }
    return v;
}

static int core_runs(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("H1222_S1_CORE_RUNS");
        long         x = (e != NULL && e[0] != '\0') ? strtol(e, NULL, 0) : 2;
        if (x < 1) {
            x = 1;
        }
        v = (int) x;
    }
    return v;
}

static uint64_t timeout_us_budget(void) {
    static uint64_t v = 0;
    static int init = 0;
    if (!init) {
        const char * e = getenv("H1222_S1_TIMEOUT_US");
        v = (e != NULL && e[0] != '\0') ? strtoull(e, NULL, 0) : 1000000ull;
        init = 1;
    }
    return v;
}

// ---------------------------------------------------------------------------
// the real dynamic-linker entry points. We interpose dlsym, so every internal
// lookup must go straight to libc's dlsym via a pointer obtained through
// dlvsym() -- dlvsym is not interposed, which is what breaks the recursion.
// ---------------------------------------------------------------------------
static dlsym_fn_t g_real_dlsym = NULL;
static __thread int g_dlsym_lookup_busy = 0;

static dlsym_fn_t get_real_dlsym(void) {
    if (g_real_dlsym != NULL) {
        return g_real_dlsym;
    }
    if (g_dlsym_lookup_busy) {
        return NULL;  // only reachable if dlvsym itself re-entered dlsym
    }
    g_dlsym_lookup_busy = 1;
    static const char * const vers[] = { "GLIBC_2.2.5", "GLIBC_2.34", "GLIBC_2.17", "GLIBC_2.4", NULL };
    for (int i = 0; vers[i] != NULL; i++) {
        void * p = dlvsym(RTLD_NEXT, "dlsym", vers[i]);
        if (p != NULL) {
            g_real_dlsym = (dlsym_fn_t) p;
            break;
        }
    }
    if (g_real_dlsym == NULL) {
        void * h = dlopen("libdl.so.2", RTLD_NOW | RTLD_LOCAL);
        if (h != NULL) {
            for (int i = 0; vers[i] != NULL; i++) {
                void * p = dlvsym(h, "dlsym", vers[i]);
                if (p != NULL) {
                    g_real_dlsym = (dlsym_fn_t) p;
                    break;
                }
            }
        }
    }
    g_dlsym_lookup_busy = 0;
    if (g_real_dlsym == NULL) {
        fprintf(stderr, "[h1222-s1] dlsym: could not resolve the real dlsym via dlvsym\n");
    }
    return g_real_dlsym;
}

static cmd_fn_t resolve_cmd(void) {
    static cmd_fn_t fn = NULL;
    if (fn == NULL) {
        dlsym_fn_t rf = get_real_dlsym();
        if (rf != NULL) {
            fn = (cmd_fn_t) rf(RTLD_NEXT, "hlthunk_command_submission");
        }
    }
    return fn;
}

static wait_fn_t resolve_wait(void) {
    static wait_fn_t fn = NULL;
    if (fn == NULL) {
        dlsym_fn_t rf = get_real_dlsym();
        if (rf != NULL) {
            fn = (wait_fn_t) rf(RTLD_NEXT, "hlthunk_wait_for_cs");
        }
    }
    return fn;
}

static host_map_fn_t resolve_host_map(void) {
    static host_map_fn_t fn = NULL;
    if (fn == NULL) {
        dlsym_fn_t rf = get_real_dlsym();
        if (rf != NULL) {
            fn = (host_map_fn_t) rf(RTLD_NEXT, "hlthunk_host_memory_map");
        }
    }
    return fn;
}

static engines_fn_t resolve_engines(void) {
    static engines_fn_t fn = NULL;
    if (fn == NULL) {
        dlsym_fn_t rf = get_real_dlsym();
        if (rf != NULL) {
            fn = (engines_fn_t) rf(RTLD_NEXT, "hlthunk_engines_command");
        }
    }
    return fn;
}

// ---------------------------------------------------------------------------
// VA -> host pointer for user-alloc CBs. scal maps a host buffer with
// hlthunk_host_memory_map and submits (returned VA + offset) as cb_handle, so
// the CB bytes can only be copied through this table.
// ---------------------------------------------------------------------------
struct map_rec {
    uint64_t va;
    void *   host;
    uint64_t size;
};
static struct map_rec g_maps[H1222_MAPS];
static unsigned       g_maps_n = 0;  // monotonically increasing insert count

static void map_add(uint64_t va, void * host, uint64_t size) {
    if (va == 0 || host == NULL || size == 0) {
        return;
    }
    struct map_rec * m = &g_maps[g_maps_n % H1222_MAPS];
    m->va   = va;
    m->host = host;
    m->size = size;
    g_maps_n++;
}

// most recent mapping that contains va; returns 0 if none
static int map_find(uint64_t va, const void ** host, uint64_t * avail) {
    unsigned n = g_maps_n < H1222_MAPS ? g_maps_n : H1222_MAPS;
    for (unsigned j = 0; j < n; j++) {
        unsigned slot = (unsigned) ((g_maps_n - 1 - j) % H1222_MAPS);
        const struct map_rec * m = &g_maps[slot];
        if (va >= m->va && (va - m->va) < m->size) {
            *host  = (const void *) ((const uint8_t *) m->host + (size_t) (va - m->va));
            *avail = m->size - (va - m->va);
            return 1;
        }
    }
    return 0;
}

// Last-resort readability probe for the (unexpected) case where cb_handle is
// itself a host pointer. mincore() returns ENOMEM for an unmapped range; a
// device VA (0xfff...) is far outside the user address space, so this rejects
// it without dereferencing.
static int host_readable(const void * p, size_t n) {
    if (p == NULL || n == 0) {
        return 0;
    }
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) {
        return 0;
    }
    const uintptr_t mask = (uintptr_t) pg - 1u;
    const uintptr_t a    = (uintptr_t) p & ~mask;
    uintptr_t       e    = 0;
    if (__builtin_add_overflow((uintptr_t) p, (uintptr_t) n, &e)) {
        return 0;
    }
    e = (e + mask) & ~mask;
    const uintptr_t pages = (e - a) / (uintptr_t) pg;
    if (pages == 0 || pages > 1024) {
        return 0;
    }
    unsigned char vec[1024];
    return mincore((void *) a, (size_t) (e - a), vec) == 0;
}

// ---------------------------------------------------------------------------
// the record ring: one record per successful submission, all execute chunks
// ---------------------------------------------------------------------------
struct rec_chunk {
    uint32_t queue_index;
    uint32_t cb_size;
    uint32_t cs_chunk_flags;
    uint32_t copied;
    int      have_bytes;
    uint32_t is_cpdma;   // cb_size == 16 and the packet opcode is PACKET_CP_DMA
    uint32_t tsize;      // CpDma program size (0 for an upper-CP chunk)
    uint64_t src_addr;   // the CpDma packet's original program VA (informational)
    uint8_t * bytes;
};

struct rec {
    unsigned long long k;   // absolute 1-based submission index
    unsigned long long seq;
    int      completed;
    uint32_t nchunks;
    struct rec_chunk chunks[H1222_MAX_CHUNKS];
};

static struct rec       g_recs[H1222_RING];
static unsigned         g_rec_head  = 0;
static unsigned         g_rec_count = 0;
static unsigned long long g_rec_total = 0;

static int g_in_replay      = 0;  // suppress recording of our own replay CS
static int g_inside_ran     = 0;
static uint32_t g_inside_status = HL_WAIT_CS_STATUS_COMPLETED;
static unsigned long long g_trigger_k = 0;  // record chosen inside init (anchor path)
static int g_core_run_calls = 0;  // successful HL_ENGINE_CORE_RUN calls seen

static struct rec * rec_most_recent(unsigned i) {
    return &g_recs[(g_rec_head + H1222_RING - 1u - i) % H1222_RING];
}

static struct rec * find_seq(unsigned long long seq) {
    for (unsigned i = 0; i < g_rec_count; i++) {
        struct rec * r = rec_most_recent(i);
        if (r->seq == seq) {
            return r;
        }
    }
    return NULL;
}

static void rec_clear(struct rec * r) {
    uint32_t n = r->nchunks > H1222_MAX_CHUNKS ? H1222_MAX_CHUNKS : r->nchunks;
    for (uint32_t i = 0; i < n; i++) {
        if (r->chunks[i].bytes != NULL) {
            free(r->chunks[i].bytes);
        }
    }
    memset(r, 0, sizeof *r);
}

static int rec_replayable(const struct rec * r) {
    if (r->nchunks == 0 || r->nchunks > H1222_MAX_CHUNKS) {
        return 0;
    }
    for (uint32_t i = 0; i < r->nchunks; i++) {
        if (!r->chunks[i].have_bytes) {
            return 0;
        }
    }
    return 1;
}

static struct rec * trigger_record(void) {
    if (after_is_set()) {
        const unsigned long long want = after_workload();
        for (unsigned i = 0; i < g_rec_count; i++) {
            struct rec * r = rec_most_recent(i);
            if (r->k == want) {
                return r;
            }
        }
        return NULL;
    }
    if (!g_inside_ran) {
        return NULL;
    }
    for (unsigned i = 0; i < g_rec_count; i++) {
        struct rec * r = rec_most_recent(i);
        if (r->k == g_trigger_k) {
            return r;
        }
    }
    return NULL;
}

// copy one chunk's CB through the VA -> host table (or a guarded direct read).
// A non-upper-CP chunk is a 16-B CpDma packet at the chunk VA whose program
// follows at +c_cl_size (128) in the same mapping (scal_qman_gaudi2.cpp:94-101),
// so the whole [packet slot | padded program] region is captured.
static void rec_copy_chunk(struct rec_chunk * c, unsigned long long k, uint32_t i, uint64_t va) {
    if (c->cb_size == 0) {
        c->have_bytes = 1;  // nothing to copy
        return;
    }
    if (c->cb_size > H1222_CB_COPY_CAP) {
        fprintf(stderr, "[h1222-s1] WORKLOAD #%llu chunk[%u]: cb_size=%u > 0x%x -- CB copy skipped\n", k, i,
                c->cb_size, H1222_CB_COPY_CAP);
        return;
    }

    const void * src   = NULL;
    uint64_t     avail = 0;
    if (!map_find(va, &src, &avail)) {
        if (host_readable((const void *) (uintptr_t) va, (size_t) c->cb_size)) {
            src   = (const void *) (uintptr_t) va;
            avail = c->cb_size;
        }
    }
    if (src == NULL) {
        fprintf(stderr,
                "[h1222-s1] WORKLOAD #%llu chunk[%u]: cb_handle=0x%llx is not behind a host mapping -- "
                "CB copy skipped\n",
                k, i, (unsigned long long) va);
        return;
    }

    size_t want = c->cb_size;
    if (c->cb_size == H1222_CPDMA_PKT_SIZE && avail >= H1222_CPDMA_PKT_SIZE) {
        const uint8_t * p     = (const uint8_t *) src;
        const uint32_t  tsize = rd_u32le(p + 0);
        const uint32_t  ctl   = rd_u32le(p + 4);
        if (((ctl >> 24) & 0x1Fu) == H1222_PACKET_CP_DMA) {
            if (tsize == 0 || tsize > H1222_CB_COPY_CAP) {
                fprintf(stderr,
                        "[h1222-s1] WORKLOAD #%llu chunk[%u]: CpDma tsize=%u out of range -- not "
                        "replayable\n",
                        k, i, tsize);
                return;
            }
            const uint64_t prog_pad =
                ((uint64_t) tsize + (H1222_CPDMA_ALIGN - 1u)) & ~(uint64_t) (H1222_CPDMA_ALIGN - 1u);
            const uint64_t region = H1222_CPDMA_ALIGN + prog_pad;
            if (region > avail) {
                fprintf(stderr,
                        "[h1222-s1] WORKLOAD #%llu chunk[%u]: CpDma region %llu B exceeds the %llu B "
                        "mapping -- not replayable\n",
                        k, i, (unsigned long long) region, (unsigned long long) avail);
                return;
            }
            c->is_cpdma = 1;
            c->tsize    = tsize;
            c->src_addr = rd_u64le(p + 8);
            want        = (size_t) region;
        }
    }
    if ((uint64_t) want > avail) {
        fprintf(stderr,
                "[h1222-s1] WORKLOAD #%llu chunk[%u]: cb_size=%u exceeds the %llu B mapping -- clamping\n", k,
                i, c->cb_size, (unsigned long long) avail);
        want = (size_t) avail;
    }
    c->bytes = (uint8_t *) malloc(want);
    if (c->bytes == NULL) {
        fprintf(stderr, "[h1222-s1] WORKLOAD #%llu chunk[%u]: malloc(%u) failed -- CB copy skipped\n", k, i,
                (uint32_t) want);
        return;
    }
    memcpy(c->bytes, src, want);
    c->copied     = (uint32_t) want;
    c->have_bytes = c->is_cpdma ? 1 : (want == (size_t) c->cb_size);
}

static void print_chunk_head(char * head, size_t cap, const struct rec_chunk * c) {
    const uint32_t hn = c->copied > 32u ? 32u : c->copied;
    if (hn == 0) {
        snprintf(head, cap, "(none)");
        return;
    }
    static const char hex[] = "0123456789abcdef";
    for (uint32_t i = 0; i < hn; i++) {
        head[2u * i]      = hex[(c->bytes[i] >> 4) & 0xFu];
        head[2u * i + 1u] = hex[c->bytes[i] & 0xFu];
    }
    head[2u * hn] = '\0';
}

static void record_workload(struct hlthunk_cs_in * in, struct hlthunk_cs_out * out) {
    const unsigned slot = g_rec_head;
    g_rec_head = (g_rec_head + 1u) % H1222_RING;
    if (g_rec_count < H1222_RING) {
        g_rec_count++;
    }
    g_rec_total++;

    struct rec * r = &g_recs[slot];
    rec_clear(r);
    r->k   = g_rec_total;
    r->seq = out->seq;

    const struct hl_cs_chunk * ch = NULL;
    uint32_t                   n  = 0;
    if (in != NULL && in->chunks_execute != NULL && in->num_chunks_execute > 0) {
        ch = (const struct hl_cs_chunk *) in->chunks_execute;
        n  = in->num_chunks_execute;
    }
    if (ch == NULL) {
        fprintf(stderr, "[h1222-s1] WORKLOAD #%llu seq=%llu: no execute chunk -- not replayable\n", r->k,
                r->seq);
        return;
    }
    if (n > H1222_MAX_CHUNKS) {
        fprintf(stderr, "[h1222-s1] WORKLOAD #%llu seq=%llu: %u execute chunks > %u -- not replayable\n",
                r->k, r->seq, n, H1222_MAX_CHUNKS);
        return;
    }

    r->nchunks = n;
    for (uint32_t i = 0; i < n; i++) {
        struct rec_chunk * c = &r->chunks[i];
        c->queue_index    = ch[i].queue_index;
        c->cb_size        = ch[i].cb_size;
        c->cs_chunk_flags = ch[i].cs_chunk_flags;
        rec_copy_chunk(c, r->k, i, ch[i].cb_handle);
    }
    for (uint32_t i = 0; i < n; i++) {
        char head[2u * 32u + 1u];
        print_chunk_head(head, sizeof head, &r->chunks[i]);
        fprintf(stderr,
                "[h1222-s1] WORKLOAD #%llu chunk[%u] qid=%u size=%u flags=0x%x seq=%llu cpdma=%u tsize=%u "
                "head=%s\n",
                r->k, i, r->chunks[i].queue_index, r->chunks[i].cb_size, r->chunks[i].cs_chunk_flags, r->seq,
                r->chunks[i].is_cpdma, r->chunks[i].tsize, head);
    }
}

// ---------------------------------------------------------------------------
// one replay: every chunk laid out consecutively at 128-B alignment in one
// 4 KiB-aligned host buffer, mapped once, submitted as one multi-chunk CS.
// A CpDma chunk is self-contained: [128-B packet slot][program, padded to 128],
// with the packet's src_addr patched to the replay buffer -- so neither replay
// depends on scal's original mapping (unmapped before scal_init returns).
// ---------------------------------------------------------------------------
static uint32_t do_replay(int fd, const struct rec * r, const char * when) {
    const uint32_t qid0  = r->nchunks > 0 ? r->chunks[0].queue_index : 0u;
    const uint32_t size0 = r->nchunks > 0 ? r->chunks[0].cb_size : 0u;
    uint32_t       ncpdma = 0;

    uint64_t offs[H1222_MAX_CHUNKS];
    uint64_t total = 0;
    for (uint32_t i = 0; i < r->nchunks; i++) {
        offs[i] = total;
        const struct rec_chunk * c = &r->chunks[i];
        if (c->is_cpdma) {
            ncpdma++;
            total += (uint64_t) H1222_CPDMA_ALIGN +
                     (((uint64_t) c->tsize + (H1222_CPDMA_ALIGN - 1u)) & ~(uint64_t) (H1222_CPDMA_ALIGN - 1u));
        } else {
            total += ((uint64_t) c->cb_size + (H1222_CPDMA_ALIGN - 1u)) & ~(uint64_t) (H1222_CPDMA_ALIGN - 1u);
        }
    }
    uint32_t msz = (uint32_t) ((total + 4095u) & ~4095u);
    if (msz == 0) {
        msz = 4096u;
    }

    void * buf = NULL;
    if (posix_memalign(&buf, 4096u, (size_t) msz) != 0 || buf == NULL) {
        fprintf(stderr,
                "[h1222-s1] REPLAY %s (workload #%llu qid=%u size=%u chunks=%u cpdma=%u): -> ALLOC_FAILED "
                "after 0 us\n",
                when, r->k, qid0, size0, r->nchunks, ncpdma);
        return H1222_REPLAY_ALLOC_FAILED;
    }
    memset(buf, 0, (size_t) msz);
    for (uint32_t i = 0; i < r->nchunks; i++) {
        if (r->chunks[i].copied > 0) {
            memcpy((uint8_t *) buf + offs[i], r->chunks[i].bytes, (size_t) r->chunks[i].copied);
        }
    }

    host_map_fn_t  hm  = resolve_host_map();
    const uint64_t dev = (hm != NULL) ? hm(fd, buf, 0, (uint64_t) msz) : 0;
    if (dev == 0) {
        fprintf(stderr,
                "[h1222-s1] REPLAY %s (workload #%llu qid=%u size=%u chunks=%u cpdma=%u): -> MAP_FAILED "
                "after 0 us\n",
                when, r->k, qid0, size0, r->nchunks, ncpdma);
        return H1222_REPLAY_MAP_FAILED;
    }

    struct hl_cs_chunk chunks[H1222_MAX_CHUNKS];
    memset(chunks, 0, sizeof chunks);
    for (uint32_t i = 0; i < r->nchunks; i++) {
        chunks[i].cb_handle      = dev + offs[i];
        chunks[i].queue_index    = r->chunks[i].queue_index;
        chunks[i].cb_size        = r->chunks[i].cb_size;
        chunks[i].cs_chunk_flags = r->chunks[i].cs_chunk_flags;
        if (r->chunks[i].is_cpdma) {
            // keep tsize / ctl and every other byte; retarget the program fetch
            wr_u64le((uint8_t *) buf + offs[i] + 8, dev + offs[i] + H1222_CPDMA_ALIGN);
        }
    }

    struct hlthunk_cs_in in;
    memset(&in, 0, sizeof in);
    in.chunks_execute     = chunks;
    in.num_chunks_execute = r->nchunks;

    struct hlthunk_cs_out out;
    memset(&out, 0, sizeof out);

    const uint64_t t0  = now_us();
    cmd_fn_t       cf  = resolve_cmd();
    g_in_replay        = 1;
    const int      sret = (cf != NULL) ? cf(fd, &in, &out) : -1;
    uint32_t       st   = HL_WAIT_CS_STATUS_BUSY;
    int            wret = -1;
    if (sret == 0) {
        wait_fn_t wf = resolve_wait();
        if (wf != NULL) {
            wret = wf(fd, out.seq, timeout_us_budget(), &st);
        }
    }
    g_in_replay = 0;
    const uint64_t dt = now_us() - t0;

    // NB: buf stays mapped on purpose -- a BUSY CS may still read it, and the
    // fd close is the only teardown the public API offers.
    if (sret != 0) {
        fprintf(stderr,
                "[h1222-s1] REPLAY %s (workload #%llu qid=%u size=%u chunks=%u cpdma=%u): -> SUBMIT_FAILED "
                "(submit rc=%d) after %llu us\n",
                when, r->k, qid0, size0, r->nchunks, ncpdma, sret, (unsigned long long) dt);
        return H1222_REPLAY_SUBMIT_FAILED;
    }
    fprintf(stderr,
            "[h1222-s1] REPLAY %s (workload #%llu qid=%u size=%u chunks=%u cpdma=%u): -> %s (wait rc=%d "
            "status=%u) after %llu us\n",
            when, r->k, qid0, size0, r->nchunks, ncpdma, status_name(st), wret, st,
            (unsigned long long) dt);
    return st;
}

// ---------------------------------------------------------------------------
// the interposed thunk calls
// ---------------------------------------------------------------------------
int hlthunk_command_submission(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out) {
    cmd_fn_t fn = resolve_cmd();
    if (fn == NULL) {
        fprintf(stderr, "[h1222-s1] hlthunk_command_submission: real symbol not resolved\n");
        return -1;
    }
    const int rc = fn(fd, in, out);
    if (rc == 0 && !g_in_replay && out != NULL && mode_replay()) {
        record_workload(in, out);
    }
    return rc;
}

int hlthunk_wait_for_cs(int fd, uint64_t seq, uint64_t timeout_us, uint32_t * status) {
    wait_fn_t fn = resolve_wait();
    if (fn == NULL) {
        fprintf(stderr, "[h1222-s1] hlthunk_wait_for_cs: real symbol not resolved\n");
        return -1;
    }
    const int rc = fn(fd, seq, timeout_us, status);
    if (!g_in_replay && mode_replay() && status != NULL && *status == HL_WAIT_CS_STATUS_COMPLETED) {
        struct rec * r = find_seq(seq);
        if (r != NULL) {
            r->completed = 1;
            if (!g_inside_ran) {
                const int explicit_after = after_is_set();
                const int trigger = explicit_after ? (r->k == after_workload())
                                                   : (g_core_run_calls >= core_runs());
                if (trigger) {
                    g_inside_ran = 1;
                    g_trigger_k  = r->k;
                    if (explicit_after) {
                        if (g_core_run_calls < core_runs()) {
                            fprintf(stderr,
                                    "[h1222-s1] NOTE: H1222_S1_AFTER selected workload #%llu but only %d "
                                    "CORE_RUN call(s) precede it (the configEngines runCores fence follows "
                                    "CORE_RUN #%d) -- check the WORKLOAD lines\n",
                                    r->k, g_core_run_calls, core_runs());
                        }
                    } else {
                        fprintf(stderr,
                                "[h1222-s1] TRIGGER: workload #%llu is the first completed submission after "
                                "%d CORE_RUN call(s)\n",
                                r->k, g_core_run_calls);
                    }
                    if (rec_replayable(r)) {
                        g_inside_status = do_replay(fd, r, "inside scal_init");
                    } else {
                        fprintf(stderr,
                                "[h1222-s1] REPLAY inside scal_init: NO CB BYTES FOR WORKLOAD #%llu "
                                "(the copy was skipped)\n",
                                r->k);
                        g_inside_status = H1222_REPLAY_NO_BYTES;
                    }
                }
            }
        }
    }
    return rc;
}

uint64_t hlthunk_host_memory_map(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size) {
    host_map_fn_t fn = resolve_host_map();
    if (fn == NULL) {
        return 0;
    }
    const uint64_t va = fn(fd, host_virt_addr, hint_addr, host_size);
    if (va != 0) {
        map_add(va, host_virt_addr, host_size);
    }
    return va;
}

int hlthunk_engines_command(int fd, const uint32_t * engine_ids, uint32_t num_engines, int command) {
    engines_fn_t fn = resolve_engines();
    const int    rc = (fn != NULL) ? fn(fd, engine_ids, num_engines, command) : -1;
    static int   calls = 0;
    calls++;
    if (command == HL_ENGINE_CORE_RUN && rc == 0) {
        g_core_run_calls++;
    }
    fprintf(stderr, "[h1222-s1] hlthunk_engines_command #%d (fd=%d n=%u command=%d) rc=%d\n", calls, fd,
            num_engines, command, rc);
    // the original nop probe only
    if (!mode_replay() && rc == 0 && num_engines > 0 && calls <= 4) {
        probe(fd, calls);
    }
    return rc;
}

// ---------------------------------------------------------------------------
// the original nop probe (H1222_S1_MODE=nop), unchanged
// ---------------------------------------------------------------------------
static int probe(int fd, int tag) {
    static uint64_t * cb     = NULL;
    static uint64_t   cb_dev = 0;
    const uint32_t   qid     = (uint32_t) (getenv("H1222_S1_QID") ? strtoul(getenv("H1222_S1_QID"), NULL, 0) : 4u);
    const uint64_t   budget  = getenv("H1222_S1_TIMEOUT_US") ? strtoull(getenv("H1222_S1_TIMEOUT_US"), NULL, 0)
                                                            : 1000000ull;
    if (cb == NULL) {
        cb = (uint64_t *) aligned_alloc(64, 64);
        if (cb == NULL) {
            fprintf(stderr, "[h1222-s1] probe %d: aligned_alloc failed\n", tag);
            return -1;
        }
        memset(cb, 0, 64);
        // eight NOP packets, each with the msg barrier: a full cache line, and no
        // zero word is ever parsed as a packet (scal's resetQMANs ends on Nop(true,0,0))
        for (unsigned k = 0; k < 8; k++) {
            cb[2 * k + 1] = 0x8A000000ull;  // PACKET_NOP | msg_barrier
        }
        cb_dev = hlthunk_host_memory_map(fd, cb, 0, 64);
        fprintf(stderr, "[h1222-s1] nop CB host=%p device=0x%llx qid=%u budget=%llu us\n", (void *) cb,
                (unsigned long long) cb_dev, qid, (unsigned long long) budget);
    }
    if (cb_dev == 0) {
        fprintf(stderr, "[h1222-s1] probe %d: host map failed -- no submission\n", tag);
        return -1;
    }
    struct hl_cs_chunk ch;
    memset(&ch, 0, sizeof ch);
    ch.cb_handle      = cb_dev;
    ch.queue_index    = qid;
    ch.cb_size        = 64;
    ch.cs_chunk_flags = HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
    struct hlthunk_cs_in in;
    memset(&in, 0, sizeof in);
    in.chunks_execute    = &ch;
    in.num_chunks_execute = 1;
    struct hlthunk_cs_out out;
    memset(&out, 0, sizeof out);
    const uint64_t t0 = now_us();
    const int      rc = hlthunk_command_submission(fd, &in, &out);
    if (rc != 0 || out.status != 0) {
        fprintf(stderr, "[h1222-s1] PROBE %d (inside scal_init): submit rc=%d status=%u -- not submitted\n", tag, rc,
                out.status);
        return -1;
    }
    uint32_t st  = HL_WAIT_CS_STATUS_BUSY;
    const int wr = hlthunk_wait_for_cs(fd, out.seq, budget, &st);
    fprintf(stderr, "[h1222-s1] PROBE %d (inside scal_init): qid=%u seq=%llu -> %s (wait rc=%d status=%u) after "
                    "%llu us\n",
            tag, qid, (unsigned long long) out.seq, status_name(st), wr, st,
            (unsigned long long) (now_us() - t0));
    return st == HL_WAIT_CS_STATUS_COMPLETED ? 0 : 1;
}

// ---------------------------------------------------------------------------
// dlsym interposition: the rung resolves scal_init with dlsym(hscal, ...),
// which LD_PRELOAD symbol interposition cannot see. Interposing dlsym (which
// the rung DOES call through its PLT) lets us hand back a wrapper.
// ---------------------------------------------------------------------------
static void * g_scal_handle = NULL;
static int    h1222_scal_init_wrapper(int fd, const char * cfg, void ** handle, void * arg);

void * dlsym(void * handle, const char * name) {
    dlsym_fn_t rf = get_real_dlsym();
    if (rf == NULL) {
        fprintf(stderr, "[h1222-s1] dlsym: no real dlsym -- cannot forward '%s'\n",
                name != NULL ? name : "(null)");
        return NULL;
    }
    if (name != NULL && strcmp(name, "scal_init") == 0) {
        g_scal_handle = handle;
        if (mode_replay()) {
            union {
                int (*fn)(int, const char *, void **, void *);
                void * p;
            } u;
            u.fn = h1222_scal_init_wrapper;
            return u.p;
        }
        // nop mode: the old probe path, no wrapper
        return rf(handle, name);
    }
    return rf(handle, name);
}

static int h1222_scal_init_wrapper(int fd, const char * cfg, void ** handle, void * arg) {
    static scal_init_fn_t real_init = NULL;
    if (real_init == NULL) {
        dlsym_fn_t rf = get_real_dlsym();
        if (rf != NULL && g_scal_handle != NULL) {
            real_init = (scal_init_fn_t) rf(g_scal_handle, "scal_init");
        }
        if (real_init == NULL && rf != NULL) {
            real_init = (scal_init_fn_t) rf(RTLD_NEXT, "scal_init");
        }
    }
    if (real_init == NULL) {
        fprintf(stderr, "[h1222-s1] scal_init: the real symbol could not be resolved\n");
        return -1;
    }

    const int rc = real_init(fd, cfg, handle, arg);
    if (rc == 0 && mode_replay()) {
        struct rec * r = trigger_record();
        if (r == NULL || !rec_replayable(r)) {
            fprintf(stderr, "[h1222-s1] REPLAY after scal_init: NO TRIGGER WORKLOAD RECORDED\n");
        } else if (g_inside_ran && g_inside_status != HL_WAIT_CS_STATUS_COMPLETED) {
            fprintf(stderr,
                    "[h1222-s1] REPLAY after scal_init: SKIPPED -- the inside-init replay left the CS "
                    "%s (no retry, no further submission)\n",
                    status_name(g_inside_status));
        } else {
            do_replay(fd, r, "after scal_init");
        }
    }
    return rc;
}
