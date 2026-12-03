// h1222 S1 -- where inside scal_init does a user command submission stop
// completing?  (mme-code-research.md 11.179 B; plans/h1222.)
//
// scal's own init submits eight workloads after resetQMANs and waits each to
// HL_WAIT_CS_STATUS_COMPLETED (scal_qman_gaudi2.cpp submitQmanWkld). The last
// of them is runCores() inside configEngines(): it first asks the KMD to run
// the cores (hlthunk_engines_command(.., HL_ENGINE_CORE_RUN)) and then submits
// a fence-0 packet per core QMAN. Only configureStreams() (priorities) and
// activateEngines() (the canary that starts the firmware's post-init) follow.
//
// This shim interposes hlthunk_engines_command. Right after each successful
// call it submits ONE command buffer of its own -- the same API, flags and
// host-mapped-CB class scal's workloads use (scal_qman_gaudi2.cpp:60-150) --
// carrying a single NOP packet, on the queue the environment names (default 4 =
// PDMA_1_0, the queue scal's own init copies on), and waits for it with a
// bounded timeout. Both statuses go to stderr. The "after init" half of the
// bisect is already on record: h656 arm 0, h660, h677 -- BUSY on qids 0, 1, 4
// and 20, with the same API and flags.
//
//   H1222_S1_QID         queue index (default 4)
//   H1222_S1_TIMEOUT_US  wait budget per probe (default 1000000)
//
// A probe that stays BUSY is left pending: there is no CS abort in the public
// API, so the fd close resets the device (the h660 teardown). That is the
// unexpected outcome, and it is still the datum.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000ull + (uint64_t) (ts.tv_nsec / 1000);
}

static const char * status_name(uint32_t s) {
    switch (s) {
        case 0: return "COMPLETED";
        case 1: return "BUSY";
        case 2: return "ABORTED";
        case 3: return "TIMEDOUT";
        default: return "?";
    }
}

// one NOP-only command buffer on `qid`; returns 0 iff it COMPLETED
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

int hlthunk_engines_command(int fd, const uint32_t * engine_ids, uint32_t num_engines, int command) {
    static int (*real_fn)(int, const uint32_t *, uint32_t, int) = NULL;
    if (real_fn == NULL) {
        real_fn = (int (*)(int, const uint32_t *, uint32_t, int)) dlsym(RTLD_NEXT, "hlthunk_engines_command");
    }
    const int rc = real_fn ? real_fn(fd, engine_ids, num_engines, command) : -1;
    static int calls = 0;
    calls++;
    fprintf(stderr, "[h1222-s1] hlthunk_engines_command #%d (fd=%d n=%u command=%d) rc=%d\n", calls, fd, num_engines,
            command, rc);
    if (rc == 0 && num_engines > 0 && calls <= 4) {
        probe(fd, calls);
    }
    return rc;
}
