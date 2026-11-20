/* h612: a malloc-table interposer that names the call site of a DOUBLE FREE.
 * Tracks malloc/calloc/realloc/posix_memalign/memalign/aligned_alloc.
 * A free is a DOUBLE FREE iff the pointer is not live but WAS freed before;
 * an untracked (foreign) pointer is passed through silently.
 * Build: gcc -shared -fPIC -O2 -o libdf.so h612_df.c -ldl
 * Run:   LD_PRELOAD=/mnt/build_gaudi/libdf.so GAUDI_MMEMAT_ARM=map ./gaudi-bringup mme_mulmat */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void *(*r_malloc)(size_t);
static void  (*r_free)(void *);
static void *(*r_calloc)(size_t, size_t);
static void *(*r_realloc)(void *, size_t);
static int   (*r_posix_memalign)(void **, size_t, size_t);
static void *(*r_memalign)(size_t, size_t);

#define TBITS 19
#define TSIZE (1u << TBITS)
#define TOMB  ((void *) 1)
static void  *live_t[TSIZE], *dead_t[TSIZE];
static size_t live_s[TSIZE];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static __thread int busy;
static int reported;

static inline size_t hsh(void *p) {
    uint64_t x = (uint64_t) p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x & (TSIZE - 1);
}
static void ins_live(void *p, size_t n) {
    if (!p) return;
    size_t i = hsh(p);
    for (size_t k = 0; k < TSIZE; k++) {
        size_t j = (i + k) & (TSIZE - 1);
        if (live_t[j] == p) { live_s[j] = n; return; }
        if (live_t[j] == NULL || live_t[j] == TOMB) { live_t[j] = p; live_s[j] = n; return; }
    }
}
static int del_live(void *p, size_t *n) {
    if (!p) return 0;
    size_t i = hsh(p);
    for (size_t k = 0; k < TSIZE; k++) {
        size_t j = (i + k) & (TSIZE - 1);
        if (live_t[j] == p) { if (n) *n = live_s[j]; live_t[j] = TOMB; return 1; }
        if (live_t[j] == NULL) return 0;
    }
    return 0;
}
static void ins_dead(void *p) {
    if (!p) return;
    size_t i = hsh(p);
    for (size_t k = 0; k < TSIZE; k++) {
        size_t j = (i + k) & (TSIZE - 1);
        if (dead_t[j] == p) return;
        if (dead_t[j] == NULL) { dead_t[j] = p; return; }
    }
}
static int was_dead(void *p) {
    if (!p) return 0;
    size_t i = hsh(p);
    for (size_t k = 0; k < TSIZE; k++) {
        size_t j = (i + k) & (TSIZE - 1);
        if (dead_t[j] == p) return 1;
        if (dead_t[j] == NULL) return 0;
    }
    return 0;
}

__attribute__((constructor)) static void init(void) {
    r_malloc  = dlsym(RTLD_NEXT, "malloc");
    r_free    = dlsym(RTLD_NEXT, "free");
    r_calloc  = dlsym(RTLD_NEXT, "calloc");
    r_realloc = dlsym(RTLD_NEXT, "realloc");
    r_posix_memalign = dlsym(RTLD_NEXT, "posix_memalign");
    r_memalign = dlsym(RTLD_NEXT, "memalign");
}

static void stack(const char *tag, void *p) {
    void *bt[40];
    int n = backtrace(bt, 40);
    char line[256];
    int k = snprintf(line, sizeof line, "\n[h612] %s %p, frames=%d\n", tag, p, n);
    if (write(2, line, (size_t) k) < 0) return;
    for (int i = 0; i < n; i++) {
        Dl_info di;
        if (dladdr(bt[i], &di) && di.dli_fname) {
            k = snprintf(line, sizeof line, "  #%d %s+0x%llx\n", i, di.dli_fname,
                         (unsigned long long) ((uintptr_t) bt[i] - (uintptr_t) di.dli_fbase));
        } else {
            k = snprintf(line, sizeof line, "  #%d %p\n", i, bt[i]);
        }
        if (write(2, line, (size_t) k) < 0) return;
    }
}

void *malloc(size_t n) {
    if (!r_malloc) init();
    if (busy) return r_malloc(n);
    busy = 1;
    void *p = r_malloc(n);
    pthread_mutex_lock(&mu); ins_live(p, n); pthread_mutex_unlock(&mu);
    busy = 0;
    return p;
}
void *calloc(size_t a, size_t b) {
    if (!r_calloc) init();
    if (busy) return r_calloc(a, b);
    busy = 1;
    void *p = r_calloc(a, b);
    pthread_mutex_lock(&mu); ins_live(p, a * b); pthread_mutex_unlock(&mu);
    busy = 0;
    return p;
}
void *realloc(void *q, size_t n) {
    if (!r_realloc) init();
    if (busy) return r_realloc(q, n);
    busy = 1;
    void *p = r_realloc(q, n);
    pthread_mutex_lock(&mu);
    if (q) (void) del_live(q, NULL);
    ins_live(p, n);
    pthread_mutex_unlock(&mu);
    busy = 0;
    return p;
}
int posix_memalign(void **m, size_t a, size_t n) {
    if (!r_posix_memalign) init();
    if (busy) return r_posix_memalign(m, a, n);
    busy = 1;
    int rc = r_posix_memalign(m, a, n);
    if (rc == 0) { pthread_mutex_lock(&mu); ins_live(*m, n); pthread_mutex_unlock(&mu); }
    busy = 0;
    return rc;
}
void *memalign(size_t a, size_t n) {
    if (!r_memalign) init();
    if (busy) return r_memalign(a, n);
    busy = 1;
    void *p = r_memalign(a, n);
    pthread_mutex_lock(&mu); ins_live(p, n); pthread_mutex_unlock(&mu);
    busy = 0;
    return p;
}
void free(void *p) {
    if (!r_free) init();
    if (!p) { r_free(p); return; }
    if (busy) { r_free(p); return; }
    busy = 1;
    size_t n = 0;
    pthread_mutex_lock(&mu);
    int was_live = del_live(p, &n);
    int dup = 0;
    if (!was_live) {
        dup = was_dead(p);
        if (dup && !reported) reported = 1;
        else if (!dup) ins_dead(p);   /* foreign pointer: remember it, pass through */
    } else {
        ins_dead(p);
    }
    pthread_mutex_unlock(&mu);
    if (dup) {
        if (reported) stack("DOUBLE FREE", p);
        _exit(134);
    }
    busy = 0;
    r_free(p);
}
