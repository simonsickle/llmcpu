// Included in ggml-cpu.c after the thread pool definition. This file
// uses ggml's own atomic types. A worker count can change between graphs,
// so the assembly reads it from the same word as the original barrier.
extern void llmcpu_barrier(volatile void *, volatile void *, volatile void *, unsigned);

#if defined(__linux__) && !defined(GGML_USE_OPENMP) && !defined(GGML_TSAN_ENABLED) && ATOMIC_INT_LOCK_FREE == 2
#if defined(__has_include)
#if __has_include(<linux/futex.h>) && __has_include(<sys/syscall.h>)
#include "sync_linux.h"
#endif
#endif
#endif

static int llmcpu_sync_mode(void) {
#if defined(GGML_USE_OPENMP) || defined(GGML_TSAN_ENABLED)
    return 0;
#else
    const char * stock = getenv("LLMCPU_STOCK");
    const char * value = getenv("LLMCPU_SYNC");
    if (sizeof(atomic_int) != 4 || !stock || strcmp(stock, "0") || !value) return 0;
    const int mode = atoi(value);
#ifdef LLMCPU_LINUX_FUTEX
    if (mode == 4 && !strcmp(value,"4") && _Alignof(atomic_int) >= 4) {
        if (getenv("LLMCPU_TRACE")) fprintf(stderr, "llmcpu thread sync mode 4\n");
        return 4;
    }
#endif
    if (mode < 1 || mode > 3) return 0;
    if (getenv("LLMCPU_TRACE")) fprintf(stderr, "llmcpu thread sync mode %d\n", mode);
    return mode;
#endif
}

#ifdef LLMCPU_LINUX_FUTEX
enum { LLMCPU_SYNC_ON_BIND = 8 }; // internal, resolved before pool creation returns

static int llmcpu_auto_sync(int capacity, int workers, unsigned * spins) {
    if (capacity <= 0 || workers <= capacity) return 0;
    *spins = llmcpu_spin_limit(0);
    if (getenv("LLMCPU_TRACE")) {
        fprintf(stderr, "llmcpu thread sync automatic %d workers %d CPUs\n", workers, capacity);
        fprintf(stderr, "llmcpu thread sync mode 4\n");
    }
    return 4;
}

static int llmcpu_pool_sync(const bool * mask, size_t length, int workers, bool strict, unsigned * spins) {
    const int selected = llmcpu_sync_mode();
    if (selected == 4) *spins = llmcpu_spin_limit(1024);
    // An explicit mode (including 0) always takes precedence.
    const char * stock = getenv("LLMCPU_STOCK");
    if (getenv("LLMCPU_SYNC") || !stock || strcmp(stock, "0") || workers < 2 ||
        sizeof(atomic_int) != 4 || _Alignof(atomic_int) < 4) return selected;
    const int capacity = llmcpu_pool_capacity(mask, length, strict);
    if (capacity < 0) return LLMCPU_SYNC_ON_BIND;
    return llmcpu_auto_sync(capacity, workers, spins);
}

// Only worker one can update this mode. The creator checks it before
// pthread_create and then under the mutex. No graph has started yet.
static void llmcpu_worker_bound(struct ggml_threadpool * tp, bool bound) {
    if (tp->llmcpu_sync != LLMCPU_SYNC_ON_BIND) return;
    const int capacity = bound ? llmcpu_pool_capacity(NULL, 0, false) : 0;
    if (capacity > 0 && getenv("LLMCPU_TRACE"))
        fprintf(stderr, "llmcpu thread sync bound %d workers %d CPUs\n", tp->n_threads, capacity);
    const int selected = llmcpu_auto_sync(capacity, tp->n_threads, &tp->llmcpu_spins);
    pthread_mutex_lock(&tp->mutex);
    tp->llmcpu_sync = selected;
    pthread_cond_broadcast(&tp->cond);
    pthread_mutex_unlock(&tp->mutex);
}

static void llmcpu_wait_for_binding(struct ggml_threadpool * tp) {
    pthread_mutex_lock(&tp->mutex);
    while (tp->llmcpu_sync == LLMCPU_SYNC_ON_BIND)
        pthread_cond_wait(&tp->cond, &tp->mutex);
    pthread_mutex_unlock(&tp->mutex);
}
#endif

static inline int llmcpu_read_word(struct ggml_threadpool * tp, atomic_int * p) {
#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
    // In the pinned x64 MSVC build atomic_int is an aligned volatile
    // LONG. A relaxed read can use a single load. The separate work-start
    // fence and the writes to both work and abort flags remain unchanged.
    if (tp->llmcpu_sync & 2) return *p;
#else
    (void)tp;
#endif
    return atomic_load_explicit(p, memory_order_relaxed);
}

// A separate CPU server can have workers pinned to exactly these same
// logical processors. The operating system may time-slice the two sets
// while each set waits on the other members of its own barrier. Park
// just the coordinator of the next graph *before* it wakes any workers.
// The mutex contains no model state and its lifetime is one pool handle.
#if defined(_WIN32) && !defined(GGML_USE_OPENMP)
static void * llmcpu_gate_open(void) {
    const char * group = getenv("LLMCPU_SHARED_GROUP");
    const char * stock = getenv("LLMCPU_STOCK");
    if (!group || !group[0] || group[1] || group[0]<'1' || group[0]>'9' ||
        !stock || strcmp(stock,"0")) return NULL;
    char name[] = "Local\\llmcpu-graph-0";
    name[sizeof(name)-2] = group[0];
    HANDLE gate = CreateMutexA(NULL, FALSE, name);
    if (!gate) fprintf(stderr,"llmcpu shared cores unavailable\n");
    else if (getenv("LLMCPU_TRACE")) fprintf(stderr,"llmcpu shared cores group %c\n",group[0]);
    return gate;
}

static void llmcpu_gate_close(struct ggml_threadpool * tp) {
    if (tp->llmcpu_gate) {
        CloseHandle((HANDLE)tp->llmcpu_gate);
        tp->llmcpu_gate = NULL;
    }
}

static bool llmcpu_gate_enter(struct ggml_threadpool * tp, int n_threads) {
    if (!tp->llmcpu_gate || n_threads<=1) return false;
    const DWORD result=WaitForSingleObject((HANDLE)tp->llmcpu_gate,30000);
    // A terminated owner leaves no partially shared state to recover.
    if (result==WAIT_OBJECT_0 || result==WAIT_ABANDONED) {
        if (!tp->llmcpu_gate_seen) {
            tp->llmcpu_gate_seen = true;
            if (getenv("LLMCPU_TRACE")) fprintf(stderr,"llmcpu shared cores acquired\n");
        }
        return true;
    }
    // Coordination is optional. Don't repeatedly wait on a stuck peer.
    fprintf(stderr,"llmcpu shared cores wait failed\n");
    llmcpu_gate_close(tp);
    return false;
}

static void llmcpu_gate_leave(struct ggml_threadpool * tp) {
    if (!ReleaseMutex((HANDLE)tp->llmcpu_gate)) {
        fprintf(stderr,"llmcpu shared cores release failed\n");
        llmcpu_gate_close(tp);
    }
}
#endif
