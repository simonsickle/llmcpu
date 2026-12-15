#pragma once

// Included from ggml-cpu.c after its atomic definitions and pause helper.
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <sched.h>
#include <stdbool.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if defined(SYS_futex) && defined(FUTEX_WAIT_PRIVATE) && defined(FUTEX_WAKE_PRIVATE)
#define LLMCPU_LINUX_FUTEX 1

static unsigned llmcpu_spin_limit(unsigned fallback) {
    const char * value = getenv("LLMCPU_SYNC_SPINS");
    char * end = NULL;
    const long spins = value ? strtol(value, &end, 10) : -1;
    const unsigned limit = spins >= 0 && spins <= 65536 && end != value && !*end ? (unsigned)spins : fallback;
    if (getenv("LLMCPU_TRACE")) fprintf(stderr, "llmcpu thread sync spins %u\n", limit);
    return limit;
}

// A requested mask can widen taskset but cannot widen an external
// cpuset. A negative result means to check a worker after binding.
// Strict pinning gives each worker a different singleton, so retain
// the requested pool width. Quotas limit CPU time, not concurrency.
static int llmcpu_pool_capacity(const bool * mask, size_t length, bool strict) {
    int n = 0;
    for (size_t i = 0; i < length; ++i) n += mask[i];
#if defined(CPU_COUNT)
    if (!n || !strict) {
        const int saved = errno;
        cpu_set_t available;
        const bool known = !sched_getaffinity(0, sizeof(available), &available);
        errno = saved;
        if (!known) return n;
        if (!n) return CPU_COUNT(&available);
        for (size_t i = 0; i < length; ++i)
            if (mask[i] && (i >= CPU_SETSIZE || !CPU_ISSET(i, &available))) return -1;
    }
#else
    (void) strict;
#endif
    return n; // unknown when zero
}

// The kernel compares the entire word before parking. If the last arrival
// wins the race between registration and WAIT, the syscall returns EAGAIN.
static __attribute__((noinline)) void llmcpu_park(atomic_int * phase, int generation) {
    const int waiting = generation | 1;
    int observed = atomic_load_explicit(phase, memory_order_acquire);
    if (observed == generation) {
        if (!atomic_compare_exchange_strong_explicit(phase, &observed, waiting,
                    memory_order_acq_rel, memory_order_acquire) && observed != waiting) return;
    } else if (observed != waiting) {
        return;
    }

    // Bound the wait in case the host permits WAIT but denies WAKE.
    const struct timespec timeout = {0, 20000000};
    const int saved = errno;
    while (atomic_load_explicit(phase, memory_order_acquire) == waiting) {
        const long result = syscall(SYS_futex, phase, FUTEX_WAIT_PRIVATE, waiting, &timeout, NULL, 0);
        if (result < 0 && errno != EINTR && errno != EAGAIN && errno != ETIMEDOUT) {
            // Keep participating in this generation even without futex support.
            while (atomic_load_explicit(phase, memory_order_acquire) == waiting) sched_yield();
            break;
        }
    }
    errno = saved;
}

static __attribute__((noinline)) void llmcpu_wake(atomic_int * phase) {
    const int saved = errno;
    while (syscall(SYS_futex, phase, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0) < 0 && errno == EINTR) {}
    errno = saved;
}

// Every arrival publishes its preceding work to the next RMW. The final
// arrival inherits the whole chain and releases it by advancing the phase.
// One bit records possible sleepers, leaving 31 bits for the generation.
static inline void llmcpu_linux_barrier(atomic_int * graph, atomic_int * arrivals, atomic_int * phase,
                                        unsigned mask, unsigned spins) {
    const int n = atomic_load_explicit(graph, memory_order_relaxed) & mask;
    if (n <= 1) return;
    const int generation = atomic_load_explicit(phase, memory_order_relaxed) & ~1;
    if (atomic_fetch_add_explicit(arrivals, 1, memory_order_acq_rel) == n-1) {
        atomic_store_explicit(arrivals, 0, memory_order_relaxed);
        // Avoid signed overflow crossing the sign bit. -2 wraps to zero.
        const int next = generation == INT_MAX-1 ? INT_MIN : generation+2;
        const int previous = atomic_exchange_explicit(phase, next, memory_order_release);
        if (previous & 1) llmcpu_wake(phase);
        return;
    }
    for (unsigned i=0; i<spins; ++i) {
        const int observed = atomic_load_explicit(phase, memory_order_acquire);
        if ((observed & ~1) != generation) return;
        ggml_thread_cpu_relax();
    }
    llmcpu_park(phase, generation);
}
#endif
