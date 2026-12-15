// Standalone Linux test. Build with cc -O2 -std=gnu11 -pthread tests/sync_linux.c.
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Barrier check failed at line %d\n", __LINE__); abort(); } } while (0)

// Intercept only this test's barrier calls. The ordinary case uses the
// real kernel. The other cases inject outcomes that are rare on demand.
enum fault { NORMAL, INTERRUPT, DENY_WAIT, DENY_WAKE };
static enum fault fault;
static atomic_int waits, wakes;
static long test_futex(long number, atomic_int * word, int op, int value,
                       const struct timespec * timeout, void * second, int arg) {
    CHECK(number == SYS_futex);
    if (op == FUTEX_WAIT_PRIVATE) {
        const int call = atomic_fetch_add(&waits, 1);
        CHECK((value & 1) && timeout);
        if (fault == INTERRUPT && call < 3) {
            if (call == 2) return 0; // spurious successful return
            errno = call == 0 ? EINTR : EAGAIN;
            return -1;
        }
        if (fault == DENY_WAIT) { errno = ENOSYS; return -1; }
    } else {
        CHECK(op == FUTEX_WAKE_PRIVATE && value == INT_MAX);
        atomic_fetch_add(&wakes, 1);
        if (fault == DENY_WAKE) { errno = EPERM; return -1; }
    }
    return syscall(number, word, op, value, timeout, second, arg);
}

struct ggml_threadpool {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int n_threads, llmcpu_sync;
    unsigned llmcpu_spins;
};
static inline void ggml_thread_cpu_relax(void) { __asm__ volatile("pause" ::: "memory"); }
#define syscall test_futex
#include "../src/desktop/sync.inc"
#undef syscall

#ifndef LLMCPU_LINUX_FUTEX
#error Linux futex support required
#endif

static _Alignas(64) atomic_int graph, arrivals, phase;
static atomic_int slots[16];
static unsigned spins, team, repeats;

static void barrier(void) {
    errno = EDOM;
    llmcpu_linux_barrier(&graph, &arrivals, &phase, 0xffff, spins);
    CHECK(errno == EDOM);
}

static void * worker(void * arg) {
    const unsigned rank = (unsigned)(uintptr_t)arg;
    for (unsigned i=0; i<repeats; ++i) {
        atomic_store_explicit(slots+rank, (int)(i*32+rank), memory_order_relaxed);
        // Delay the final entrant until registration, including any
        // injected spurious returns. Later entrants see the low bit set.
        if (!i && team > 1 && rank == 0) {
            while (atomic_load(&waits) < (fault == INTERRUPT ? 4 : 1) ||
                    atomic_load(&arrivals) != (int)team-1) sched_yield();
            CHECK(atomic_load(&phase) & 1);
        } else if (!i && rank > 1) {
            while (!(atomic_load(&phase) & 1)) sched_yield();
        }
        barrier();
        for (unsigned j=0; j<team; ++j)
            CHECK(atomic_load_explicit(slots+j, memory_order_relaxed) == (int)(i*32+j));
        barrier(); // no overwrite before all readers finish
    }
    return NULL;
}

static void run(unsigned n, unsigned count, unsigned limit, enum fault inject) {
    pthread_t threads[16];
    const unsigned start = (unsigned)atomic_load(&phase);
    team=n; repeats=count; spins=limit; fault=inject;
    atomic_store(&graph, (int)(0x31af0000u | n));
    atomic_store(&waits, 0);
    atomic_store(&wakes, 0);
    for (unsigned i=1; i<n; ++i)
        CHECK(!pthread_create(threads+i, NULL, worker, (void *)(uintptr_t)i));
    worker(NULL);
    for (unsigned i=1; i<n; ++i) CHECK(!pthread_join(threads[i], NULL));
    CHECK(!atomic_load(&arrivals));
    CHECK((unsigned)atomic_load(&phase) == start+(n==1 ? 0u : 4u*count));
    CHECK(n == 1 ? !atomic_load(&waits) && !atomic_load(&wakes) :
                   atomic_load(&waits) && atomic_load(&wakes));
}

static void * bind_worker(void * data) {
    llmcpu_worker_bound(data, true);
    return NULL;
}

static void check_affinity(void) {
    cpu_set_t available;
    if (sched_getaffinity(0, sizeof(available), &available)) return;
    const int count = CPU_COUNT(&available);
    if (count < 1 || count == CPU_SETSIZE) return;
    bool mask[CPU_SETSIZE] = {false};
    int outside = 0;
    for (size_t i=0; i<CPU_SETSIZE; ++i) {
        mask[i] = CPU_ISSET(i, &available);
        if (!mask[i]) outside = (int)i;
    }
    unsetenv("LLMCPU_SYNC_SPINS");
    CHECK(llmcpu_pool_sync(mask,CPU_SETSIZE,count+1,false,&spins)==4);
    mask[outside] = true;
    CHECK(!llmcpu_pool_sync(mask,CPU_SETSIZE,count+1,true,&spins));
    setenv("LLMCPU_SYNC", "0", 1);
    CHECK(!llmcpu_pool_sync(mask,CPU_SETSIZE,count+1,false,&spins));
    unsetenv("LLMCPU_SYNC");

    // Simulate one unavailable CPU. No test changes affinity. A successful
    // bind on this worker reports exactly the CPUs inherited from the parent.
    struct ggml_threadpool pool = {
        .mutex=PTHREAD_MUTEX_INITIALIZER, .cond=PTHREAD_COND_INITIALIZER,
        .n_threads=count+1
    };
    pool.llmcpu_sync = llmcpu_pool_sync(mask,CPU_SETSIZE,count+1,false,&spins);
    CHECK(pool.llmcpu_sync == LLMCPU_SYNC_ON_BIND);
    llmcpu_worker_bound(&pool, false);
    llmcpu_wait_for_binding(&pool);
    CHECK(!pool.llmcpu_sync); // failed to bind, no positive evidence

    setenv("LLMCPU_SYNC_SPINS", "9", 1);
    for (int i=0; i<16; ++i) {
        pthread_t thread;
        pool.llmcpu_sync = LLMCPU_SYNC_ON_BIND;
        CHECK(!pthread_create(&thread,NULL,bind_worker,&pool));
        if (i%2) CHECK(!pthread_join(thread,NULL)); // notification before wait
        llmcpu_wait_for_binding(&pool);
        CHECK(pool.llmcpu_sync == 4 && pool.llmcpu_spins == 9);
        if (!(i%2)) CHECK(!pthread_join(thread,NULL));
    }
    CHECK(!llmcpu_auto_sync(count+1,count+1,&spins)); // successful widening
    CHECK(!pthread_mutex_destroy(&pool.mutex));
    CHECK(!pthread_cond_destroy(&pool.cond));
}

int main(void) {
    alarm(15);
    unsetenv("LLMCPU_TRACE");
    unsetenv("LLMCPU_SYNC_SPINS");
    setenv("LLMCPU_SYNC", "4", 1);
    setenv("LLMCPU_STOCK", "1", 1);
    CHECK(!llmcpu_sync_mode());
    setenv("LLMCPU_STOCK", "0", 1);
    bool mask[] = {true, false, true};
    CHECK(llmcpu_sync_mode()==4 && llmcpu_pool_sync(mask,3,2,true,&spins)==4 && spins==1024);
    setenv("LLMCPU_SYNC_SPINS", "0", 1);
    CHECK(!llmcpu_spin_limit(1024));
    setenv("LLMCPU_SYNC_SPINS", "65537", 1);
    CHECK(llmcpu_spin_limit(1024)==1024);
    setenv("LLMCPU_SYNC_SPINS", "12x", 1);
    CHECK(llmcpu_spin_limit(1024)==1024);
    setenv("LLMCPU_SYNC", "3", 1);
    CHECK(llmcpu_pool_sync(mask,3,3,true,&spins)==3);
    setenv("LLMCPU_SYNC", "0", 1);
    CHECK(!llmcpu_pool_sync(mask,3,3,true,&spins));
    unsetenv("LLMCPU_SYNC");
    CHECK(llmcpu_pool_capacity(mask,3,true)==2);
    CHECK(!llmcpu_pool_sync(mask,3,1,true,&spins) && !llmcpu_pool_sync(mask,3,2,true,&spins));
    CHECK(llmcpu_pool_sync(mask,3,3,true,&spins)==4 && spins==0);
    setenv("LLMCPU_SYNC_SPINS", "19", 1);
    CHECK(llmcpu_pool_sync(mask,3,3,true,&spins)==4 && spins==19);
    setenv("LLMCPU_STOCK", "1", 1);
    CHECK(!llmcpu_pool_sync(mask,3,3,true,&spins));
    unsetenv("LLMCPU_STOCK");
    CHECK(!llmcpu_pool_sync(mask,3,3,true,&spins));
    setenv("LLMCPU_STOCK", "0", 1);
    memset(mask,0,sizeof(mask));
    const int available=llmcpu_pool_capacity(mask,3,true);
    if (available>0) {
        CHECK(!llmcpu_pool_sync(mask,3,available,true,&spins));
        CHECK(llmcpu_pool_sync(mask,3,available+1,true,&spins)==4);
    }
    check_affinity();
    atomic_store(&phase, INT_MAX-1);
    run(2, 2, 1024, INTERRUPT);
    atomic_store(&phase, -2);
    const unsigned counts[]={1,2,3,8,16,4,2,1};
    for (size_t i=0; i<sizeof(counts)/sizeof(counts[0]); ++i)
        run(counts[i], 128, i%2 ? 0 : 16, NORMAL);
    run(3, 2, 0, DENY_WAIT);
    run(2, 1, 0, DENY_WAKE);
    puts("Linux barrier publication, wrap, changing teams, spurious returns and syscall fallback passed.");
}
