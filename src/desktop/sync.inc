// Included in ggml-cpu.c after the thread pool definition. This file
// uses ggml's own atomic types. A worker count can change between graphs,
// so the assembly reads it from the same word as the original barrier.
extern void llmcpu_barrier(volatile void *, volatile void *, volatile void *, unsigned);

static int llmcpu_sync_mode(void) {
#if defined(GGML_USE_OPENMP) || defined(GGML_TSAN_ENABLED)
    return 0;
#else
    const char * stock = getenv("LLMCPU_STOCK");
    const char * value = getenv("LLMCPU_SYNC");
    if (sizeof(atomic_int) != 4 || !stock || strcmp(stock, "0") || !value) return 0;
    const int mode = atoi(value);
    if (mode < 1 || mode > 3) return 0;
    if (getenv("LLMCPU_TRACE")) fprintf(stderr, "llmcpu thread sync mode %d\n", mode);
    return mode;
#endif
}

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
