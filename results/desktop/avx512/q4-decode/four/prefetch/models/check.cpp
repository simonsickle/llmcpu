// Linux only. The pinned inputs are copied by native.py.
#ifdef DIRECT_GUARDS
// Use the earlier screen's one-row oracle with the new prep and three
// product kernels. The four unused candidates stay in the separate object.
#define llmcpu_q4raw_512 screen_llmcpu_q4raw_512
#define llmcpu_q4raw4_prefetch_t0_4 screen_llmcpu_q4raw4_prefetch_t0_4
#define llmcpu_q4raw4_prefetch_t0_6 screen_llmcpu_q4raw4_prefetch_t0_6
#define llmcpu_q4raw4_prefetch_t1_2 screen_llmcpu_q4raw4_prefetch_t1_2
#define llmcpu_q4raw4_prefetch_t1_4 screen_llmcpu_q4raw4_prefetch_t1_4
#include "screen.inc"
#else
// Preserve the original guarded strips, reference checks, row counts and
// graph gates. Route every real x4 call through the check below.
#define __wrap_llmcpu_q4raw4_512 original_product
#include "dispatch.inc"
#undef __wrap_llmcpu_q4raw4_512

extern "C" {
using Product = decltype(__real_llmcpu_q4raw4_512);
Product __real_llmcpu_q4raw4_prefetch_t0_2, __real_llmcpu_q4raw4_prefetch_t1_6;
Product screen_llmcpu_q4raw4_512;
}

static void product(int distance, Product *selected, int k, float *out, const void *w,
                    const void *x, int m, size_t stride) {
    const char *expected=std::getenv("EXPECTED_DISTANCE");
    need(expected!=nullptr,"missing distance");
    const int d=std::atoi(expected);
    need(distance==(k>=d ? d : 0),"prefetch distance",k,distance);

    // Count the dispatched call once and compare with the unhinted x4
    // result. Run the selected loop on the caller's actual output so
    // its guard pages and stock comparisons still cover the selected loop.
    if (distance) {
        std::vector<float> ref(m);
        original_product(k,ref.data(),w,x,m,stride);
        selected(k,out,w,x,m,stride);
        need(!std::memcmp(out,ref.data(),m*sizeof(float)),"prefetch vs x4",k,distance);
    } else {
        original_product(k,out,w,x,m,stride);
    }
    std::vector<float> screen(m);
    screen_llmcpu_q4raw4_512(k,screen.data(),w,x,m,stride);
    need(!std::memcmp(out,screen.data(),m*sizeof(float)),"x4 vs original screen",k,distance);
}

#define WRAP(name,distance) \
extern "C" void __wrap_##name(int k,float *out,const void *w,const void *x,int m,size_t stride) { \
    product(distance,__real_##name,k,out,w,x,m,stride); \
}
WRAP(llmcpu_q4raw4_512,0)
WRAP(llmcpu_q4raw4_prefetch_t0_2,2)
WRAP(llmcpu_q4raw4_prefetch_t1_6,6)
#endif
