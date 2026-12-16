// Keep the original graph, guard-page, tail and call-count checks. The
// first wrapper below is the only route into the old strip from dispatch.
#include <immintrin.h>
#define __wrap_llmcpu_q4raw4_512 checked_x4
#include "baseline.inc"
#undef __wrap_llmcpu_q4raw4_512

extern "C" void __real_llmcpu_q4raw4_dp_512(int,float *,const void *,const void *,int,size_t);
static const bool want_dp=std::getenv("CHECK_Q4_BYTE_DOTS")!=nullptr;

extern "C" void __wrap_llmcpu_q4raw4_512(int k,float *out,const void *w,const void *x,int m,size_t stride) {
    need(!want_dp,"unexpected original x4 dispatch");
    checked_x4(k,out,w,x,m,stride);
}

extern "C" void __wrap_llmcpu_q4raw4_dp_512(int k,float *out,const void *w,const void *x,int m,size_t stride) {
    need(want_dp && k>0 && k<=512 && m>=8 && !(m%4),"unexpected byte-dot strip",k,m);
    // Count the selected rows once and run the original strip as the
    // oracle. Only the new result goes back to the guarded or graph test.
    Guard<float> ref(m),trial(m);
    checked_x4(k,ref.p,w,x,m,stride);
    __real_llmcpu_q4raw4_dp_512(k,out,w,x,m,stride);
    need(!std::memcmp(ref.p,out,m*sizeof(float)),"byte-dot scores",k,m);

    // Put the prepared input immediately before an unreadable page, too.
    Guard<unsigned char> panel(k*288);
    std::memcpy(panel.p,x,k*288);
    const unsigned saved=_mm_getcsr();
    for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) {
        const unsigned mode=(saved&~0x603fu)|rounding;
        _mm_setcsr(mode);
        __real_llmcpu_q4raw4_512(k,ref.p,w,panel.p,m,stride);
        const unsigned flags=_mm_getcsr();
        _mm_setcsr(mode);
        __real_llmcpu_q4raw4_dp_512(k,trial.p,w,panel.p,m,stride);
        need(flags==_mm_getcsr() && !std::memcmp(ref.p,trial.p,m*sizeof(float)),
             "byte-dot rounding or exception flags",k,m);
    }
    _mm_setcsr(saved);
}
