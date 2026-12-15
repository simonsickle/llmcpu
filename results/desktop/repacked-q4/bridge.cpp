// Reuse the pilot's guard pages. Test both the new x8 kernel directly
// and the real dual dispatcher, including complete and odd strips.
#include <cstddef>
extern "C" {
void llmcpu_q4k_packed8_512(int,float *,const void *,const void *,int);
void __real_ggml_gemv_q4_K_8x8_q8_K(int,float *,size_t,const void *,const void *,int,int);

void d4_single(int b,float *y,const void *w,const void *q,int tiles) {
    llmcpu_q4k_packed8_512(b,y,w,q,tiles);
}
void d4_dual(int b,float *y,const void *w,const void *q,int tiles) {
    __real_ggml_gemv_q4_K_8x8_q8_K(b*256,y,size_t(8*tiles),w,q,1,8*tiles);
}
}
