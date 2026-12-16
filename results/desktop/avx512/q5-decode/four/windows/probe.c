// Both the one-row reference and the new strips call Win64 assembly
// through the adapters. The strip passes row count and pitch on stack.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <xmmintrin.h>

typedef void dot(int, float *, const void *, const void *);
typedef void strip(int, float *, const void *, const void *, int, size_t);
extern void llmcpu_q4raw_prep_512(int, void *, const void *);
extern dot llmcpu_q5raw_prepared_512_split, llmcpu_q5raw_prepared_512_fma;
extern strip llmcpu_q5raw4_512_split, llmcpu_q5raw4_512_fma;
extern const unsigned char coverage[5];

// An assembly trampoline checks the arguments before executing each strip.
int expected_k, expected_m;
const void *expected_scores, *expected_weights, *expected_panel;
size_t expected_stride;

// No half-precision table reads are valid in these entries.
float ggml_table_f32_f16[65536];
struct activation { float d; int8_t q[256]; int16_t sums[16]; };
_Static_assert(sizeof(struct activation)==292, "Q8_K");
static uint32_t random_bits(void) {
    static uint32_t state=51931;
    state=state*1664525u+1013904223u;
    return state;
}

int main(void) {
    if (!__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq")) return 1;
    dot *one[]={llmcpu_q5raw_prepared_512_split,llmcpu_q5raw_prepared_512_fma};
    strip *four[]={llmcpu_q5raw4_512_split,llmcpu_q5raw4_512_fma};
    const int blocks[]={1,2,3,6,10,35,38,121}, rows[]={8,12,68};
    enum { K=121, M=68 };
    static struct activation x[K];
    static unsigned char w[176*K*M+1];
    static _Alignas(64) unsigned char panel[288*K];
    for (int i=0; i<K; ++i) {
        const uint32_t bits=0x3c800000u|(random_bits()&0x7fffffu);
        memcpy(&x[i].d,&bits,4);
        for (int n=0; n<256; ++n) {
            int8_t v=(int8_t)(random_bits()>>24);
            x[i].q[n]=v;
            x[i].sums[n/16]+=v;
        }
    }
    for (size_t at=1; at<sizeof w; at+=176) {
        for (int i=0;i<176;++i) w[at+i]=(unsigned char)(random_bits()>>24);
        w[at+1]=0x26;
        w[at+3]=0x30;
    }
    int different=0;
    for (int mode=0; mode<4; ++mode) {
        _mm_setcsr(0x1f80u+mode*0x2000u);
        for (unsigned i=0; i<sizeof blocks/sizeof *blocks; ++i) {
            int k=blocks[i];
            const size_t stride=176*k;
            llmcpu_q4raw_prep_512(k,panel,x);
            for (unsigned j=0; j<sizeof rows/sizeof *rows; ++j) {
                const int m=rows[j];
                float out[2][M+2], expected[M];
                memset(out,0xff,sizeof out);
                for (int f=0; f<2; ++f) {
                    for (int n=0;n<m;++n) one[f](k,expected+n,w+1+n*stride,panel);
                    expected_k=k;
                    expected_m=m;
                    expected_scores=out[f]+1;
                    expected_weights=w+1;
                    expected_panel=panel;
                    expected_stride=stride;
                    four[f](k,out[f]+1,w+1,panel,m,stride);
                    const uint32_t fence=UINT32_MAX;
                    if (memcmp(out[f]+1,expected,m*4) || memcmp(out[f],&fence,4) ||
                        memcmp(out[f]+m+1,&fence,4)) return 2;
                    if (fwrite(expected,4,m,stdout)!=(size_t)m) return 3;
                }
                for (int n=1;n<=m;++n) different+=memcmp(&out[0][n],&out[1][n],4)!=0;
            }
        }
    }
    if (!different) return 4;
    for (int n=0;n<5;++n) if (!coverage[n]) return 5;
    fprintf(stderr,"Split and fused differ at %d scores\n",different);
    return 0;
}
