// Compare the two four-row loops with prepared single dots. All entries
// execute through the same Win64 adapters on the Linux host.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <xmmintrin.h>

typedef void strip(int, float *, const void *, const void *, int, size_t);
extern strip llmcpu_q4raw4_512, llmcpu_q4raw4_dp_512;
extern void llmcpu_q4raw_prep_512(int, void *, const void *);
extern void llmcpu_q4raw_prepared_512(int, float *, const void *, const void *);
extern const unsigned char coverage[4];
int expected_k, expected_m;
const void *expected_scores, *expected_weights, *expected_panel;
size_t expected_stride;
float ggml_table_f32_f16[65536];

struct input { float d; int8_t q[256]; int16_t sums[16]; };
_Static_assert(sizeof(struct input) == 292, "Q8_K activation");

static uint8_t sample(void) {
    static uint32_t state = 4261;
    state = state * 1664525u + 1013904223u;
    return (uint8_t)(state >> 24);
}

int main(void) {
    if (!__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq")) return 1;
    enum { K = 121, M = 68 };
    const int widths[] = {1, 2, 3, 6, 10, 35, 38, K}, rows[] = {8, 12, 24, M};
    static struct input x[K];
    static _Alignas(64) unsigned char panel[288*K], storage[144*K*M+1];
    const uint32_t fence = UINT32_MAX;
    strip *const kernels[] = {llmcpu_q4raw4_512, llmcpu_q4raw4_dp_512};
    for (unsigned pattern=0; pattern<2; ++pattern) {
        for (int i=0; i<K; ++i) {
            x[i].d = (float)(1+sample()) * 0x1.0246p-12f;
            memset(x[i].sums, 0, sizeof x[i].sums);
            for (int n=0; n<256; ++n) {
                x[i].q[n] = pattern ? ((n&32) ? 127 : -128) : (int8_t)sample();
                x[i].sums[n/16] += x[i].q[n];
            }
        }
        for (size_t i=1; i<sizeof storage; i+=144) {
            for (int j=0; j<144; ++j)
                storage[i+j] = pattern && j>=16 ? 255 : sample();
            storage[i+1] = 0x23;
            storage[i+3] = 0x2d;
        }
        for (unsigned mode=0; mode<4; ++mode) {
            _mm_setcsr(0x1f80u + (mode<<13));
            for (size_t j=0; j<sizeof widths/sizeof *widths; ++j) {
                expected_k = widths[j];
                expected_stride = 144u*widths[j];
                expected_weights = storage+1;
                expected_panel = panel;
                llmcpu_q4raw_prep_512(expected_k, panel, x);
                float reference[M];
                for (int n=0; n<M; ++n)
                    llmcpu_q4raw_prepared_512(expected_k, reference+n, storage+1+n*expected_stride, panel);
                for (size_t r=0; r<sizeof rows/sizeof *rows; ++r) {
                    expected_m = rows[r];
                    for (int f=0; f<2; ++f) {
                        float result[M+2];
                        memset(result, 255, sizeof result);
                        expected_scores = result+1;
                        kernels[f](expected_k, result+1, storage+1, panel, rows[r], expected_stride);
                        if (memcmp(result+1, reference, 4*rows[r]) || memcmp(result, &fence, 4) ||
                            memcmp(result+1+rows[r], &fence, 4)) return 2;
                        if (fwrite(result+1, 4, rows[r], stdout)!=(size_t)rows[r]) return 3;
                    }
                }
            }
        }
    }
    for (int n=0; n<4; ++n) if (!coverage[n]) return 4;
    return 0;
}
