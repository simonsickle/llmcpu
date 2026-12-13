#pragma once
#include <stdint.h>
#include <stddef.h>

typedef enum { FP32, PORTABLE, VNNI, AUTO, Q4, AVX2 } Backend;
typedef struct {
    Backend mode;
    size_t rows, cols, stride;
    const float *fp;
    int8_t *weights;
    int32_t *bias;
    float *scale;
} Matrix;

// All inputs finite, typical neural network range. Use round-to-nearest.
// A packed Matrix is read-only and may be shared across callers.
// For FP32, the caller keeps the original weights alive.
int has_vnni(void);
int has_avx2(void);
Backend int8_backend(void);
Matrix pack(const float *weights, size_t rows, size_t cols, Backend mode);
void release(Matrix *m);
// scratch needs cols rounded up to 8 bytes. Output, input and scratch disjoint.
void project(const Matrix *m, const float *x, float *out, uint8_t *scratch);
// Four contiguous input and output vectors. Scratch needs 4 * stride bytes.
void project_four(const Matrix *m,const float *x,float *out,uint8_t *scratch);
