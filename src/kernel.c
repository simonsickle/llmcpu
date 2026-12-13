#include "kernel.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void dot_vnni(float *, const int8_t *, const uint8_t *, const int32_t *,
                     const float *, size_t, float);

extern void dot_avx2(float *, const int8_t *, const uint8_t *, const int32_t *,
                     const float *, size_t, float);

int has_avx2(void) {
    return __builtin_cpu_supports("avx2")!=0;
}

Backend int8_backend(void) {
    return has_vnni()?VNNI:has_avx2()?AVX2:PORTABLE;
}

int has_vnni(void) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vnni");
}

static void *buffer(size_t n) {
    void *p = aligned_alloc(64, n);
    if (!p) { perror("aligned_alloc"); exit(1); }
    return p;
}

static float scale_of(const float *x, size_t n) {
    float peak = 0;
    #pragma omp simd reduction(max:peak)
    for (size_t i=0; i<n; ++i) {
        float a = fabsf(x[i]);
        if (a > peak) peak = a;
    }
    return peak > 1e-30f ? peak / 127.f : 1.f;
}

typedef struct {
    _Float16 scales[64];
    uint8_t pairs[4][64][4];
} Block;
_Static_assert(sizeof(Block)==1152,"Assembly block size");

extern void dot_q4(float *,const Block *,const int8_t *,const int32_t *,size_t,float);

static int code4(float v) {
    int q=(int)nearbyintf(v);
    return q < -8 ? -8 : q > 7 ? 7 : q;
}

static void encode4(Block *blocks,const float *w,const uint16_t *bf16,
                    size_t rows,size_t n,size_t padded) {
    size_t groups=(n+31)/32;
    #pragma omp parallel for schedule(static)
    for (size_t t=0; t<padded; t+=64) {
        for (size_t g=0; g<groups; ++g) {
            Block *b=blocks+t/64*groups+g;
            memset(b,0,sizeof(*b));
            size_t count=n-g*32<32 ? n-g*32 : 32;
            for (size_t r=0; r<64 && t+r<rows; ++r) {
                size_t off=(t+r)*n+g*32;
                float expanded[32];
                if (bf16) {
                    for (size_t i=0;i<count;i++) {
                        uint32_t bits=(uint32_t)bf16[off+i]<<16;
                        memcpy(expanded+i,&bits,sizeof bits);
                    }
                }
                const float *row=bf16 ? expanded : w+off;
                float peak=0;
                for (size_t i=0;i<count;i++)
                    if (fabsf(row[i])>fabsf(peak)) peak=row[i];
                if (fabsf(peak)<1e-30f) continue;
                // Give the larger extreme the extra negative code. Fit a
                // least-squares scale, then round once more at the new scale.
                float s=peak/(-8.f), cross=0, squares=0;
                for (size_t i=0;i<count;i++) {
                    int q=code4(row[i]/s);
                    cross=fmaf(q,row[i],cross); squares+=q*q;
                }
                b->scales[r]=s=cross/squares;
                for (size_t i=0;i<count;i++) {
                    int q=code4(row[i]/s)+8;
                    b->pairs[i/8][r][i%4] |= q<<((i&4)?4:0);
                }
            }
        }
    }
}

static void pack4(Matrix *m,const float *w,size_t padded) {
    Block *blocks=buffer(padded/64*((m->cols+31)/32)*sizeof(Block));
    m->weights=(int8_t *)blocks;
    encode4(blocks,w,NULL,m->rows,m->cols,padded);
}

// Qwen draft matrices have no partial tiles.
void draft_pack_bf16(void *out,const uint16_t *w,size_t rows,size_t cols) {
    encode4(out,NULL,w,rows,cols,rows);
}

static void input4(const float *x,size_t n,float sx,int8_t *input,int32_t *bias) {
    size_t groups=(n+31)/32;
    memset(input+n,0,groups*32-n);
    for (size_t g=0; g<groups; ++g) {
        int sum=0;
        size_t end=n<(g+1)*32 ? n : (g+1)*32;
        #pragma omp simd reduction(+:sum)
        for(size_t j=g*32;j<end;j++) {
            int q=(int)nearbyintf(x[j]/sx);
            input[j]=q; sum+=q;
        }
        bias[g]=-8*sum;
    }
}

void draft_prepare(const float *x,int width,int n,int8_t *input,int32_t *bias,float *scales) {
    for (int b=0;b<n;b++) {
        scales[b]=scale_of(x+b*width,width);
        input4(x+b*width,width,scales[b],input+b*width,bias+b*(width/32));
    }
}

extern void dot_q4_pair(float *,const Block *,const int8_t *,const int32_t *,
                        size_t,const float *);

static void four_q4(const Matrix *m,const float *x,float *out) {
    size_t n=m->cols, rows=m->rows, groups=(n+31)/32;
    const Block *blocks=(const Block *)m->weights;
    int8_t input[4*groups*32];
    int32_t bias[4*groups];
    float sx[4];
    for (int i=0;i<4;i++) {
        sx[i]=scale_of(x+i*n,n);
        input4(x+i*n,n,sx[i],input+i*groups*32,bias+i*groups);
    }
    #pragma omp parallel for schedule(static) if(rows*n>=131072)
    for(size_t t=0;t<rows;t+=64) {
        float tile[4][64];
        for(int i=0;i<4;i+=2)
            dot_q4_pair(tile[i],blocks+t/64*groups,input+i*groups*32,
                        bias+i*groups,groups,sx+i);
        for(int i=0;i<4;i++)
            memcpy(out+i*rows+t,tile[i],(rows-t<64?rows-t:64)*sizeof(float));
    }
}

static void project4(const Matrix *m,const float *x,float *out,float sx) {
    size_t n=m->cols, rows=m->rows, groups=(n+31)/32;
    const Block *blocks=(const Block *)m->weights;
    int8_t input[groups*32];
    int32_t bias[groups];
    input4(x,n,sx,input,bias);
    #pragma omp parallel for schedule(static) if(rows*n>=131072)
    for(size_t t=0;t<rows;t+=64) {
        float tail[64];
        float *dst=t+64<=rows?out+t:tail;
        dot_q4(dst,blocks+t/64*groups,input,bias,groups,sx);
        if (dst==tail) memcpy(out+t,tail,(rows-t)*sizeof(float));
    }
}

Matrix pack(const float *w, size_t rows, size_t cols, Backend mode) {
    // Even the unsigned intermediate sum fits int32 for K <= 65536.
    if (!w || !rows || rows > (1u<<28) || !cols || cols > 65536 ||
        ((mode == VNNI || mode==Q4) && !has_vnni()) || (mode==AVX2 && !has_avx2())) {
        fprintf(stderr,"Unsupported dimensions or CPU\n"); exit(1);
    }
    if (mode == AUTO) mode = int8_backend();
    size_t k = (cols+7)&~(size_t)7, padded = (rows+63)&~(size_t)63;
    Matrix m = {.rows=rows,.cols=cols,.stride=k,.mode=mode};
    if (mode == FP32) { m.fp=w; return m; }
    if (mode == Q4) { pack4(&m,w,padded); return m; }
    m.weights = buffer(padded*k);
    m.bias = buffer(padded*sizeof(int32_t));
    m.scale = buffer(padded*sizeof(float));
    #pragma omp parallel for schedule(static)
    for (size_t t=0; t<padded; t+=64) {
        int8_t *tile=m.weights+t*k;
        memset(tile,0,64*k);
        for (size_t r=t; r<t+64; ++r) {
            m.bias[r]=0;
            m.scale[r]=0;
            if (r>=rows) continue;
            const float *row=w+r*cols;
            float scale=m.scale[r]=scale_of(row,cols);
            int sum=0;
            for (size_t j=0; j<cols; ++j) {
                int v=(int)nearbyintf(row[j]/scale);
                tile[(j/4)*256+(r-t)*4+j%4]=(int8_t)v;
                sum+=v;
            }
            m.bias[r]=-128*sum;
        }
    }
    return m;
}

void release(Matrix *m) {
    free(m->weights); free(m->bias); free(m->scale);
    *m=(Matrix){0};
}

static void portable(float *out,const int8_t *w,const uint8_t *x,
                     const int32_t *bias,const float *scale,size_t k,float sx) {
    int32_t sums[64];
    memcpy(sums,bias,sizeof sums);
    for (size_t j=0; j<k; j+=4,w+=256)
        for (int r=0; r<64; ++r)
            for (int i=0; i<4; ++i)
                sums[r]+=x[j+i]*w[4*r+i];
    for (int r=0; r<64; ++r) out[r]=sums[r]*(sx*scale[r]);
}

void project(const Matrix *m,const float *x,float *out,uint8_t *scratch) {
    size_t n=m->cols, rows=m->rows, k=m->stride;
    if (m->mode==FP32) {
        #pragma omp parallel for schedule(static) if(rows*n>=131072)
        for (size_t r=0; r<rows; ++r) {
            const float *row=m->fp+r*n;
            float sum=0;
            #pragma omp simd reduction(+:sum)
            for (size_t j=0; j<n; ++j) sum+=x[j]*row[j];
            out[r]=sum;
        }
        return;
    }
    float sx=scale_of(x,n);
    if (m->mode==Q4) { project4(m,x,out,sx); return; }
    #pragma omp simd
    for (size_t j=0; j<n; ++j) scratch[j]=(uint8_t)(128+(int)nearbyintf(x[j]/sx));
    memset(scratch+n,128,k-n);
    #pragma omp parallel for schedule(static) if(rows*n>=131072)
    for (size_t t=0; t<rows; t+=64) {
        float tail[64];
        float *dst=t+64<=rows ? out+t : tail;
        (m->mode==VNNI ? dot_vnni : m->mode==AVX2 ? dot_avx2 : portable)
            (dst,m->weights+t*k,scratch,m->bias+t,m->scale+t,k,sx);
        if (dst==tail) memcpy(out+t,tail,(rows-t)*sizeof(float));
    }
}

extern void dot_four(float *,const int8_t *,const uint8_t *,const int32_t *,
                     const float *,size_t,const float *);

void project_four(const Matrix *m,const float *x,float *out,uint8_t *scratch) {
    size_t n=m->cols, rows=m->rows, k=m->stride;
    if (m->mode==Q4) { four_q4(m,x,out); return; }
    if (m->mode!=VNNI) {
        for (int i=0;i<4;i++) project(m,x+i*n,out+i*rows,scratch);
        return;
    }
    float sx[4];
    for (int i=0;i<4;i++) {
        sx[i]=scale_of(x+i*n,n);
        #pragma omp simd
        for (size_t j=0;j<n;j++)
            scratch[i*k+j]=(uint8_t)(128+(int)nearbyintf(x[i*n+j]/sx[i]));
        memset(scratch+i*k+n,128,k-n);
    }
    #pragma omp parallel for schedule(static) if(rows*n>=131072)
    for (size_t t=0;t<rows;t+=64) {
        float tile[4][64];
        dot_four(tile[0],m->weights+t*k,scratch,m->bias+t,m->scale+t,k,sx);
        for(int i=0;i<4;i++)
            memcpy(out+i*rows+t,tile[i],(rows-t<64?rows-t:64)*sizeof(float));
    }
}
