#pragma once
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "cpu.hpp"
#include "tiles.hpp"
#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Linux proof. Callers own both spans. 'source' must stay immutable at its
// original address until the panel is retired. Never publish a partial pack.
extern "C" {
uint32_t llmcpu_prepare32(int,void *,const void *,int);
void head50_one(int,float *,const void *,const void *,int);
void head50_pair(int,float *,const void *,const void *,const void *,size_t);
}
namespace h50 {
using byte=unsigned char;
constexpr int limit=256;
struct Panel {
    const byte *source;
    byte *data;
    size_t source_bytes, bytes;
    int rows, blocks;
    bool valid;
    bool fits() const {
        if (!source || !data || (uintptr_t(data)&63) || rows<32 || rows%32 ||
            blocks<16 || blocks>limit) return false;
        const auto need=size_t(rows)*blocks*34;
        return need==source_bytes && need==bytes;
    }
};
inline uint16_t read16(const byte *p) {
    uint16_t v;
    std::memcpy(&v,p,sizeof(v));
    return v;
}
// Transpose 8 rows x 8 groups of four bytes. The low 128-bit lane of
// unpack64 holds four rows of one group, the high lane the group four later.
inline bool transform8(byte *scales,byte *dst,const byte *src,size_t step) {
    const __m256i bias=_mm256_set1_epi8(-128);
    __m256i a[8],t[8],u[8];
    for (int j=0;j<8;++j) {
        const auto *p=src+step*j;
        const auto d=read16(p);
        if ((d&0x7c00)==0x7c00) return false;
        std::memcpy(scales+2*j,&d,2);
        a[j]=_mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p+2)),bias);
    }
    for (int j=0;j<8;j+=2) {
        t[j]=_mm256_unpacklo_epi32(a[j],a[j+1]);
        t[j+1]=_mm256_unpackhi_epi32(a[j],a[j+1]);
    }
    for (int j:{0,4}) {
        u[j]=_mm256_unpacklo_epi64(t[j],t[j+2]);
        u[j+1]=_mm256_unpackhi_epi64(t[j],t[j+2]);
        u[j+2]=_mm256_unpacklo_epi64(t[j+1],t[j+3]);
        u[j+3]=_mm256_unpackhi_epi64(t[j+1],t[j+3]);
    }
    for (int j=0;j<4;++j) {
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst+64*j),
                          _mm256_permute2x128_si256(u[j],u[j+4],0x20));
        _mm256_store_si256(reinterpret_cast<__m256i *>(dst+64*j+256),
                          _mm256_permute2x128_si256(u[j],u[j+4],0x31));
    }
    return true;
}
// Each worker owns consecutive whole 32-row tiles, including first touch.
inline bool pack(const Panel &v,int worker=0,int workers=1) {
    if (!v.fits() || worker<0 || worker>=workers || workers>v.rows/32 || v.valid) return false;
    const size_t step=34*v.blocks;
    const size_t tiles=v.rows/32;
    for (size_t t=tiles*worker/workers;t<tiles*(worker+1)/workers;++t) {
        for (int k=0;k<v.blocks;++k) {
            auto *block=v.data+(t*v.blocks+k)*1088;
            for (int r=0;r<32;r+=8)
                if (!transform8(block+2*r,block+64+512*(r/16)+4*(r%16),
                                v.source+(t*32+r)*step+34*k,step)) return false;
        }
    }
    return true;
}
inline bool isa() {
    // The activation helper has a separate EVEX-VL implementation
    // selected by kquants.S on machines without VEX AVX-VNNI.
    return llmcpu::detect().evex() && llmcpu_vnni() && llmcpu_avx512();
}
// Every worker makes the same decision on the same immutable input before
// touching the queue or the output. Caller uses raw dispatch on false.
inline bool execute(const Panel &v,const ggml_compute_params *p,int64_t m,int64_t n,
        int64_t k,const void *a,int64_t lda,const void *b,int64_t ldb,
        void *c,int64_t ldc,int at,int bt,int ct,const void *extra) {
    static const bool ok=isa();
    if (!ok || !v.valid || !v.fits() || !p || p->use_ref || p->nth<1 || p->ith<0 ||
        p->ith>=p->nth || m!=v.rows || m<32LL*p->nth || k!=v.blocks ||
        (n!=1 && n!=2 && n!=4) || at!=GGML_TYPE_Q8_0 || bt!=GGML_TYPE_Q8_0 ||
        ct!=GGML_TYPE_F32 || a!=v.source || !b || !c || extra || lda!=k ||
        ldb!=k || ldc<m || ldc>INT32_MAX/4 || (uintptr_t(c)&3)) return false;
    const auto *src=static_cast<const byte *>(b);
    for (int i=0;i<n*k;++i)
        if ((read16(src+34*i)&0x7c00)==0x7c00) return false;
    alignas(64) static thread_local byte x[4*limit*96];
    if (llmcpu_prepare32(int(n*k),x,b,128)) return false;
    auto *out=static_cast<float *>(c);
    auto run=[&](int row,int rows) {
        const byte *w=v.data+size_t(row)*k*34;
        if (n==1) {
            head50_one(int(k),out+row,w,x,rows/32);
        } else {
            for (int i=0;i<rows;i+=32)
                for (int j=0;j<n;j+=2)
                    head50_pair(int(k),out+row+i+j*ldc,w+size_t(i)*k*34,
                                x+j*k*96,x+(j+1)*k*96,4*ldc);
        }
    };
    const bool queue=p->threadpool && p->nth>1 && !ggml_is_numa();
    const llmcpu::Q8RowPlan plan(int(m),p->nth,32,queue ? 128 : 0);
    if (plan.jobs==p->nth) {
        // Q8RowPlan's usual static fallthrough is in groups of four.
        const int start=int(m/32*p->ith/p->nth)*32;
        const int end=int(m/32*(p->ith+1)/p->nth)*32;
        run(start,end-start);
    } else {
        for (int j=p->ith;j<plan.jobs;j=ggml_threadpool_chunk_add(p->threadpool,1)) {
            const auto strip=plan[j];
            run(strip.first,strip.rows);
        }
    }
    return true;
}
} // namespace h50
