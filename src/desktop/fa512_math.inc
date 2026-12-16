#if defined(__clang__) && __clang_major__>=19
#define LLMCPU_FA_TARGET __attribute__((target("avx512f,fma,evex512")))
#else
#define LLMCPU_FA_TARGET __attribute__((target("avx512f,fma")))
#endif

// Eligible masks have one head and one sequence, unit slope, no bias,
// and exactly 64 half values per tile row. Read only valid query rows.
// A bitwise check leaves -0, NaNs and mixed masks to the original code.
LLMCPU_FA_TARGET LLMCPU_FA_ENTRY
mask_kind classify(const char * src, size_t stride, int rows, int hidden_pair=static_cast<int>(0xfc00fc00u)) {
    __m512i any=_mm512_setzero_si512();
    __m512i all=_mm512_set1_epi32(-1);
    for (int i=0; i<rows; ++i) {
        const char * p=src+i*stride;
        const auto lo=_mm512_loadu_si512(p);
        const auto hi=_mm512_loadu_si512(p+64);
        any=_mm512_or_si512(any,_mm512_or_si512(lo,hi));
        all=_mm512_and_si512(all,_mm512_and_si512(lo,hi));
    }
    const bool visible=_mm512_test_epi32_mask(any,any)==0;
    if (!visible) {
        // Require every pair of half values to be exactly (-inf, -inf).
        const auto hidden=_mm512_set1_epi32(hidden_pair);
        if (_mm512_cmpneq_epi32_mask(any,hidden) || _mm512_cmpneq_epi32_mask(all,hidden))
            return mask_kind::mixed;
    }
    trace_mask();
    return visible ? mask_kind::visible : mask_kind::hidden;
}

LLMCPU_FA_TARGET inline __m512 widen(const char * p) {
    // b13171 uses a lookup table here. Match its exception-free reads
    // even for signaling NaNs and preserve the sign of both zeros.
    const auto h=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    return _mm512_cvt_roundph_ps(h,_MM_FROUND_NO_EXC);
}

// Write the original K_f32[128][64] panel in 16 by 16 squares. The
// original mask check runs first, so empty tiles still skip the load.
LLMCPU_FA_TARGET LLMCPU_FA_ENTRY
void pack(float * __restrict dst, const char * __restrict src, size_t stride) {
    for (int t=0; t<64; t+=16) {
        for (int k=0; k<128; k+=16) {
            __m512 group[16];
            // Transpose four rows within each 128-bit lane. group[i+j]
            // contains coordinates j, j+4, j+8 and j+12 of rows i..i+3.
            #pragma GCC unroll 4
            for (int i=0; i<16; i+=4) {
                const char * p=src+(t+i)*stride+2*k;
                const auto a=widen(p), b=widen(p+stride);
                const auto c=widen(p+2*stride), d=widen(p+3*stride);
                const auto ab0=_mm512_unpacklo_ps(a,b), ab1=_mm512_unpackhi_ps(a,b);
                const auto cd0=_mm512_unpacklo_ps(c,d), cd1=_mm512_unpackhi_ps(c,d);
                group[i  ]=_mm512_shuffle_ps(ab0,cd0,0x44);
                group[i+1]=_mm512_shuffle_ps(ab0,cd0,0xee);
                group[i+2]=_mm512_shuffle_ps(ab1,cd1,0x44);
                group[i+3]=_mm512_shuffle_ps(ab1,cd1,0xee);
            }
            // Exchange whole lanes, first across pairs of four-row
            // groups and then across both halves of the square.
            #pragma GCC unroll 4
            for (int j=0; j<4; ++j) {
                const auto a=_mm512_shuffle_f32x4(group[j],group[j+4],0x88);
                const auto b=_mm512_shuffle_f32x4(group[j],group[j+4],0xdd);
                const auto c=_mm512_shuffle_f32x4(group[j+8],group[j+12],0x88);
                const auto d=_mm512_shuffle_f32x4(group[j+8],group[j+12],0xdd);
                float * out=dst+(k+j)*64+t;
                _mm512_storeu_ps(out,      _mm512_shuffle_f32x4(a,c,0x88));
                _mm512_storeu_ps(out+4*64, _mm512_shuffle_f32x4(b,d,0x88));
                _mm512_storeu_ps(out+8*64, _mm512_shuffle_f32x4(a,c,0xdd));
                _mm512_storeu_ps(out+12*64,_mm512_shuffle_f32x4(b,d,0xdd));
            }
        }
    }
    trace_pack();
}

// Six rows use 24 accumulators. Each of the four right-hand vectors is
// shared across the rows. The b13171 AVX2 kernel also performs one FMA
// per input coordinate, in ascending order with no horizontal sum.
template<int Rows, int K, int N>
LLMCPU_FA_TARGET __attribute__((always_inline)) inline
void block(float * __restrict dst, const float * __restrict left, const float * __restrict right) {
    __m512 a[Rows], b[Rows], c[Rows], d[Rows];
    #pragma GCC unroll 6
    for (int i=0; i<Rows; ++i) {
        a[i]=_mm512_loadu_ps(dst+i*N);
        b[i]=_mm512_loadu_ps(dst+i*N+16);
        c[i]=_mm512_loadu_ps(dst+i*N+32);
        d[i]=_mm512_loadu_ps(dst+i*N+48);
    }
    for (int k=0; k<K; ++k) {
        const auto u=_mm512_loadu_ps(right+k*N);
        const auto v=_mm512_loadu_ps(right+k*N+16);
        const auto w=_mm512_loadu_ps(right+k*N+32);
        const auto x=_mm512_loadu_ps(right+k*N+48);
        #pragma GCC unroll 6
        for (int i=0; i<Rows; ++i) {
            const auto p=_mm512_set1_ps(left[i*K+k]);
            a[i]=_mm512_fmadd_ps(u,p,a[i]);
            b[i]=_mm512_fmadd_ps(v,p,b[i]);
            c[i]=_mm512_fmadd_ps(w,p,c[i]);
            d[i]=_mm512_fmadd_ps(x,p,d[i]);
        }
    }
    #pragma GCC unroll 6
    for (int i=0; i<Rows; ++i) {
        _mm512_storeu_ps(dst+i*N,a[i]);
        _mm512_storeu_ps(dst+i*N+16,b[i]);
        _mm512_storeu_ps(dst+i*N+32,c[i]);
        _mm512_storeu_ps(dst+i*N+48,d[i]);
    }
}

template<int K, int N>
LLMCPU_FA_TARGET LLMCPU_FA_ENTRY
void gemm(float * __restrict dst, const float * __restrict left, const float * __restrict right, int rows) {
    static_assert((K==128 && N==64) || (K==64 && N==128),"Unexpected attention layout");
    trace();
    // Head and worker boundaries can split a tile. Padded query rows
    // never contribute to a valid row, even in the softmax step.
    for (int j=0; j<N; j+=64) {
        int i=0;
        for (; i+6<=rows; i+=6) block<6,K,N>(dst+i*N+j,left+i*K,right+j);
        if (i+4<=rows) {
            block<4,K,N>(dst+i*N+j,left+i*K,right+j);
            i+=4;
        }
        if (i+2<=rows) {
            block<2,K,N>(dst+i*N+j,left+i*K,right+j);
            i+=2;
        }
        if (i<rows) block<1,K,N>(dst+i*N+j,left+i*K,right+j);
    }
}
