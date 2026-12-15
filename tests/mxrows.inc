#include "mxrows_512.hpp"

#ifndef LLMCPU_TEST_AVX2_ONLY
static void check_mxrows() {
    if (!std::getenv("LLMCPU_MX_STRIP") &&
            (llmcpu_mx_strip(1) || llmcpu_mx_strip(31) ||
             llmcpu_mx_strip(32)!=128 || llmcpu_mx_strip(512)!=128)) std::exit(2);
    for (int m : {16,20,28,32,36,68,72,76,128,2880,2884}) {
        for (int request : {16,20,64,96,128,512}) for (int active : {1,4,32}) for (int workers : {1,14,28,256}) {
            const auto p = llmcpu_mx_partition(m,request,active,workers);
            if (p.width < 16 || p.width > request || p.width%4 ||
                p.count*active < std::min(workers,m/16*active)) std::exit(2);
            const int tail = m-(p.count-1)*p.width;
            if (tail < 16 || tail > p.width+12 || tail%4) std::exit(2);
        }
    }
    if (llmcpu_mx_partition(12,64,1,4).count || llmcpu_mx_partition(17,64,1,4).count ||
        llmcpu_mx_partition(32,0,1,4).count || llmcpu_mx_partition(32,17,1,4).count ||
        llmcpu_mx_partition(32,64,0,4).count) std::exit(2);
    if (!llmcpu_avx512()) return;
    static_assert(sizeof(block_mxfp4) == 17 && offsetof(block_mxfp4,qs) == 1);
    const auto reference = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    std::mt19937 g(3269);
    constexpr int m = 20, ldc = m+3, order[] = {0,5,1,7,4,6,3,2};
    alignas(32) static unsigned char packed[256*576];
    for (int k : {1,2,3,16,90,128,256}) {
        const int pitch = k+1;
        std::vector<block_mxfp4> w(m*pitch);
        std::vector<block_q8_0> x(8*pitch);
        for (int r=0; r<m; ++r) for (int i=0; i<k; ++i) {
            auto & b = w[r*pitch+i];
            b.e = r<2 ? (i+r)%2 : r==2 ? 255 : 100+g()%32;
            for (auto & q : b.qs) q = uint8_t(g());
        }
        for (auto & b : x) {
            b.d = uint16_t((g()%2 ? 0x8000 : 0) | (0x0800+g()%0x0c00));
            for (auto & q : b.qs) q = int8_t(int(g()%255)-127);
        }
        for (int n=1; n<=8; ++n) {
            llmcpu_row rows[8];
            std::vector<float> ref(8*ldc+1,-33.f), out = ref;
            for (int t=0; t<n; ++t) {
                rows[t] = {reinterpret_cast<const char *>(x.data()+pitch*order[t]),
                           out.data()+1+ldc*order[7-t]};
                if (!(k%2)) for (int r=0; r<m; ++r)
                    reference(32*k,ref.data()+1+ldc*order[7-t]+r,0,w.data()+r*pitch,
                              0,rows[t].input,0,1);
            }
            auto run = [&] {
                return llmcpu_mxrows512(k,reinterpret_cast<const char *>(w.data()),
                                         pitch*sizeof(block_mxfp4),m,rows,n,packed);
            };
            if (run() != !(k%2)) std::exit(2);
            compare("MXFP4 AVX-512",k,ref,out);
            if (!(k%2)) {
                std::fill(out.begin(),out.end(),-33.f);
                llmcpu_pairs(GGML_TYPE_MXFP4,k*32,reinterpret_cast<const char *>(w.data()),
                             pitch*sizeof(block_mxfp4),m,rows,n);
                compare("MXFP4 dispatch",k,ref,out);
            }
            // A late exceptional activation must decline the whole strip
            // before the kernel has touched output.
            auto & last = x[pitch*order[n-1]+k-1];
            const auto saved = last;
            std::memset(last.qs,128,sizeof last.qs);
            std::fill(out.begin(),out.end(),-33.f);
            if (run() || !std::all_of(out.begin(),out.end(),[](float f){return f == -33.f;}))
                std::exit(2);
            for (int t=0; t<n; ++t) for (int r=0; r<m; ++r)
                reference(32*k,ref.data()+1+ldc*order[7-t]+r,0,w.data()+r*pitch,
                          0,rows[t].input,0,1);
            llmcpu_pairs(GGML_TYPE_MXFP4,k*32,reinterpret_cast<const char *>(w.data()),
                         pitch*sizeof(block_mxfp4),m,rows,n);
            compare("MXFP4 signed fallback",k,ref,out);
            last = saved;
        }
    }
#ifdef LLMCPU_SGEMM
    // Compare the dense hook with GGML's unmodified row-major dots.
    // A ragged division across workers leaves one short final strip.
    if (llmcpu_use_pairs(GGML_TYPE_MXFP4,64,34,16,1)) {
        constexpr int height=76, step=height+3;
        for (int blocks : {2,90}) for (int cols : {1,4,5,8,11,19}) {
            const int lda=blocks+3, ldb=blocks+1;
            std::vector<block_mxfp4> matrix(lda*height);
            std::vector<block_q8_0> panel(ldb*cols);
            for (auto & b : matrix) {
                b.e=uint8_t(118+g()%12);
                for (auto & q : b.qs) q=uint8_t(g());
            }
            for (auto & b : panel) {
                b.d=uint16_t(0x1800+g()%0x1000);
                for (auto & q : b.qs) q=int8_t(int(g()%255)-127);
            }
            std::vector<float> want(step*cols+2,-190.f);
            for (int j=0; j<cols; ++j) for (int i=0; i<height; ++i)
                reference(32*blocks,want.data()+1+i+step*j,0,matrix.data()+i*lda,0,
                          panel.data()+j*ldb,0,1);
            for (int workers : {1,3,6}) {
                std::vector<float> actual(want.size(),-190.f);
                ggml_compute_params params{};
                params.nth=workers;
                for (int i=0; i<workers; ++i) {
                    params.ith=i;
                    if (!llmcpu_dense(&params,height,cols,blocks,matrix.data(),lda,panel.data(),ldb,
                                      actual.data()+1,step,GGML_TYPE_MXFP4,GGML_TYPE_Q8_0,GGML_TYPE_F32))
                        std::exit(2);
                }
                compare("MXFP4 dense",blocks,want,actual);
            }
        }
    }
#endif
    std::puts("MXFP4 row-major products match stock, including signed fallback and padded rows.");
}
#endif
