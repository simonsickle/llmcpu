// Linux x86-64. Count actual assembly calls via the GNU linker's --wrap.
// The published guarded streams and packing checks are included by native.py.
#include "ggml-cpu.h"
#include "rows.h"
#include "fixtures.inc"
#include <algorithm>
#include <atomic>
#include <vector>

extern "C" void stock_q8(int,float *,size_t,const void *,size_t,const void *,size_t,int);

static std::atomic<int> calls[4]{};
static const Byte *first;
static size_t pitch;
static int expected, length, visited;

static void invoke(int which,Kernel *target,int blocks,float *out,
                   const void *w,const void *x,size_t stride) {
    if (first) {
        // While inspecting one strip, insist on its exact traversal.
        // The final call cannot read any following row in each stream.
        check(visited<length && w==first+visited*pitch,"weight stream");
        check(stride==length*pitch,"stream separation");
        check(which==(visited+1<length ? expected : 0),"last or intermediate call");
        ++visited;
    }
    ++calls[which];
    target(blocks,out,w,x,stride);
}

#define WRAP(name,which) \
extern "C" Kernel __real_##name; \
extern "C" void __wrap_##name(int k,float *out,const void *w,const void *x,size_t stride) { \
    invoke(which,__real_##name,k,out,w,x,stride); \
}
WRAP(llmcpu_rows8_1,0)
WRAP(llmcpu_rows8_1_t0_8,1)
WRAP(llmcpu_rows8_1_t1_16,2)
WRAP(llmcpu_rows8_1_unroll,3)
#undef WRAP

static void reset() {
    for (auto &v : calls) v=0;
}

static void counts(int count,int strips,int selected) {
    for (int i=0;i<4;++i) {
        const int want=i==0 ? (selected ? strips : count) : i==selected ? count-strips : 0;
        if (want!=calls[i]) {
            std::fprintf(stderr,"entry %d, observed %d, expected %d\n",i,calls[i].load(),want);
            check(false,"assembly count");
        }
    }
}

static void direct(int k,int rows,bool padded,int selected) {
    const size_t bytes=34*k;
    pitch=bytes+(padded ? 34 : 0);
    Guard weights((rows-1)*pitch+bytes), input(2*bytes), scores((2*rows+2)*sizeof(float));
    for (int i=0;i<rows;++i) fill(weights.p+i*pitch,k,false,1427+61*i);
    weights.access(PROT_READ);
    fill(input.p,2*k,true,817);
    auto *out=::new (scores.p) float[2*rows+2];
    for (int mode=0;mode<4;++mode) {
        const bool routed=mode==1, bad=mode==3;
        const int n=mode==2 ? 2 : 1;
        if (bad) input.p[bytes-1]=128;
        std::fill_n(out,2*rows+2,-7.f);
        std::vector<float> ref(2*rows+2,-7.f);
        llmcpu_row v[2];
        for (int t=0;t<n;++t) {
            v[t]={reinterpret_cast<const char *>(input.p+t*bytes),out+t*rows+1};
            for (int r=0;r<rows;++r)
                stock_q8(k*32,ref.data()+t*rows+1+r,0,weights.p+r*pitch,0,v[t].input,0,1);
        }
        reset();
        first=weights.p;
        visited=0;
        length=n==1 && !bad && rows>=16 ? rows/8 : 0;
        expected=!routed && !padded && (k==32 || k==64 || k==96) ? selected : 0;
        auto *w=reinterpret_cast<const char *>(weights.p);
        if (routed) llmcpu_pairs(GGML_TYPE_Q8_0,k*32,w,pitch,rows,v,1);
        else llmcpu_matrix_rows(GGML_TYPE_Q8_0,k*32,w,pitch,rows,v,n,n==1);
        first=nullptr;
        check(visited==length,"strip incomplete");
        counts(length,length ? 1 : 0,expected);
        check(!std::memcmp(out,ref.data(),ref.size()*sizeof(float)),"guarded stock comparison");
    }
}

static void graph(int k,int rows,int workers,int strips,int selected,bool wide) {
    const int width=32*k;
    auto *ctx=ggml_init({4u<<20,nullptr,false});
    auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,width,rows);
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,1);
    auto *weights=static_cast<Byte *>(w->data);
    auto *f=static_cast<float *>(x->data);
    fill(weights,k*rows,false,673);
    for (int i=0;i<width;++i) f[i]=float((i*223)%1613-806)/907.f;
    std::vector<Byte> quantized(34*k);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(f,quantized.data(),width);
    std::vector<float> reference(rows);
    for (int i=0;i<rows;++i)
        stock_q8(width,reference.data()+i,0,weights+i*w->nb[1],0,quantized.data(),0,1);
    auto *out=ggml_mul_mat(ctx,w,x);
    auto *g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,out);
    reset();
    std::memset(out->data,0xff,ggml_nbytes(out));
    check(ggml_graph_compute_with_ctx(ctx,g,workers)==GGML_STATUS_SUCCESS,"GGML execution");
    check(ggml_nbytes(out)==rows*sizeof(float) &&
          !std::memcmp(out->data,reference.data(),ggml_nbytes(out)),"GGML stock comparison");
    counts(wide ? rows/8 : 0,wide ? strips : 0,k==36 ? 0 : selected);
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    check(argc==4 && llmcpu::detect().evex(),"usage: check MODE SELECTED WIDE on AVX-512 VNNI");
    const int selected=std::atoi(argv[2]);
    const bool wide=std::atoi(argv[3])!=0;
    check(selected>=0 && selected<=3 && (wide || !selected),"control arguments");
    ggml_cpu_init();
    if (!std::strcmp(argv[1],"pages")) {
        for (int k : {1,7,8,9,14,15,16,17,32,64,96}) for (int m : {8,16,24,64,128}) {
            examine(k,m,false,0);
            examine(k,m,true,0);
            examine(k,m,false,1);
        }
        for (auto &v : calls) check(v>0,"missing guarded entry");
        std::puts("PASS 165 guarded views with bounded final calls");
    } else if (!std::strcmp(argv[1],"direct")) {
        check(wide && llmcpu_avx512(),"direct strips require wide path");
        for (int k : {31,32,33,63,64,65,95,96,97}) for (int m : {12,16,20,24,36,64,128})
            for (bool padded : {false,true}) direct(k,m,padded,selected);
        std::puts("PASS dense, routed, padded, signed and tail checks");
    } else if (!std::strcmp(argv[1],"graphs")) {
        graph(32,128,1,1,selected,wide);
        graph(64,192,1,1,selected,wide);
        graph(96,128,1,1,selected,wide);
        graph(36,128,1,1,selected,wide);
        graph(32,768,3,6,selected,wide);
        graph(96,192,3,3,selected,wide);
        std::puts("PASS 6 GGML graphs with exact singleton counts");
    } else check(false,"unknown mode");
}
