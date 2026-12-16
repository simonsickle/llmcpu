// Adapted from results/desktop/mxfp4-panel/compact/probe.cpp.
// Compare two production x8 panels with the x16 candidate on identical
// scattered Q8_0 inputs and ordinary mapped-layout MXFP4 expert strips.
#include "triple.hpp"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
using u64=unsigned long long;
alignas(64) unsigned char scratch[triple::capacity];
uint32_t rng=0x3729ace5;
u64 compared=0, declined=0;
constexpr float empty=-9876.25f;

void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr,"FAIL mxtriple %s after %llu checked scores\n",message,compared);
        std::exit(1);
    }
}

uint32_t random32() {
    rng^=rng<<13;
    rng^=rng>>17;
    rng^=rng<<5;
    return rng;
}

struct Pages {
    char *start, *data;
    size_t total;
    Pages(size_t bytes, bool high) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        total=(2+(bytes+page-1)/page)*page;
        start=static_cast<char *>(mmap(nullptr,total,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(start!=MAP_FAILED && !mprotect(start+page,total-2*page,PROT_READ|PROT_WRITE),"guard pages");
        data=high ? start+total-page-bytes : start+page;
    }
    Pages(const Pages &)=delete;
    Pages &operator=(const Pages &)=delete;
    ~Pages(){ munmap(start,total); }
};

void make_weights(char *p, int blocks, int rows, size_t stride, int pattern) {
    for (int r=0; r<rows; ++r) for (int i=0; i<blocks; ++i) {
        char *b=p+r*stride+17*i;
        // Normal GGUF-like scales, all E8M0 bytes, extreme codes, then signed zero.
        b[0]=char(pattern==1 ? (i+137*r)%256 : 116+random32()%16);
        for (int j=1; j<=16; ++j)
            b[j]=char(pattern==2 ? (r&1 ? 0x77 : 0xff) : pattern==3 ? 0x08 : random32());
    }
}

void make_input(char *p, int blocks, int pattern) {
    for (int i=0; i<blocks; ++i,p+=34) {
        const uint16_t scale=uint16_t((random32()&1 ? 0x8000 : 0) |
            (pattern==1 ? 1+random32()%1024 : pattern==3 ? 0 : 0x1300+random32()%0x1300));
        std::memcpy(p,&scale,2);
        for (int j=2; j<34; ++j) {
            // At least one saturated code per block. Center the other values.
            const int x=pattern==2 ? (i&1 ? 127 : -127) :
                        j==2 ? ((random32()&1) ? 127 : -127) :
                        int(random32()&127)-int(random32()&127);
            p[j]=char(x);
        }
    }
}

void oracle(int blocks, const char *w, size_t stride, int rows, const char *x, float *out) {
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    for (int r=0; r<rows; ++r) dot(32*blocks,out+r,0,w+r*stride,0,x,0,1);
}

void match(const float *out, const float *ref, size_t n, u64 scores, const char *label) {
    if (std::memcmp(out,ref,n*sizeof(float))) {
        for (size_t i=0; i<n; ++i) if (std::memcmp(out+i,ref+i,4)) {
            std::fprintf(stderr,"%s element %zu got %a, expected %a\n",label,i,out[i],ref[i]);
            break;
        }
        require(false,label);
    }
    compared+=scores;
}

constexpr int n=16;

bool original(int blocks, const char *w, size_t stride, int rows, const llmcpu_row *v) {
    return llmcpu_use_pairs(GGML_TYPE_MXFP4,blocks*32,stride,rows,n) &&
           llmcpu_mxrows512(blocks,w,stride,rows,v,8,scratch) &&
           llmcpu_mxrows512(blocks,w,stride,rows,v+8,8,scratch);
}

// Read the two x8 activation panels and the last three-row packet
// independently of their consumers. The last tile may overlap its predecessor.
void inspect(int blocks, const llmcpu_row *v, const char *panel, const char *w, size_t stride) {
    constexpr int doubled[]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    for (int i=0;i<blocks;++i) {
        for (int t=0;t<n;++t) {
            const char *x=v[t].input+34*i;
            const int lane=2*(t%8)+i%2;
            const char *record=panel+1088*((t/8)*(blocks/2)+i/2);
            for (int q=0;q<8;++q) {
                const char *codes=x+2+4*q;
                const char *value=record+64*q+4*lane;
                require(!std::memcmp(value,codes,4),"input packet");
                int32_t correction=0;
                for (int j=0;j<4;++j) correction-=12*int(int8_t(codes[j]));
                require(!std::memcmp(value+512,&correction,4),"signed correction");
            }
            uint16_t half;
            std::memcpy(&half,x,2);
            const float scale=_cvtsh_ss(half);
            require(!std::memcmp(record+1024+4*lane,&scale,4),"activation scale");
        }
        const char *packet=panel+2176*(blocks/2)+216*(i/2);
        for (int r=0;r<3;++r) {
            const auto *u=reinterpret_cast<const unsigned char *>(w+r*stride+17*i);
            for (int j=0;j<32;++j) {
                const int nibble=(u[1+j%16]>>(4*(j/16))) & 15;
                const auto code=packet[64*r+8*(j/4)+4*(i%2)+j%4];
                require(code==12+doubled[nibble],"weight packet");
            }
            const uint32_t scale=u[0]<2 ? 0x200000u<<u[0] : uint32_t(u[0]-1)<<23;
            require(!std::memcmp(packet+192+8*r+4*(i%2),&scale,4),"weight scale");
        }
    }
}

void boundary(int blocks, int rows, bool high, int pattern, unsigned flags) {
    const size_t stride=17*blocks+(pattern&1 ? 15 : 0);
    const size_t space=triple::bytes(blocks,n);
    const size_t out_size=n*rows;
    Pages weights((rows-1)*stride+17*blocks,high), inputs(n*34*blocks,high);
    Pages panel(space,high), outputs(sizeof(float)*out_size,high);
    auto *out=reinterpret_cast<float *>(outputs.data);
    std::vector<float> reference(out_size);
    make_weights(weights.data,blocks,rows,stride,pattern);
    llmcpu_row vectors[n]{};
    _mm_setcsr(flags);
    for (int j=0; j<n; ++j) {
        char *input=inputs.data+(n-1-j)*34*blocks;
        make_input(input,blocks,pattern);
        vectors[j]={input,out+j*rows};
        oracle(blocks,weights.data,stride,rows,input,reference.data()+j*rows);
    }
    auto reset=[&] { std::fill_n(out,out_size,empty); _mm_setcsr(flags); };
    reset();
    require(original(blocks,weights.data,stride,rows,vectors),"original route");
    const unsigned original_csr=_mm_getcsr();
    match(out,reference.data(),out_size,out_size,"original vs GGML");
    reset();
    require(triple::product(blocks,weights.data,stride,rows,vectors,n,panel.data,space),"triple route");
    require(original_csr==_mm_getcsr(),"FP environment");
    match(out,reference.data(),out_size,out_size,"triple vs GGML");
    inspect(blocks,vectors,panel.data,weights.data+(rows-3)*stride,stride);
    auto reject=[&](size_t limit) {
        reset();
        require(!triple::product(blocks,weights.data,stride,rows,vectors,n,panel.data,limit),
                "exceptional input accepted");
        require(std::all_of(out,out+out_size,[](float v){return v==empty;}),"partial output");
        ++declined;
    };
    reject(space-1);
    // Independently plant -128 at one end of every scattered input.
    for (int j=0; j<n; ++j) {
        auto &value=inputs.data[j*34*blocks+(high ? 34*blocks-1 : 2)];
        const char saved=value;
        value=char(-128);
        reject(space);
        value=saved;
    }
}

void check(bool enabled) {
    require(triple::allowed(90,1530,128,n)==enabled,"expected dispatch");
    std::vector<char> w(16*258*17), x(n*258*34);
    std::vector<float> out(n*16,empty);
    llmcpu_row vectors[n];
    for (int i=0;i<n;i++) vectors[i]={x.data()+i*258*34,out.data()+16*i};
    for (int count : {0,1,7,8,9,15,16,17,32}) {
        for (int blocks : {0,1,2,3,90,91,120,121,122,258}) {
            if (enabled && count==n && (blocks==2 || blocks==90 || blocks==120)) continue;
            require(!triple::product(blocks,w.data(),size_t(17*blocks),16,vectors,count,scratch,sizeof scratch),
                    "invalid or disabled shape");
            ++declined;
        }
    }
    require(!triple::allowed(90,1530,12,n) && !triple::allowed(90,1530,18,n) &&
            !triple::allowed(90,1529,16,n) && !triple::allowed(90,SIZE_MAX,16,n),"shape guard");
    require(std::all_of(out.begin(),out.end(),[](float v){return v==empty;}),"disabled store");
    int cases=0;
    if (enabled) {
        auto reject=[&](const char *weights, const llmcpu_row *v, void *space) {
            require(!triple::product(90,weights,1530,16,v,n,space,sizeof scratch),"null pointer");
            require(std::all_of(out.begin(),out.end(),[](float x){return x==empty;}),"partial output");
            ++declined;
        };
        reject(nullptr,vectors,scratch);
        reject(w.data(),nullptr,scratch);
        reject(w.data(),vectors,nullptr);
        vectors[15].output=nullptr;
        reject(w.data(),vectors,scratch);
        vectors[15].output=out.data()+16*15;
        vectors[15].input=nullptr;
        reject(w.data(),vectors,scratch);
        const auto saved=_mm_getcsr();
        for (int k : {2,4,32,90,118,120}) for (int rows : {16,20,24,64,128})
            for (bool high : {false,true}) for (int pattern=0;pattern<4;++pattern) {
                // Every shape tries each rounding mode, and the full suite
                // rotates flush-to-zero and denormals-are-zero controls.
                const unsigned flags=0x1f80u | unsigned(pattern)*0x2000u |
                                     (high ? 64u : 0u) | (rows%3 ? 0x8000u : 0u);
                boundary(k,rows,high,pattern,flags);
                ++cases;
            }
        _mm_setcsr(saved);
    }
    std::printf("PASS mxtriple enabled=%d cases=%d checked=%llu declined=%llu\n",
                int(enabled),cases,compared,declined);
}

int number(const char *value, int lo, int hi) {
    char *end;
    errno=0;
    const long x=std::strtol(value,&end,10);
    require(!errno && *value && !*end && x>=lo && x<=hi,"invalid numeric argument");
    return int(x);
}

u64 nanos() {
    timespec now;
    require(!clock_gettime(CLOCK_MONOTONIC_RAW,&now),"clock_gettime");
    return u64(now.tv_sec)*1000000000+now.tv_nsec;
}

int one_cpu() {
    cpu_set_t set;
    require(!sched_getaffinity(0,sizeof set,&set) && CPU_COUNT(&set)==1,"pin one logical CPU");
    const int cpu=sched_getcpu();
    require(cpu>=0 && cpu<CPU_SETSIZE && CPU_ISSET(cpu,&set),"wrong CPU");
    return cpu;
}

void time_cases(int argc, char **argv) {
    // Each bank owns separate weights, activation rows and outputs. For
    // repeated visits check the final complete sweep after the clock.
    require(argc==10,"time K rows inputs banks pairs visits input_step seed");
    const int width=number(argv[2],64,8192), rows=number(argv[3],16,8192);
    require(number(argv[4],n,n)==n,"requires 16 inputs");
    const int banks=number(argv[5],1,4096);
    const int pairs=number(argv[6],2,200), visits=number(argv[7],1,65536);
    const int step=number(argv[8],1,8), seed=number(argv[9],1,0x7fffffff);
    const int cpu=one_cpu(), blocks=width/32;
    const size_t stride=blocks*17, matrix=rows*stride, in_pitch=34*blocks*step;
    const size_t in_bytes=n*in_pitch, out_pitch=rows+3, out_size=n*out_pitch+1;
    require(!(width%64) && !(pairs%2) && !(visits%banks) &&
            triple::allowed(blocks,stride,rows,n),"shape or dispatch");
    require((matrix+in_bytes+2*out_size*sizeof(float))*banks<=size_t(512)*1024*1024,
            "data limit 512 MiB");
    rng=uint32_t(seed);
    std::vector<char> matrices(matrix*banks+64), inputs(in_bytes*banks);
    char *weights=matrices.data()+((64-uintptr_t(matrices.data())%64)%64);
    std::vector<float> outputs(out_size*banks,empty), refs=outputs;
    std::vector<std::array<llmcpu_row,n>> vec(banks);
    constexpr int order[n]={0,5,11,7,14,6,3,12,10,2,15,9,1,4,8,13};
    for (int b=0;b<banks;++b) {
        auto *w=weights+b*matrix;
        make_weights(w,blocks,rows,stride,0);
        for (int j=0;j<n;++j) {
            auto *x=inputs.data()+b*in_bytes+order[j]*in_pitch;
            const auto offset=b*out_size+order[n-1-j]*out_pitch+1;
            make_input(x,blocks,0);
            vec[b][j]={x,outputs.data()+offset};
            oracle(blocks,w,stride,rows,x,refs.data()+offset);
        }
    }
    const u64 scores=u64(banks)*n*rows;
    std::printf("{\"kind\":\"plan\",\"cpu\":%d,\"width\":%d,\"rows\":%d,\"inputs\":%d,"
                "\"banks\":%d,\"pairs\":%d,\"visits\":%d,\"input_step\":%d,\"seed\":%d,"
                "\"weight_bytes\":%zu,\"input_span\":%zu,\"original_panel\":%zu,"
                "\"triple_panel\":%zu,\"reference_scores\":%llu}\n",
                cpu,width,rows,n,banks,pairs,visits,step,seed,matrix*banks,in_bytes*banks,
                size_t(blocks/2)*(128*8+64),triple::bytes(blocks,n),scores);
    auto run=[&](bool candidate, int count) {
        std::fill(outputs.begin(),outputs.end(),empty);
        const auto t0=nanos();
        bool valid=true;
        for (int rep=0;rep<count;rep+=banks) for (int b=0;b<banks;++b) {
            auto *w=weights+b*matrix;
            auto *v=vec[b].data();
            valid&=candidate ? triple::product(blocks,w,stride,rows,v,n,scratch,sizeof scratch) :
                                 original(blocks,w,stride,rows,v);
        }
        const auto ns=nanos()-t0;
        require(valid && ns>0,"benchmark fallback");
        match(outputs.data(),refs.data(),refs.size(),scores,candidate ? "triple" : "original");
        return ns;
    };
    run(false,banks);
    run(true,banks);
    for (int i=0;i<pairs;++i) {
        const bool triple_first=(i^(i>>1)^(i>>2)^seed)&1;
        u64 elapsed[2];
        elapsed[triple_first]=run(triple_first,visits);
        elapsed[!triple_first]=run(!triple_first,visits);
        require(one_cpu()==cpu,"CPU changed");
        std::printf("{\"kind\":\"pair\",\"id\":%d,\"first\":\"%s\",\"original_ns\":%llu,"
                    "\"triple_ns\":%llu}\n",i+1,triple_first ? "triple" : "original",elapsed[0],elapsed[1]);
        std::fflush(stdout);
    }
    require(compared==2*scores*(pairs+1),"score coverage");
    std::printf("{\"kind\":\"pass\",\"checked_scores\":%llu}\n",compared);
}
} // namespace

int main(int argc, char **argv) {
    require(argc>=2,"expected guard, disabled or time");
    const bool disabled=!std::strcmp(argv[1],"disabled");
    require(llmcpu::detect().supported(),"requires x86-64-v3");
    if (!disabled) require(llmcpu::detect().evex(),"requires AVX-512 VNNI and OS state");
    ggml_cpu_init();
    if (argc==2 && (disabled || !std::strcmp(argv[1],"guard"))) check(!disabled);
    else if (!std::strcmp(argv[1],"time")) time_cases(argc,argv);
    else require(false,"unknown phase");
}
