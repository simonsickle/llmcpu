// No GGUF or model required. Guard pages and a fixed synthetic experiment.
#include "window.hpp"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
using namespace mxscale65;
constexpr int pitch = 16*row, xbytes = blocks*34;
constexpr unsigned near = 0x1f80;
constexpr float blank = -23903.0f;
uint64_t compared=0, declines=0, misses=0, hits=0, plus=0, minus=0;
uint32_t rng=0x45beff31u;
uint32_t next() {
    rng^=rng<<13;
    rng^=rng>>17;
    rng^=rng<<5;
    return rng;
}
void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr,"mxscale65 FAIL %s after %llu scores\n",message,(unsigned long long)compared);
        std::exit(2);
    }
}
void same(const float *actual, const float *expected, int n, const char *message) {
    require(!std::memcmp(actual,expected,size_t(n)*sizeof(float)),message);
    compared+=n;
}
uint32_t bits(float v) {
    uint32_t b;
    std::memcpy(&b,&v,4);
    return b;
}
void half(char *x, unsigned h) {
    const auto v=uint16_t(h);
    std::memcpy(x,&v,2);
}
struct Pages {
    char *mapping, *p;
    size_t total;
    Pages(size_t n, bool high) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        total=(2+(n+page-1)/page)*page;
        mapping=static_cast<char *>(mmap(nullptr,total,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(mapping!=MAP_FAILED && !mprotect(mapping+page,total-2*page,PROT_READ|PROT_WRITE),"guard mapping");
        p=high ? mapping+total-page-n : mapping+page;
    }
    ~Pages() { munmap(mapping,total); }
    Pages(const Pages &)=delete;
    Pages &operator=(const Pages &)=delete;
};

void weights(char *w, int k) {
    for (int i=0; i<k; ++i) {
        w[17*i]=char(116+next()%16);
        for (int j=1; j<=16; ++j) w[17*i+j]=char(next());
    }
}
void input(char *x, int k, bool tiny=false) {
    for (int i=0; i<k; ++i) {
        half(x+34*i,(i&1 ? 0x8000u : 0u) | (tiny ? 1u : 0x0800u+next()%0x2200u));
        for (int j=2; j<34; ++j) x[34*i+j]=char(int(next()%255)-127);
        x[34*i+2]=char(-127);
        x[34*i+3]=char(127);
    }
}
void reference(int k, const char *w, size_t stride, const char *x, float *out, int rows) {
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    for (int i=0; i<rows; ++i) dot(32*k,out+i,0,w+i*stride,0,x,0,1);
}

void boundary(bool high) {
    Pages ws(3*pitch+row,high), xs(xbytes,high), ps(panel_bytes,high), store(16,high);
    char *w=ws.p, *x=xs.p, *panel=ps.p;
    auto *out=reinterpret_cast<float *>(store.p);
    const llmcpu_row v{x,out};
    input(x,blocks,true);
    for (int i=0; i<4; ++i) weights(w+i*pitch,blocks);
    select(trace_candidate);
    uint64_t expected_hits=0, expected_misses=0;
    auto check=[&](bool expect, unsigned csr, bool zero) {
        _mm_setcsr(csr);
        require(!llmcpu_mxprepare512(pairs,panel,&v,1),"legal preparation");
        float original[4], upstream[4];
        reference(blocks,w,pitch,x,upstream,4);
        _mm_setcsr(csr);
        __real_llmcpu_mxrows_1(pairs,original,w,panel,pitch);
        const auto original_csr=_mm_getcsr();
        same(original,upstream,4,"ordinary kernel vs GGML");
        std::fill_n(out,4,blank);
        _mm_setcsr(csr);
        const int result=mxscale65_try(pairs,out,w,panel,pitch);
        require(result==int(expect),"scale range decision");
        if (expect) {
            same(out,upstream,4,"direct window");
            ++expected_hits;
        } else {
            for (int j=0; j<4; ++j) require(out[j]==blank,"rejected tile wrote output");
            ++expected_misses;
        }
        std::fill_n(out,4,blank);
        _mm_setcsr(csr);
        llmcpu_mxrows_1(pairs,out,w,panel,pitch);
        const auto candidate_csr=_mm_getcsr();
        require(candidate_csr==original_csr,"floating point environment");
        same(out,upstream,4,"link wrapper replay");
        if (zero) {
            for (int j=0; j<4; ++j) {
                const auto b=bits(out[j]);
                require((b&0x7fffffffu)==0,"signed zero magnitude");
                if (b>>31) ++minus;
                else ++plus;
            }
        }
    };
    // Every E8M0 byte at both ends of each even/odd lane pair in all
    // four streams. For every byte the 16 placements cover all four
    // rounding modes and all four DAZ/FTZ combinations.
    for (int code=0; code<=255; ++code) {
        for (int pos=0; pos<16; ++pos) {
            const int at=(pos/4)*pitch+17*((pos&2 ? 88 : 0)+(pos&1));
            auto saved=w[at];
            w[at]=char(code);
            const unsigned csr=near|4u|unsigned(pos&3)*0x2000u|(pos&4 ? 64u : 0u)|(pos&8 ? 0x8000u : 0u);
            check(code>=116 && code<=131,csr,false);
            w[at]=saved;
        }
    }
    // One miss at every possible position, including interior blocks.
    for (int j=0;j<360;++j) {
        const int at=(j/90)*pitch+17*(j%90);
        const auto saved=w[at];
        w[at]=char(j&1 ? 115 : 132);
        check(false,near,false);
        w[at]=saved;
    }
    for (int r=0;r<4;++r) for (int i=0;i<blocks;++i) w[r*pitch+17*i]=char(255);
    check(false,near,false);
    // Assemble all-positive integer dots times both signed FP16 zeros.
    for (int r=0;r<4;++r) for (int i=0;i<blocks;++i) {
        w[r*pitch+17*i]=char(116+i%16);
        std::memset(w+r*pitch+17*i+1,0x11,16);
    }
    for (unsigned mode=0; mode<4; ++mode) for (unsigned sign : {0u,0x8000u}) {
        for (int i=0;i<blocks;++i) {
            half(x+34*i,sign);
            std::memset(x+34*i+2,1,32);
        }
        check(true,near|mode*0x2000u,true);
        w[3*pitch+17*89]=char(132);
        check(false,near|mode*0x2000u,true);
        w[3*pitch+17*89]=char(116+89%16);
    }
    _mm_setcsr(near);
    const auto c=counts();
    require(c.hits==expected_hits && c.replays==expected_misses && c.ordinary==0 &&
            c.prepares==c.tiles && c.ready==c.tiles && c.rejected==0 &&
            c.tiles==expected_hits+expected_misses,"trace coverage");
    misses+=c.replays;
    hits+=c.hits;
}
void dispatch() {
    std::array<char,xbytes*2> x{};
    std::vector<char> w(64*(row+17));
    std::array<float,130> out, expected;
    const llmcpu_row v[2]={{x.data(),out.data()+1},{x.data()+xbytes,out.data()+65}};
    input(x.data(),blocks);
    input(x.data()+xbytes,blocks);
    auto fill=[&](int k,int stride) {
        for (int i=0;i<64;++i) weights(w.data()+i*stride,k);
    };
    auto call=[&](int k,int stride,int m,int n,Arm arm) {
        out.fill(blank);
        expected.fill(blank);
        select(arm);
        for (int j=0;j<n;++j) reference(k,w.data(),stride,v[j].input,expected.data()+1+64*j,m);
        llmcpu_pairs(GGML_TYPE_MXFP4,32*k,w.data(),stride,m,v,n);
        require(!std::memcmp(out.data(),expected.data(),out.size()*sizeof(float)),"dispatched product and output guards");
        compared+=m*n;
        return counts();
    };
    fill(blocks,row);
    auto c=call(blocks,row,64,1,trace_current);
    require(c.prepares==1 && c.ready==1 && c.tiles==16 && c.ordinary==16 && !c.hits && !c.replays,"control trace");
    c=call(blocks,row,64,1,trace_candidate);
    require(c.hits==16 && c.tiles==16 && !c.replays && !c.ordinary,"candidate trace");
    for (int i=0;i<7;++i) w[(i+48)*row+17*89]=char(132);
    c=call(blocks,row,64,1,trace_candidate);
    require(c.hits==9 && c.replays==7 && c.tiles==16 && c.ordinary==0,"seven rejected tiles");
    for (auto arm : {candidate,current}) {
        c=call(blocks,row,64,1,arm);
        require(!c.prepares && !c.tiles && !c.hits && !c.replays && !c.ordinary,"timed path instrumented");
    }
    fill(blocks,row);
    for (int pos : {2,xbytes-1}) {
        const char keep=x[pos];
        x[pos]=char(-128);
        c=call(blocks,row,64,1,trace_candidate);
        require(c.prepares==1 && c.rejected==1 && !c.ready && !c.tiles,"signed-byte exception");
        x[pos]=keep;
        ++declines;
    }
    llmcpu_verify_range verify{};
    verify.flags=1;
    llmcpu_set_verify(verify);
    c=call(blocks,row,64,1,trace_candidate);
    llmcpu_set_verify({});
    require(c.rejected==1 && c.ordinary==16 && !c.hits,"ordered path");
    ++declines;
    c=call(blocks,row,64,2,trace_candidate);
    require(!c.prepares && !c.tiles,"two inputs changed");
    ++declines;
    c=call(blocks,row,20,1,trace_candidate);
    require(c.tiles==5 && c.ordinary==5,"short ticket");
    ++declines;
    fill(blocks,row+17);
    c=call(blocks,row+17,64,1,trace_candidate);
    require(c.tiles==16 && c.ordinary==16,"padded stride");
    ++declines;
    for (int k : {2,88,89}) {
        fill(k,k*17);
        c=call(k,k*17,64,1,trace_candidate);
        require(!c.prepares && !c.hits && !c.replays && c.ordinary==c.tiles,"other K");
        ++declines;
    }

    fill(blocks,row);
    alignas(64) unsigned char panel[panel_bytes], other[panel_bytes];
    for (int control=0;control<5;++control) {
        select(trace_candidate);
        input(x.data(),blocks);
        if (control==0) half(x.data()+34*89,0x7c00u);
        if (control==1) half(x.data()+34*89,0xfe11u);
        require(!llmcpu_mxprepare512(pairs,panel,v,1),"panel test");
        std::memcpy(other,panel,sizeof(panel));
        const auto *used=control==2 ? other : panel;
        if (control==3) select(trace_candidate);
        if (control==4) _mm_setcsr(near&~0x200u); // divide-by-zero trap, no division here
        __real_llmcpu_mxrows_1(pairs,expected.data(),w.data(),used,pitch);
        llmcpu_mxrows_1(pairs,out.data(),w.data(),used,pitch);
        _mm_setcsr(near);
        same(out.data(),expected.data(),4,"ineligible panel fallback");
        c=counts();
        require(c.ordinary==1 && !c.hits && !c.replays,"panel guard");
        ++declines;
    }
    // Reject invalid high-level shapes and late -128 before the first store.
    for (int trial=0;trial<6;++trial) {
        select(trace_candidate);
        out.fill(blank);
        input(x.data(),blocks);
        if (trial==5) x[xbytes-1]=char(-128);
        require(!llmcpu_mxrows512(trial==0 ? 89 : blocks,w.data(),trial==1 ? row-1 : row,
                                  trial==2 ? 12 : trial==3 ? 63 : 64,v,trial==4 ? 2 : 1,panel),
                "invalid strip accepted");
        require(std::all_of(out.begin(),out.end(),[](float f){return f==blank;}) && !counts().tiles,
                "declined strip produced output");
        ++declines;
    }
}

void guard() {
    const auto original=_mm_getcsr();
    _mm_setcsr(near);
    boundary(false);
    boundary(true);
    dispatch();
    _mm_setcsr(original);
    require(plus && minus && hits==528 && misses==8418 && declines==20 && compared==74616,"incomplete guard coverage");
    std::printf("PASS mxscale65 scores=%llu direct_hits=%llu replay_tiles=%llu declines=%llu"
                " positive_zero=%llu negative_zero=%llu exponents=256 guard_ends=2\n",
                (unsigned long long)compared,(unsigned long long)hits,(unsigned long long)misses,
                (unsigned long long)declines,(unsigned long long)plus,(unsigned long long)minus);
}
uint64_t nanos(clockid_t id) {
    timespec t{};
    require(!clock_gettime(id,&t),"clock");
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
void screen(int banks) {
    require(banks==1 || banks==32,"bank count");
    const int rows=2880*banks, tiles=rows/4;
    std::vector<char> w(size_t(rows)*row);
    std::vector<float> out(rows), expected(rows);
    std::array<char,xbytes> x{};
    input(x.data(),blocks);
    for (int j=0;j<rows;++j) weights(w.data()+size_t(j)*row,blocks);
    // A controlled miss rate, not a replay of weight or routing data.
    int failures=0;
    for (int i=0;i<tiles;++i) if ((i*7+1152)%2304<7) {
        const int r=i/16*64+i%16+(failures%4)*16;
        w[size_t(r)*row+17*(failures%90)]=char(132+failures%3);
        ++failures;
    }
    reference(blocks,w.data(),row,x.data(),expected.data(),rows);
    auto run=[&] {
        for (int start=0;start<rows;start+=64) {
            const llmcpu_row v{x.data(),out.data()+start};
            llmcpu_pairs(GGML_TYPE_MXFP4,2880,w.data()+size_t(start)*row,row,64,&v,1);
        }
    };
    for (auto arm : {trace_current,trace_candidate}) {
        select(arm);
        std::fill(out.begin(),out.end(),blank);
        run();
        same(out.data(),expected.data(),rows,"synthetic screen coverage");
        const auto c=counts();
        require(c.ready==unsigned(rows/64) && c.tiles==unsigned(tiles) &&
                (arm==trace_current ? c.ordinary==c.tiles :
                 c.replays==unsigned(failures) && c.hits+c.replays==c.tiles),"synthetic trace counts");
    }
    std::printf("{\"banks\":%d,\"tiles\":%d,\"failures\":%d,\"rows\":%d,\"bytes_per_arm\":141004800}\n",
                banks,tiles,failures,rows);
    auto measure=[&](int pair,int position,int arm) {
        select(arm ? candidate : current);
        std::fill(out.begin(),out.end(),blank);
        const auto t=nanos(CLOCK_MONOTONIC_RAW), cpu=nanos(CLOCK_PROCESS_CPUTIME_ID);
        for (int j=0; j<32/banks; ++j) run();
        const auto cpu_ns=nanos(CLOCK_PROCESS_CPUTIME_ID)-cpu, wall_ns=nanos(CLOCK_MONOTONIC_RAW)-t;
        same(out.data(),expected.data(),rows,"timed run score");
        const auto c=counts();
        require(!c.prepares && !c.tiles,"trace in clock");
        std::printf("{\"pair\":%d,\"position\":%d,\"arm\":%d,\"wall_ns\":%llu,\"cpu_ns\":%llu}\n",
                    pair,position,arm,(unsigned long long)wall_ns,(unsigned long long)cpu_ns);
    };
    int j=0;
    for (int arm : {0,1,1,0}) measure(-1,j++,arm);
    constexpr char order[]="011010010110";
    for (int i=0;i<12;++i)
        for (int pos=0;pos<2;++pos) measure(i,pos,(order[i]-'0')^pos);
    std::printf("{\"scores_compared\":%llu,\"complete\":true}\n",(unsigned long long)compared);
}
} // namespace
int main(int argc,char **argv) {
    require(argc==2,"usage: probe guard|disabled|resident|stream");
    ggml_cpu_init();
    if (!std::strcmp(argv[1],"disabled")) {
        require(!mxscale65::enabled(),"expected disabled controls");
        std::puts("PASS mxscale65 disabled");
        return 0;
    }
    require(mxscale65::enabled(),"need AVX-512 VNNI and LLMCPU_STOCK=0");
    if (!std::strcmp(argv[1],"guard")) guard();
    else if (!std::strcmp(argv[1],"resident")) screen(1);
    else if (!std::strcmp(argv[1],"stream")) screen(32);
    else require(false,"unknown action");
}
