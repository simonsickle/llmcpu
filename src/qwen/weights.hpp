#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <map>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "draft.hpp"

namespace qw {
using std::string;
using std::vector;
inline void require(bool ok, const string &why) {
    if (!ok) throw std::runtime_error(why);
}

struct Mapping {
    uint8_t *p = nullptr;
    size_t size = 0;
    Mapping() = default;
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    Mapping(Mapping &&m) noexcept : p(m.p), size(m.size) { m.p = nullptr; }
    ~Mapping() { if (p) munmap(p,size); }
    void alloc(size_t bytes, bool huge=true) {
        constexpr size_t page = 1u << 21;
        size = huge ? (bytes+page-1)&~(page-1) : bytes;
        void *a=mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        require(a!=MAP_FAILED,"Out of memory packing weights");
        p=static_cast<uint8_t *>(a);
        madvise(p,size,huge?MADV_HUGEPAGE:MADV_NOHUGEPAGE);
    }
    void open_file(const char *path) {
        int fd=open(path,O_RDONLY);
        require(fd>=0,string("Cannot open ")+path);
        auto bytes=lseek(fd,0,SEEK_END);
        if (bytes<32) { close(fd); throw std::runtime_error("Missing GGUF header"); }
        size=bytes;
        void *a=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(a!=MAP_FAILED,"Cannot map GGUF");
        p=static_cast<uint8_t *>(a);
    }
};

// Narrow GGUF v3 reader for the supported dense BF16 checkpoints.
struct ModelFile {
    Mapping file;
    string architecture;
    struct Shape { size_t offset; uint32_t type, cols, rows; };
    std::map<string,Shape> tensors;
    std::map<string,uint32_t> ints;
    std::map<string,float> floats;
    size_t position=0, start=0;
    const uint8_t *take(size_t n) {
        if (n>file.size-position) throw std::runtime_error("Truncated GGUF");
        position+=n;
        return file.p+position-n;
    }
    template<class T> T read() {
        T v; std::memcpy(&v,take(sizeof v),sizeof v); return v;
    }
    string str() {
        const size_t n=read<uint64_t>();
        return {reinterpret_cast<const char *>(take(n)),n};
    }
    void skip(uint32_t type,int depth=0) {
        static constexpr uint8_t sizes[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
        if (type>=std::size(sizes)||depth>2) throw std::runtime_error("Invalid GGUF metadata");
        if (type==8) take(read<uint64_t>());
        else if (type==9) {
            auto item=read<uint32_t>();
            auto count=read<uint64_t>();
            require(count<=file.size-position,"Invalid array count");
            for (size_t i=0;i<count;i++) skip(item,depth+1);
        } else take(sizes[type]);
    }
    explicit ModelFile(const char *path) {
        file.open_file(path);
        require(read<uint32_t>()==0x46554747 && read<uint32_t>()==3,"Expected GGUF v3");
        auto count=read<uint64_t>(), meta=read<uint64_t>();
        require(count<=4096 && meta<=65536,"Unexpected GGUF counts");
        for (size_t i=0;i<meta;i++) {
            auto key=str();
            auto type=read<uint32_t>();
            if (type==4) ints[key]=read<uint32_t>();
            else if (type==6) floats[key]=read<float>();
            else if (key=="general.architecture" && type==8) architecture=str();
            else skip(type);
        }
        require(architecture=="qwen2" || architecture=="llama","Expected Qwen2 or Llama architecture");
        for (size_t i=0;i<count;i++) {
            auto name=str();
            auto rank=read<uint32_t>();
            require(rank==1 || rank==2,"Unexpected tensor rank");
            auto cols=read<uint64_t>(), rows=rank==2?read<uint64_t>():1;
            auto type=read<uint32_t>();
            auto off=read<uint64_t>();
            require(cols>0 && cols<65536 && rows>0 && rows<=262144 &&
                    (type==0 || type==30) && off%32==0,"Expected aligned FP32 or BF16 tensors");
            require(tensors.emplace(name,Shape{off,type,uint32_t(cols),uint32_t(rows)}).second,
                    "Duplicate tensor");
        }
        require(!ints.contains("general.alignment") || ints.at("general.alignment")==32,
                "Expected GGUF alignment of 32");
        start=(position+31)&~size_t(31);
        for (auto &[name,t]:tensors) {
            size_t bytes=size_t(t.cols)*t.rows*(t.type?2:4);
            require(start<=file.size && t.offset<=file.size-start && bytes<=file.size-start-t.offset,
                    "Truncated tensor "+name);
        }
    }
    template<class T> const T *tensor(const string &name,int cols,int rows=1) const {
        auto i=tensors.find(name);
        require(i!=tensors.end(),"Missing "+name);
        auto t=i->second;
        require(t.cols==uint32_t(cols) && t.rows==uint32_t(rows) && t.type==(sizeof(T)==2?30u:0u),
                "Shape or precision mismatch for "+name);
        return reinterpret_cast<const T *>(file.p+start+t.offset);
    }
};

using Kernel=void(float *,const uint8_t *,const uint32_t *,size_t,const uint8_t *,const uint8_t *);
#ifdef QW_AVX2
extern "C" { Kernel bf2_raw,bf2_dict,bf2_prompt_raw,bf2_prompt_dict; }
inline Kernel *kernels2[2][2]={{bf2_raw,bf2_dict},{bf2_prompt_raw,bf2_prompt_dict}};
// Split a vector of 16 packed BF16 values into odd and even FP32 vectors.
inline void expand_pairs(uint32_t *x,__m256i packed) {
    auto hi=_mm256_and_si256(packed,_mm256_set1_epi32(int(0xffff0000u)));
    _mm256_storeu_si256((__m256i *)x,hi);
    _mm256_storeu_si256((__m256i *)(x+8),_mm256_slli_epi32(packed,16));
}
#else
extern "C" {
    Kernel bf_prompt_raw_1,bf_prompt_raw_2,bf_prompt_raw_3,bf_prompt_raw_4,bf_prompt_raw_5,bf_prompt_raw_6,bf_prompt_raw_7,bf_prompt_raw_8,bf_prompt_raw_9,bf_prompt_raw_10,bf_prompt_raw_11,bf_prompt_raw_12;
    Kernel bf_prompt_dict_1,bf_prompt_dict_2,bf_prompt_dict_3,bf_prompt_dict_4,bf_prompt_dict_5,bf_prompt_dict_6,bf_prompt_dict_7,bf_prompt_dict_8,bf_prompt_dict_9,bf_prompt_dict_10,bf_prompt_dict_11,bf_prompt_dict_12;
    Kernel bf_raw_1,bf_raw_2,bf_raw_3,bf_raw_4,bf_raw_5,bf_raw_6;
    Kernel bf_dict_1,bf_dict_2,bf_dict_3,bf_dict_4,bf_dict_5,bf_dict_6;
}
inline Kernel *prompt_kernels[2][prompt_lanes]={
    {bf_prompt_raw_1,bf_prompt_raw_2,bf_prompt_raw_3,bf_prompt_raw_4,bf_prompt_raw_5,bf_prompt_raw_6,bf_prompt_raw_7,bf_prompt_raw_8,bf_prompt_raw_9,bf_prompt_raw_10,bf_prompt_raw_11,bf_prompt_raw_12},
    {bf_prompt_dict_1,bf_prompt_dict_2,bf_prompt_dict_3,bf_prompt_dict_4,bf_prompt_dict_5,bf_prompt_dict_6,bf_prompt_dict_7,bf_prompt_dict_8,bf_prompt_dict_9,bf_prompt_dict_10,bf_prompt_dict_11,bf_prompt_dict_12}
};
inline Kernel *kernels[2][lanes]={
    {bf_raw_1,bf_raw_2,bf_raw_3,bf_raw_4,bf_raw_5,bf_raw_6},
    {bf_dict_1,bf_dict_2,bf_dict_3,bf_dict_4,bf_dict_5,bf_dict_6}
};

#endif
struct WeightSource { const uint16_t *w; int rows; };

// Pack two adjacent rows directly from the source. AVX-512 VBMI uses the
// high bit to select one of two 128-byte tables. 0xff marks a literal.
struct Encoder {
#ifdef __AVX512VBMI__
    __m512i table[4];
    explicit Encoder(const uint8_t *map) {
        for(int i=0;i<4;i++) table[i]=_mm512_loadu_si512(map+64*i);
    }
    __m512i indices(__m512i hi) const {
        auto lo_half=_mm512_permutex2var_epi8(table[0],hi,table[1]);
        auto hi_half=_mm512_permutex2var_epi8(table[2],hi,table[3]);
        return _mm512_mask_blend_epi8(_mm512_movepi8_mask(hi),lo_half,hi_half);
    }
#else
    const uint8_t *table;
    explicit Encoder(const uint8_t *map):table(map) {}
#endif
    bool encode(uint8_t *dst,const uint16_t *a,const uint16_t *b) const {
#ifdef __AVX512VBMI__
        auto x0=_mm512_loadu_si512(a), x1=_mm512_loadu_si512(a+32);
        auto y0=_mm512_loadu_si512(b), y1=_mm512_loadu_si512(b+32);
        auto x=indices(_mm512_packus_epi16(_mm512_srli_epi16(x0,8),_mm512_srli_epi16(x1,8)));
        auto y=indices(_mm512_packus_epi16(_mm512_srli_epi16(y0,8),_mm512_srli_epi16(y1,8)));
        if(_mm512_movepi8_mask(_mm512_or_si512(x,y))) return false;
        auto m=_mm512_set1_epi16(255);
        _mm512_storeu_si512(dst,_mm512_or_si512(x,_mm512_slli_epi16(y,4)));
        _mm512_storeu_si512(dst+64,_mm512_packus_epi16(_mm512_and_si512(x0,m),_mm512_and_si512(x1,m)));
        _mm512_storeu_si512(dst+128,_mm512_packus_epi16(_mm512_and_si512(y0,m),_mm512_and_si512(y1,m)));
#else
        // vpunpcklbw and vpunpckhbw interleave within 128-bit lanes.
        for(int q=0;q<64;q++) {
            int j=(q&7)+(q>>4)*8+(q&8)*4;
            int x=table[a[j]>>8],y=table[b[j]>>8];
            if((x|y)>15) return false;
            dst[q]=x|(y<<4);
            dst[q+64]=a[j];
            dst[q+128]=b[j];
        }
#endif
        return true;
    }
};

// Group two adjacent rows and 64 adjacent columns. Each literal is 256 bytes.
// When all upper bytes occur in the 16-entry codebook, store 64 bytes of
// indices followed by 128 exact lower bytes. No rounding or dropped outliers.
struct Matrix {
    Mapping data;
    vector<size_t> offsets;
    vector<uint8_t> flags;
    std::array<uint8_t,16> dictionary{};
    int rows=0, cols=0;
    bool compact=false, draft=false;
    size_t bytes=0;

    void pack(int k, std::initializer_list<WeightSource> parts, bool compress, bool huge=true, bool is_draft=false) {
        cols=k; compact=compress;
        require(k>0 && k%32==0,"K must be a positive multiple of 32");
        vector<const uint16_t *> source;
        for(auto [w,n]:parts) {
            require(n>0 && n%64==0,"Rows must be a positive multiple of 64");
            for(int i=0;i<n;i+=64) source.push_back(w+size_t(i)*k);
            rows+=n;
        }
        draft=is_draft;
        if(draft) {
            bytes=size_t(rows/64)*(k/32)*1152;
            data.alloc(bytes,huge);
            size_t offset=0;
            for(auto [w,n]:parts) {
#ifdef QW_AVX2
                draft_pack_bf16(data.p+offset,w,n,k);
#else
                pack_draft_512(data.p+offset,w,n,k);
#endif
                offset+=size_t(n/64)*(k/32)*1152;
            }
            return;
        }
        require(k%64==0,"Reference mode requires a multiple of 64");
        uint8_t code[256];
        std::memset(code,255,sizeof code);
        if (compact) {
            // The dictionary affects compression ratio only. Sampling avoids
            // an extra full read of the matrix. A missed byte forces a literal.
            std::array<int,256> hist{}, order{};
            std::iota(order.begin(),order.end(),0);
            for (auto p:source)
                for(int i=0;i<k*64;i+=257) hist[p[i]>>8]++;
            std::partial_sort(order.begin(),order.begin()+16,order.end(),
                              [&](int a,int b){return hist[a]>hist[b];});
            for (int i=0;i<16;i++) {
                dictionary[i]=order[i];
                code[order[i]]=i;
            }
        }
        int blocks=k/2, tiles=rows/64;
        offsets.resize(tiles);
        flags.resize(compact?size_t(tiles)*blocks:1);
        data.alloc(size_t(rows)*k*2,huge);
        size_t total=0;
        // Assign a contiguous slab per worker and pack consecutively within
        // each slab. Unused virtual pages at slab ends need no reads at run time.
        #pragma omp parallel reduction(+:total)
        {
            int lo=tiles*omp_get_thread_num()/omp_get_num_threads();
            int hi=tiles*(omp_get_thread_num()+1)/omp_get_num_threads();
            uint8_t *cursor=data.p+size_t(lo)*k*128;
            const Encoder encoder(code);
            for(int t=lo;t<hi;t++) {
                auto w=source[t];
                offsets[t]=cursor-data.p;
                size_t block=size_t(t)*blocks;
                for(int r=0;r<64;r+=2) {
                    for(int j=0;j<k;j+=64) {
                        auto a=w+r*k+j,b=a+k;
                        bool literal=!compact || !encoder.encode(cursor,a,b);
                        if(compact) flags[block++]=literal;
                        if(literal) {
                            std::memcpy(cursor,a,128);
                            std::memcpy(cursor+128,b,128);
                        }
                        cursor+=literal?256:192;
                    }
                }
                total+=size_t(cursor-data.p)-offsets[t];
            }
        }
        bytes=total+offsets.size()*sizeof(size_t)+flags.size();
    }

#ifndef QW_AVX2
    void run_tile(int tile,int batch,const uint32_t *x,float *y,bool prompt) const {
        auto kernel=prompt?prompt_kernels[compact][batch-1]:kernels[compact][batch-1];
        kernel(y,data.p+offsets[tile],x,cols/2,
            flags.data()+(compact?size_t(tile)*(cols/2):0),dictionary.data());
    }
#endif
    // All members of the same OpenMP team enter this method together.
    void run(int batch,const uint32_t *x,float *out,const DraftInput *a=nullptr,bool prompt=false) const {
        if (draft) {
            project_draft(data.p,batch,rows,cols,*a,out);
            return;
        }
#ifdef QW_AVX2
        auto kernel=kernels2[prompt][compact];
        #pragma omp for schedule(static)
        for(int t=0;t<rows/64;t++) {
            auto f=flags.data()+(compact?size_t(t)*(cols/2):0);
            for(int b=0;b<batch;b++) {
                kernel(out+size_t(b)*rows+64*t,data.p+offsets[t],x+b*cols,cols/2,f,dictionary.data());
            }
        }
#else
        const int step=prompt?prompt_lanes:lanes;
        #pragma omp for schedule(static)
        for (int t=0;t<rows/64;t++) {
            // Keep this weight tile resident across as many
            // microkernels as the batch needs, including a short last group.
            alignas(64) float tmp[prompt_lanes*64];
            for(int base=0;base<batch;base+=step) {
                int width=std::min(step,batch-base);
                const uint32_t *a=x+size_t(base)*(cols/2);
                if(width==1) run_tile(t,1,a,out+base*rows+64*t,prompt);
                else {
                    run_tile(t,width,a,tmp,prompt);
                    for(int b=0;b<width;b++)
                        std::memcpy(out+size_t(base+b)*rows+64*t,tmp+64*b,256);
                }
            }
        }
#endif
    }
};
} // namespace qw
