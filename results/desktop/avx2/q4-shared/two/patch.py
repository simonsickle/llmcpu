"""Generate the narrow multi-input Q4_K change against an unmodified source tree."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def assembly(text):
    if sha256(text.encode()).hexdigest()!="448aabd492a4168176dee219cc873cc337ede442fefa383bf8117f7920ea59b1":
        raise ValueError("Unexpected Q4_K and Q5_K base assembly")
    anchor="// Q4_K retains four minimum chains."
    text=once(text,anchor,r'''.macro q4d_header src,sc,tmp,mask
    // Decode the packed high bits, retaining scales before minima.
    vmovdqu xmm\src,[r8]
    vpshufd xmm\sc,xmm\src,0xa5
    vpshufd xmm\tmp,xmm\src,0xff
    vpsrlvd xmm\sc,xmm\sc,[rip+.Lq4d_top]
    vpsrlvd xmm\tmp,xmm\tmp,[rip+.Lq4d_low]
    vpand xmm\sc,xmm\sc,[rip+.Lq4d_mask]
    vpand xmm\tmp,xmm\tmp,xmm\mask
    vpor xmm\sc,xmm\sc,xmm\tmp
    vinserti128 ymm\sc,ymm\sc,xmm\sc,1
.endm

'''+anchor)
    text=once(text,r'''    // Decode the packed high bits, retaining scales before minima.
    vmovdqu xmm2,[r8]
    vpshufd xmm13,xmm2,0xa5
    vpshufd xmm3,xmm2,0xff
    vpsrlvd xmm13,xmm13,[rip+.Lq4d_top]
    vpsrlvd xmm3,xmm3,[rip+.Lq4d_low]
    vpand xmm13,xmm13,[rip+.Lq4d_mask]
    vpand xmm3,xmm3,xmm12
    vpor xmm13,xmm13,xmm3
    vinserti128 ymm13,ymm13,xmm13,1
''',"    q4d_header 2,13,3,12\n")
    anchor=".purgem q5d_bit\n\n"
    text=once(text,anchor,anchor+r'''// For two to four input columns, share the same decoded Q4_K header,
// nibbles and eight scales. Keep each column's eight product sums in
// a YMM, and each pair's four minimum sums in separate 128-bit halves.
// Larger groups use multiple tiles in the same worker buffer.
#ifndef LLMCPU_VL
// (blocks, codes, Q8_K activation, pair sums, tile width)
// One panel per superblock. Each token contributes 256 code bytes,
// 16 bytes of adjacent signed sums and four copies of its delta.
kernel llmcpu_q4m_prepare,1,0
    mov eax,r10d
    shl eax,4
    imul r10d,r10d,288
.p2align 5
.Lq4m_prep:
    .irp j,0,1,2,3,4,5,6,7
        vmovdqu ymm0,[r8+4+32*\j]
        vmovdqu [rdx+32*\j],ymm0
    .endr
    vmovdqu xmm4,[r8+260]
    vphaddw xmm4,xmm4,[r8+276]
    vbroadcastss xmm5,[r8]
    vmovdqu [r9],xmm4
    vmovups [r9+rax],xmm5
    add r8,292
    add rdx,r10
    add r9,r10
    dec ecx
    jne .Lq4m_prep
end_kernel llmcpu_q4m_prepare,0
#endif

// A four-product subgroup is at most 4*15*128 in magnitude. Multiply
// its two signed pair sums by the same six-bit scale in each dword.
.macro q4m_dot vnni,i,t,sum,first
    vpmaddubsw ymm15,ymm13,[r9+256*\t+32*(\i)]
    .if \first
        vpmaddwd ymm\sum,ymm15,ymm14
    .elseif \vnni
        {vex} vpdpwssd ymm\sum,ymm15,ymm14
    .else
        vpmaddwd ymm15,ymm15,ymm14
        vpaddd ymm\sum,ymm\sum,ymm15
    .endif
.endm
.macro q4m_scale vnni,n,i
    vpshufb ymm14,ymm11,[rip+.Lq4d_sel+32*(\i)]
    // A spare pair of accumulators shortens the two-column VNNI chain.
    .if \n == 2 && ((\i)&1)
        q4m_dot \vnni,\i,0,8,(\i)==1
        q4m_dot \vnni,\i,1,9,(\i)==1
    .else
        q4m_dot \vnni,\i,0,6,(\i)==0
        q4m_dot \vnni,\i,1,7,(\i)==0
        .if \n>=3
            q4m_dot \vnni,\i,2,8,(\i)==0
        .endif
        .if \n==4
            q4m_dot \vnni,\i,3,9,(\i)==0
        .endif
    .endif
.endm

// Products stay independent of the four signed minimum corrections.
// Keep D and Dmin in ymm14 and ymm12. Negate Q8.d before multiplying.
.macro q4m_update n,t,sum
    vbroadcastss ymm13,[r9+272*\n+16*\t]
    vcvtdq2ps ymm\sum,ymm\sum
    vmulps ymm13,ymm13,ymm14
    vfmadd231ps ymm\t,ymm13,ymm\sum
.endm
.macro q4m_mins n,p,acc,reg
    vpmaddwd \reg\()6,\reg\()11,[r9+256*\n+32*\p]
    vmovups \reg\()7,[r9+272*\n+32*\p]
    vxorps \reg\()7,\reg\()7,[rip+.Lq4m_neg]
    vmulps \reg\()7,\reg\()7,\reg\()12
    vcvtdq2ps \reg\()6,\reg\()6
    vfmadd231ps \reg\()\acc,\reg\()7,\reg\()6
.endm

// Fold each pair of product sums over lanes four apart. Together with
// the minima, add lanes two apart, then adjacent lanes, then the totals.
.macro q4m_reduce a,b,m,idx,both
    vperm2f128 ymm6,ymm\a,ymm\b,0x20
    vperm2f128 ymm7,ymm\a,ymm\b,0x31
    vaddps ymm6,ymm7,ymm6
    vshufps ymm7,ymm6,ymm\m,0x44
    vshufps ymm6,ymm6,ymm\m,0xee
    vaddps ymm7,ymm7,ymm6
    vpermilps ymm6,ymm7,0xb1
    vaddps ymm7,ymm7,ymm6
    vpermilps ymm6,ymm7,0x4e
    vaddps ymm7,ymm6,ymm7
    mov rcx,[rdx+16*\idx+8]
    vmovss [rcx+rax],xmm7
    .if \both
        vextractf128 xmm7,ymm7,1
        mov rcx,[rdx+16*\idx+24]
        vmovss [rcx+rax],xmm7
    .endif
.endm

// (blocks, vectors, weights, panel, rows, weight stride)
.macro q4m_strip name,vnni,n
    .if \vnni
        vnni_entry \name,2
    .else
        kernel \name,2
    .endif
    mov eax,ecx
    shl rax,32
    or r10,rax
    imul eax,ecx,144
    sub r11,rax
    xor eax,eax
    vmovdqa ymm10,[rip+.Lq4d_nib]
.Lq4m_row\@:
    .irp t,0,1,2,3
        .if \n>\t
            vxorps ymm\t,ymm\t,ymm\t
        .endif
    .endr
    vxorps ymm4,ymm4,ymm4
    .if \n>2
        vxorps ymm5,ymm5,ymm5
    .endif
.p2align 5
.Lq4m_block\@:
    q4d_header 12,11,13,10
    .irp i,0,1,2,3
        vmovdqu ymm12,[r8+16+32*\i]
        vpand ymm13,ymm12,ymm10
        q4m_scale \vnni,\n,(2*\i)
        vpsrld ymm13,ymm12,4
        vpand ymm13,ymm13,ymm10
        q4m_scale \vnni,\n,(2*\i+1)
    .endr
    .if \n==2
        vpaddd ymm6,ymm6,ymm8
        vpaddd ymm7,ymm7,ymm9
    .endif
    vpbroadcastd xmm12,[r8]
    vcvtph2ps ymm12,xmm12
    vmovsldup ymm14,ymm12
    vmovshdup ymm12,ymm12
    vpshufb ymm11,ymm11,[rip+.Lq4d_mins]
    q4m_update \n,0,6
    q4m_update \n,1,7
    .if \n>=3
        q4m_update \n,2,8
    .endif
    .if \n==4
        q4m_update \n,3,9
    .endif
    q4m_mins \n,0,4,ymm
    .if \n==3
        q4m_mins \n,1,5,xmm
    .elseif \n==4
        q4m_mins \n,1,5,ymm
    .endif
    add r8,144
    add r9,288*\n
    dec ecx
    jne .Lq4m_block\@
    q4m_reduce 0,1,4,0,1
    .if \n==3
        q4m_reduce 2,2,5,2,0
    .elseif \n==4
        q4m_reduce 2,3,5,2,1
    .endif
    dec r10
    test r10d,r10d
    jz .Lq4m_end\@
    mov rcx,r10
    shr rcx,32
    imul rcx,rcx,288*\n
    sub r9,rcx
    mov rcx,r10
    shr rcx,32
    add r8,r11
    add rax,4
    jmp .Lq4m_row\@
.Lq4m_end\@:
    .if \vnni
        finish \name
    .else
        end_kernel \name
    .endif
.endm

.irp n,2,3,4
#ifndef LLMCPU_VL
    q4m_strip llmcpu_q4m_avx2_\n,0,\n
#endif
#ifndef LLMCPU_TEST_AVX2_ONLY
    q4m_strip llmcpu_q4m_vnni_\n,1,\n
#endif
.endr
.purgem q4m_dot
.purgem q4m_scale
.purgem q4m_update
.purgem q4m_mins
.purgem q4m_reduce
.purgem q4m_strip
.purgem q4d_header

''')
    text=once(text,".Lq4d_mins: .byte 8,255,9,255,10,255,11,255,12,255,13,255,14,255,15,255",
              r'''.Lq4d_mins:
    .rept 2
        .byte 8,255,9,255,10,255,11,255,12,255,13,255,14,255,15,255
    .endr
.Lq4m_neg: .fill 8,4,0x80000000''')
    if sha256(text.encode()).hexdigest()!="efad3f189296de4cac1f2a35c48c162dd1b6d09fc55326f30d4737339b9cfce1":
        raise ValueError("Unexpected narrow Q4_K assembly")
    return text


def rows(text):
    anchor="void llmcpu_pairs(enum ggml_type type,"
    return once(text,anchor,'''// Consume the entire group of raw Q4_K rows or decline before writing any scores.
bool llmcpu_q4_batch(int64_t width, const char * weights, size_t stride, int64_t rows,
                     const struct llmcpu_row * vectors, int count);
'''+anchor)


def dispatch(text):
    anchor="q4raw_strip_fn llmcpu_q4raw_strip_avx2;\n"
    text=once(text,anchor,anchor+'''void llmcpu_q4m_prepare(int, void *, const void *, void *, int);
using q4m_fn = void(int, const llmcpu_row *, const void *, const void *, int, size_t);
q4m_fn llmcpu_q4m_avx2_2, llmcpu_q4m_avx2_3, llmcpu_q4m_avx2_4;
''')
    anchor="q4raw_strip_fn llmcpu_q4raw_strip_vnni;\n"
    text=once(text,anchor,anchor+'''q4m_fn llmcpu_q4m_vnni_2, llmcpu_q4m_vnni_3, llmcpu_q4m_vnni_4;
''')
    anchor="// Gate the three prompt paths independently when tuning a particular CPU."
    text=once(text,anchor,r'''extern "C" bool llmcpu_q4_batch(int64_t width, const char * weights, size_t stride, int64_t rows,
                                 const llmcpu_row * vectors, int count) {
    static const bool batch=[] {
        const char * mode=std::getenv("LLMCPU_Q4_RAW_BATCH");
        return mode && !std::strcmp(mode,"1") && !std::getenv("LLMCPU_NO_SGEMM") && !llmcpu_avx512();
    }();
    if (!batch || count<2 || count>8 || rows>INT32_MAX ||
        !llmcpu_use_pairs(GGML_TYPE_Q4_K,width,stride,rows,count)) return false;
    // llmcpu_use_pairs bounds rows*stride and requires complete Q4_K
    // blocks. Every prepared Q8_K block takes 256+16+16 bytes.
    const int blocks=int(width/QK_K);
    if (size_t(blocks)>sizeof(row_panel)/(2*288)) return false;
    static_assert(offsetof(llmcpu_row,output)==8);
    struct Range {
        const void * p;
        size_t bytes;
        uintptr_t start() const { return reinterpret_cast<uintptr_t>(p); }
        bool valid() const { return p && start()<=UINTPTR_MAX-bytes; }
        bool overlaps(Range b) const {
            return start()<b.start()+b.bytes && b.start()<start()+bytes;
        }
    };
    const Range w{weights,size_t(rows-1)*stride+size_t(blocks)*sizeof(block_q4_K)};
    const Range descriptors{vectors,size_t(count)*sizeof(*vectors)};
    if (!w.valid() || !descriptors.valid() || descriptors.start()%alignof(llmcpu_row)) return false;
    const size_t read=size_t(blocks)*sizeof(block_q8_K), written=size_t(rows)*sizeof(float);
    Range x[8], y[8];
    for (int j=0; j<count; ++j) {
        x[j]={vectors[j].input,read};
        y[j]={vectors[j].output,written};
        if (!x[j].valid() || !y[j].valid() || y[j].overlaps(w) || y[j].overlaps(descriptors))
            return false;
        // An input can be shared. Protect all later groups from
        // modifications even when outputs are in a different order.
        if (y[j].overlaps(x[j])) return false;
        for (int i=0; i<j; ++i)
            if (y[j].overlaps(y[i]) || y[j].overlaps(x[i]) || y[i].overlaps(x[j])) return false;
    }

    static q4m_fn * const avx2[]={llmcpu_q4m_avx2_2,llmcpu_q4m_avx2_3,llmcpu_q4m_avx2_4};
    auto kernels=avx2;
    auto strip=llmcpu_q4raw_strip_avx2;
#ifndef LLMCPU_TEST_AVX2_ONLY
    static q4m_fn * const vnni[]={llmcpu_q4m_vnni_2,llmcpu_q4m_vnni_3,llmcpu_q4m_vnni_4};
    if (llmcpu_vnni()) {
        kernels=vnni;
        strip=llmcpu_q4raw_strip_vnni;
    }
#endif
    // Balance the groups, e.g. five inputs become 3+2. A singleton
    // can remain only when two inputs fill the worker's panel.
    const int limit=std::min(4,int(sizeof(row_panel)/(288*blocks)));
    int first=0;
    for (int groups=(count+limit-1)/limit; first+1<count; --groups) {
        const int n=(count-first+groups-1)/groups;
        for (int j=0; j<n; ++j)
            llmcpu_q4m_prepare(blocks,row_panel+256*j,vectors[first+j].input,row_panel+256*n+16*j,n);
        kernels[n-2](blocks,vectors+first,weights,row_panel,int(rows),stride);
        first+=n;
    }
    if (first<count) {
        llmcpu_q4raw_prep_avx2(blocks,row_panel,vectors[first].input);
        strip(blocks,vectors[first].output,weights,row_panel,int(rows),stride);
    }
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        return flag && !std::strcmp(flag,"1") &&
               std::fprintf(stderr,"llmcpu Q4_K raw rows %s\n",llmcpu_vnni() ? "AVX-VNNI" : "AVX2")>0;
    }();
    (void)trace;
    return true;
}

'''+anchor)
    anchor="            auto strip=llmcpu_q4raw_strip_avx2;\n"
    return once(text,anchor,'''            if (count>=2 && llmcpu_q4_batch(width,weights,stride,rows,vectors,count)) return;
'''+anchor)


def tests(text):
    anchor="    // Panel capacity, splitting, scalar tails and pitches with padding."
    return once(text,anchor,r'''    if constexpr (!q5) {
        // Exercise all group widths, the boundaries between panel
        // capacities, and a padded final strip with a single input.
        const char * mode=std::getenv("LLMCPU_Q4_RAW_BATCH");
        const bool enabled=mode && !std::strcmp(mode,"1") && !llmcpu_avx512() &&
                           !std::getenv("LLMCPU_NO_SGEMM") && fast;
        const unsigned saved=_mm_getcsr();
        std::mt19937 sample(219);
        constexpr int rows=9, pitch=rows+2;
        for (int k : {1,4,35,128,129,170,171,256,257}) {
            const int width=k*256;
            const size_t stride=(k+1)*sizeof(Block);
            std::vector<Block> w((k+1)*rows);
            std::vector<block_q8_K> x(k*8);
            for (auto & b : w) {
                const uint16_t d[]={uint16_t(0x2400+sample()%2048),uint16_t(0x1800+sample()%2048)};
                std::memcpy(&b,d,sizeof(d));
                for (auto & v : b.scales) v=uint8_t(sample());
                for (auto & v : b.qs) v=uint8_t(sample());
            }
            const uint16_t zero[]={0x8000,0};
            for (int i=0; i<k; ++i) std::memcpy(&w[i],zero,sizeof(zero));
            std::memset(w[k+1].qs,255,sizeof(w[k+1].qs));
            std::memset(w[k+1].scales,255,sizeof(w[k+1].scales));
            for (auto & b : x) {
                b.d=float(int(sample()%2049)-1024)/512.f;
                for (auto & v : b.qs) v=int8_t(sample());
                for (auto & v : b.bsums) v=int16_t(sample());
            }
            for (int j=0; j<8; ++j) {
                auto & b=x[j*k];
                std::memset(b.qs,j%2 ? 127 : 128,sizeof(b.qs));
                std::fill_n(b.bsums,16,int16_t(j%2 ? 32767 : -32768));
            }
            x[2*k].d=-0.f;
            const auto * weights=reinterpret_cast<const char *>(w.data());
            for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) {
                _mm_setcsr((saved&~0x6000u)|rounding);
                std::vector<float> want(8*pitch,-17.f), out=want;
                llmcpu_row v[8];
                for (int j=0; j<8; ++j)
                    v[j]={reinterpret_cast<const char *>(x.data()+j*k),out.data()+(7-j)*pitch+1};
                auto run=[&](int64_t length,size_t step,int64_t m,int n) {
                    return llmcpu_q4_batch(length,weights,step,m,v,n);
                };
                if (run(width+1,stride,rows,2) || run(width,k*bytes-1,rows,2) ||
                    run(width,SIZE_MAX,rows,2) || run(width,stride,INT64_MAX,2) ||
                    run(width,stride,7,2) || run(width,stride,rows,1) ||
                    run(width,stride,rows,9)) std::exit(2);
                // A conflict with the very last input must decline
                // without emitting the scores for the earlier groups.
                const auto last=v[7];
                v[7].input=reinterpret_cast<const char *>(v[0].output+rows-1);
                if (run(width,stride,rows,8)) std::exit(2);
                v[7]=last;
                v[7].output=v[0].output+rows-1;
                if (run(width,stride,rows,8)) std::exit(2);
                v[7]=last;
                compare("Q4_K grouped decline",k,want,out);
                for (int n=2; n<=8; ++n) {
                    std::fill(out.begin(),out.end(),-17.f);
                    const bool use=enabled && k<=256;
                    if (run(width,stride,rows,n)!=use) std::exit(2);
                    if (use) for (int j=0; j<n; ++j) for (int i=0; i<rows; ++i)
                        reference(width,want.data()+(7-j)*pitch+1+i,0,w.data()+i*(k+1),0,v[j].input,0,1);
                    compare("Q4_K grouped narrow",k,want,out);
                }
            }
            _mm_setcsr(saved);
        }
    }
'''+anchor)


def markers(text):
    anchor='"llmcpu Q4_K raw GEMV AVX2",'
    return once(text,anchor,anchor+' "llmcpu Q4_K raw rows AVX2",')


def fallback(text):
    anchor="Q[45]_K raw (?:dot|GEMV) AVX2"
    return once(text,anchor,anchor+"|Q4_K raw rows AVX2")


def checks(text):
    anchor='                       "llmcpu Q4_K raw GEMV AVX2",'
    text=once(text,anchor,'                       "llmcpu Q4_K raw rows AVX2",\n'+anchor)
    anchor='                      ["llmcpu Q4_0 raw prompt AVX2-FMA extra"],'
    return once(text,anchor,'''                      ["llmcpu Q4_K raw rows AVX2 extra"], ["llmcpu Q5_K raw rows AVX2"],
'''+anchor)


def render(tree):
    edits={
        "scripts/bench_avx512.py":markers,
        "scripts/check_desktop_avx2.py":fallback,
        "src/desktop/dispatch.cpp":dispatch,
        "src/desktop/q4raw_256.inc":assembly,
        "src/desktop/rows.h":rows,
        "tests/q4raw.inc":tests,
        "tests/test_desktop.py":checks,
    }
    pieces=[]
    for key,fn in sorted(edits.items()):
        old=(tree/key).read_bytes().decode()
        new=fn(old)
        if old==new or not new.endswith("\n"):
            raise ValueError("Expected a change to "+key)
        pieces.append(f"diff --git a/{key} b/{key}\n")
        pieces.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+key,"b/"+key))
    return "".join(pieces).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    data=render(args.source)
    with args.out.open("xb") as f:
        f.write(data)
