"""Apply the screened split and T0 two-input Q4_K kernels to a desktop tree."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def screened(name,digest):
    relative=Path("results/desktop/avx512/q4-decode/two/streams")/name
    raw=next(p/relative for p in Path(__file__).resolve().parents if (p/relative).is_file()).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Changed kernel input "+name)
    return raw.decode()


def assembly(text):
    # The adjacent-row kernel supplied two constants in the screen.
    # Keep just those constants in the existing read-only data section.
    if ".Ldual_ab:" in text or not text.rstrip().endswith(r".fill 4,4,\i"+"\n    .endr"):
        raise ValueError("Unexpected Q4_K assembly layout")
    adjacent=screened("dual.inc","03facdb6bc927f95ea020ae995a06eab775c021e466c0dd267607e54e2cf2043")
    split=screened("split.inc","0a3d497de29171b5ec1d500394f93079226de94a156f2173050c06b33ec7efe5")
    constants=adjacent[adjacent.index(".p2align 6\n.Ldual_d:"):]
    body=split[split.index(".text\n.macro dual_row"):]
    body=once(body,r'''// A hint is anchored at one 64-byte payload inside the future block.
// For the protected test, read its final byte using an ordinary load.
.macro split_hint op,addr,delta
#ifdef LLMCPU_DUAL_TOUCH
    cmp BYTE PTR [\addr+\delta+63],0
#else
    \op [\addr+\delta]
#endif
.endm

.macro split_kernel name,distance=0,op=prefetcht0''',
              r'''.macro split_kernel name,distance=0''')
    for offset in (16,80):
        body=once(body,rf"split_hint \op,\ptr,144*\distance+{offset}",
                  rf"prefetcht0 [\ptr+144*\distance+{offset}]")
    body=once(body,"All four variants","Both variants")
    body=once(body,'''split_kernel llmcpu_q4dual_t0_2,2,prefetcht0
split_kernel llmcpu_q4dual_t1_4,4,prefetcht1
split_kernel llmcpu_q4dual_t1_6,6,prefetcht1
.purgem split_kernel
.purgem split_hint''',
              '''split_kernel llmcpu_q4dual_t0_2,2
.purgem split_kernel''')
    return text+"\n"+constants+'''
// Raw Q4_K, two complete Q8_K inputs in the standard pack2 panel.
// Process four streams of rows/4 consecutive rows. Their separation
// stays constant throughout a strip. Each score keeps eight product
// lanes and four minimum lanes in the same order as llmcpu_q4rows_2.
'''+body


def declarations(text):
    anchor="using llmcpu_q4rows_prepare_fn = void(int, void *, const llmcpu_row *);"
    return once(text,anchor,'''using llmcpu_q4dual_fn = void(int, float *, const void *, const void *, int, float *);
llmcpu_q4dual_fn llmcpu_q4dual_split;
llmcpu_q4dual_fn llmcpu_q4dual_t0_2;
'''+anchor)


def rows(text):
    anchor="bool llmcpu_use_pairs(enum ggml_type type,"
    return once(text,anchor,'''// A complete dense pair only. Declines before preparing the panel or writing scores.
bool llmcpu_q4_two(int64_t width, const char * weights, size_t stride, int64_t rows,
                   const struct llmcpu_row * vectors, int count);
'''+anchor)


def dispatch(text):
    anchor="void llmcpu_matrix_rows(ggml_type type, int64_t width, const char * weights, size_t stride,"
    return once(text,anchor,r'''extern "C" bool llmcpu_q4_two(int64_t width, const char * weights, size_t stride, int64_t rows,
                               const llmcpu_row * vectors, int count) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)weights; (void)stride; (void)rows; (void)vectors; (void)count;
    return false;
#else
    static llmcpu_q4dual_fn * const kernel=[]() -> llmcpu_q4dual_fn * {
        const char * mode=std::getenv("LLMCPU_Q4_TWO");
        if (!mode || !llmcpu_avx512() || std::getenv("LLMCPU_NO_SGEMM")) return nullptr;
        if (!std::strcmp(mode,"split")) return llmcpu_q4dual_split;
        if (!std::strcmp(mode,"t0_2")) return llmcpu_q4dual_t0_2;
        return nullptr;
    }();
    if (!kernel || count!=2 || rows<8 || rows>INT32_MAX || rows%4 ||
        !llmcpu_use_pairs(GGML_TYPE_Q4_K,width,stride,rows,count)) return false;
    const size_t blocks=size_t(width/QK_K);
    if (blocks>sizeof(row_panel)/704 || stride!=blocks*sizeof(block_q4_K)) return false;

    // Each strip reads four disjoint streams. The two output ranges
    // must be disjoint from one another and from all source ranges.
    struct Range {
        const void * p;
        size_t bytes;
        uintptr_t start() const { return reinterpret_cast<uintptr_t>(p); }
        bool valid() const { return p && start()<=UINTPTR_MAX-bytes; }
        bool overlaps(Range b) const {
            return start()<b.start()+b.bytes && b.start()<start()+bytes;
        }
    };
    const Range w{weights,size_t(rows)*stride}, descriptors{vectors,2*sizeof(*vectors)};
    if (!w.valid() || !descriptors.valid() || descriptors.start()%alignof(llmcpu_row)) return false;
    const size_t read=blocks*sizeof(block_q8_K), written=size_t(rows)*sizeof(float);
    const Range x{vectors[0].input,read}, y{vectors[1].input,read};
    const Range a{vectors[0].output,written}, b{vectors[1].output,written};
    if (!x.valid() || !y.valid() || !a.valid() || !b.valid() || a.overlaps(b)) return false;
    for (const auto out : {a,b}) {
        if (out.overlaps(w) || out.overlaps(x) || out.overlaps(y) || out.overlaps(descriptors)) return false;
    }

    llmcpu_q4rows_pack2(int(blocks),row_panel,vectors);
    kernel(int(blocks),vectors[0].output,weights,row_panel,int(rows),vectors[1].output);
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        if (!flag || std::strcmp(flag,"1")) return false;
        return std::fputs(kernel==llmcpu_q4dual_split ?
                "llmcpu Q4_K two split AVX-512 VNNI\n" :
                "llmcpu Q4_K two t0_2 AVX-512 VNNI\n",stderr)>=0;
    }();
    (void)trace;
    return true;
#endif
}

'''+anchor)


def matrix(text):
    anchor="    const bool q50 = type==GGML_TYPE_Q5_0 && n>=5 && !packed &&"
    text=once(text,anchor,'''    // Only a complete, contiguous two-input dense projection. A pair
    // left over from a wider prompt stays on the ordinary row path.
    const bool q4_two = n==2 && type==GGML_TYPE_Q4_K && !packed && !params->use_ref &&
                        a && b && c && lda==k && ldb==k && ldc==m && m<=INT32_MAX &&
                        params->nth>0 && params->ith>=0 && params->ith<params->nth;
'''+anchor)
    anchor="            llmcpu_matrix_rows(type, k*block, static_cast<const char *>(a) + row*stride,"
    return once(text,anchor,'''            if (q4_two && first==0 && count==2 &&
                llmcpu_q4_two(k*block,static_cast<const char *>(a)+row*stride,stride,rows,vectors,count))
                continue;
'''+anchor)


def tests(text):
    anchor="// Exercise the GGUF layout directly. The Q4_Kx8 CPU repacker has its"
    text=once(text,anchor,r'''// A complete two-input strip uses two independently guarded score
// ranges. Check rejection before any store, including the panel limit.
static void check_q4_two() {
    const char * mode=std::getenv("LLMCPU_Q4_TWO");
    const bool enabled=mode && (!std::strcmp(mode,"split") || !std::strcmp(mode,"t0_2")) &&
                       llmcpu_avx512() && !std::getenv("LLMCPU_NO_SGEMM") &&
                       llmcpu_use_pairs(GGML_TYPE_Q4_K,256,sizeof(block_q4_K),8,2);
    std::mt19937 gen(213);
    const unsigned saved=_mm_getcsr();
    constexpr int rows=68, pitch=rows+3;
    for (int k : {1,2,3,6,10,35,38,209,210}) {
        std::vector<block_q4_K> w(rows*k);
        std::vector<block_q8_K> x(2*k);
        for (auto & b : w) {
            const uint16_t scale[]={uint16_t(0x2400+gen()%2048),uint16_t(0x1800+gen()%2048)};
            std::memcpy(&b,scale,sizeof(scale));
            for (auto & v : b.scales) v=uint8_t(gen());
            for (auto & v : b.qs) v=uint8_t(gen());
        }
        for (auto & b : x) {
            b.d=float(int(gen()%2049)-1024)/512.f;
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
        }
        std::memset(w[0].qs,255,sizeof(w[0].qs));
        std::memset(w[0].scales,255,sizeof(w[0].scales));
        std::memset(x[0].qs,128,sizeof(x[0].qs));
        std::memset(x[k].qs,127,sizeof(x[k].qs));
        const auto * weights=reinterpret_cast<const char *>(w.data());
        const size_t stride=k*sizeof(block_q4_K);
        for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) for (int m : {8,12,rows}) {
            _mm_setcsr((saved&~0x6000u)|rounding);
            std::vector<float> ref(2*pitch,-17.f), out=ref;
            llmcpu_row v[2]={{reinterpret_cast<const char *>(x.data()),out.data()+1},
                              {reinterpret_cast<const char *>(x.data()+k),out.data()+pitch+1}};
            auto run=[&](int64_t width,size_t step,int64_t nr,int n) {
                return llmcpu_q4_two(width,weights,step,nr,v,n);
            };
            const int width=k*256;
            if (run(width+1,stride,m,2) || run(width,stride+1,m,2) || run(width,SIZE_MAX,m,2) ||
                run(width,stride,INT64_MAX,2) || run(width,stride,4,2) || run(width,stride,m-1,2) ||
                run(width,stride,m,1) || run(width,stride,m,3)) std::exit(2);
            auto * second=v[1].output;
            v[1].output=v[0].output+m-1;
            if (run(width,stride,m,2)) std::exit(2);
            v[1].output=second;
            compare("Q4_K two declined",k,ref,out);
            const bool use=enabled && k<=209;
            if (run(width,stride,m,2)!=use) std::exit(2);
            if (use) for (int j=0;j<2;++j) for (int i=0;i<m;++i)
                stock_q4raw(width,ref.data()+1+j*pitch+i,0,w.data()+i*k,0,v[j].input,0,1);
            compare("Q4_K two complete inputs",k,ref,out);
        }
        _mm_setcsr(saved);
    }
}

'''+anchor)
    anchor="    // Dense singletons exercise a different entry than experts or"
    return once(text,anchor,"    check_q4_two();\n\n"+anchor)


def render(tree):
    edits={
        "src/desktop/dispatch.cpp":dispatch,
        "src/desktop/matrix.cpp":matrix,
        "src/desktop/q4rows_512.hpp":declarations,
        "src/desktop/q4rows_512.inc":assembly,
        "src/desktop/rows.h":rows,
        "tests/q4raw.inc":tests,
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
