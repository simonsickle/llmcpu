"""Integrate the screened four-input AVX-512 kernel into a desktop tree."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def section(text,first,stop):
    begin=text.index(first)
    return text[begin:text.index(stop,begin)]


def assembly(text):
    # The two-input kernels already supplied both permutation constants.
    if (text.count(".Ldual_d:")!=1 or text.count(".Ldual_ab:")!=1 or
        not text.endswith(".purgem dual_row\n")):
        raise ValueError("Unexpected Q4_K assembly layout")
    relative=Path("results/desktop/avx512/q4-decode/four-inputs/quad.inc")
    data=next(p/relative for p in Path(__file__).resolve().parents if (p/relative).is_file()).read_bytes()
    if sha256(data).hexdigest()!="a18f5edac91b6580094fd9d570ff4944d27cfec74cb74b7e01a1ab40017e5ed3":
        raise ValueError("Changed four-input kernel")
    return text+"\n"+data.decode()


def declarations(text):
    anchor="llmcpu_q4dual_fn llmcpu_q4dual_t0_2;\n"
    return once(text,anchor,anchor+'''void llmcpu_q4quad_split(int, const llmcpu_row *, const void *, const void *, int);
''')


def rows(text):
    anchor="bool llmcpu_use_pairs(enum ggml_type type,"
    return once(text,anchor,'''// Check the four-input selector once per dense matrix. The strip
// entry also checks raw row eligibility and all source and score spans.
bool llmcpu_q4_four_enabled(void);
bool llmcpu_q4_four(int64_t width, const char * weights, size_t stride, int64_t rows,
                    const struct llmcpu_row * vectors, int count);
'''+anchor)


def dispatch(text):
    # Reuse the existing checked spans, including padded weight rows
    # on the narrow path. Specialize the array bounds for fixed groups.
    batch=section(text,'extern "C" bool llmcpu_q4_batch(',
                  '    static_assert(offsetof(llmcpu_row,output)==8);')
    text=once(text,batch,'''// llmcpu_use_pairs checks the block width and bounds rows*stride.
// Validate every range before packing any input or writing any score.
template<int Capacity>
static bool q4_buffers(int blocks, const char * weights, size_t stride, int64_t rows,
                       const llmcpu_row * vectors, int count) {
    if (count<2 || count>Capacity) return false;
''')
    text=once(text,"    Range x[8], y[8];","    Range x[Capacity], y[Capacity];")
    anchor="\n    static q4m_fn * const avx2[]="
    text=once(text,anchor,'''    return true;
}

'''+batch+'''    if (!q4_buffers<8>(blocks,weights,stride,rows,vectors,count)) return false;
'''+anchor)
    anchor='extern "C" bool llmcpu_q4_two('
    text=once(text,anchor,'''// Each stream owns rows/4 consecutive, unpadded GGUF rows. The
// packer stores 256 bytes per input and three shared cache lines per
// block, so a complete pair or quartet must fit before the first store.
template<int N>
static bool q4_split_ok(int64_t width, const char * weights, size_t stride, int64_t rows,
                        const llmcpu_row * vectors, int count) {
    static_assert(N==2 || N==4);
    if (count!=N || rows<8 || rows>INT32_MAX || rows%4 ||
        !llmcpu_use_pairs(GGML_TYPE_Q4_K,width,stride,rows,count)) return false;
    const int blocks=int(width/QK_K);
    return size_t(blocks)<=sizeof(row_panel)/(N*256+192) && stride==size_t(blocks)*sizeof(block_q4_K) &&
           q4_buffers<N>(blocks,weights,stride,rows,vectors,N);
}

'''+anchor)
    checks=section(text,'    if (!kernel || count!=2 || rows<8 || rows>INT32_MAX || rows%4 ||',
                   '    llmcpu_q4rows_pack2(')
    text=once(text,checks,'''    if (!kernel || !q4_split_ok<2>(width,weights,stride,rows,vectors,count)) return false;
    const size_t blocks=size_t(width/QK_K);
''')
    anchor="void llmcpu_matrix_rows(ggml_type type, int64_t width, const char * weights, size_t stride,"
    return once(text,anchor,r'''extern "C" bool llmcpu_q4_four_enabled() {
#ifdef LLMCPU_TEST_AVX2_ONLY
    return false;
#else
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_Q4_FOUR");
        return flag && !std::strcmp(flag,"1") && !std::getenv("LLMCPU_NO_SGEMM") && llmcpu_avx512();
    }();
    return use;
#endif
}

extern "C" bool llmcpu_q4_four(int64_t width, const char * weights, size_t stride, int64_t rows,
                                const llmcpu_row * vectors, int count) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)weights; (void)stride; (void)rows; (void)vectors; (void)count;
    return false;
#else
    if (!llmcpu_q4_four_enabled() || !q4_split_ok<4>(width,weights,stride,rows,vectors,count)) return false;
    const int blocks=int(width/QK_K);
    llmcpu_q4rows_pack4(blocks,row_panel,vectors);
    llmcpu_q4quad_split(blocks,vectors,weights,row_panel,int(rows));
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        return flag && !std::strcmp(flag,"1") &&
               std::fputs("llmcpu Q4_K four split AVX-512 VNNI\n",stderr)>=0;
    }();
    (void)trace;
    return true;
#endif
}

'''+anchor)


def matrix(text):
    text=once(text,'''    // Only a complete, contiguous two-input dense projection. A pair
    // left over from a wider prompt stays on the ordinary row path.
    const bool q4_two = n==2 && type==GGML_TYPE_Q4_K && !packed && !params->use_ref &&
                        a && b && c && lda==k && ldb==k && ldc==m && m<=INT32_MAX &&
                        params->nth>0 && params->ith>=0 && params->ith<params->nth;''',
              '''    // Only complete, contiguous dense projections. A pair or quartet
    // left over from a wider prompt stays on the ordinary row path.
    const bool q4_split = (n==2 || n==4) && type==GGML_TYPE_Q4_K && !packed && !params->use_ref &&
                          a && b && c && lda==k && ldb==k && ldc==m && m<=INT32_MAX &&
                          params->nth>0 && params->ith>=0 && params->ith<params->nth &&
                          (n==2 || llmcpu_q4_four_enabled());''')
    return once(text,'''            if (q4_two && first==0 && count==2 &&
                llmcpu_q4_two(k*block,static_cast<const char *>(a)+row*stride,stride,rows,vectors,count))
                continue;''',
                '''            if (q4_split && first==0 && count==n) {
                const char * w=static_cast<const char *>(a)+row*stride;
                if (count==2 ? llmcpu_q4_two(k*block,w,stride,rows,vectors,count) :
                               llmcpu_q4_four(k*block,w,stride,rows,vectors,count)) continue;
            }''')


def tests(text):
    old=section(text,"// A complete two-input strip uses two independently guarded score",
                "// Exercise the GGUF layout directly.")
    fill=section(old,"        for (auto & b : w) {","        const auto * weights=")
    text=once(text,old,'''// Check complete strips, independent output guards and the last
// panel that fits. Every failed call must leave all scores untouched.
template<int N>
static void check_q4_split() {
    constexpr bool four=N==4;
    constexpr int limit=four ? 121 : 209;
    const char * mode=std::getenv(four ? "LLMCPU_Q4_FOUR" : "LLMCPU_Q4_TWO");
    const bool selected=mode && (four ? !std::strcmp(mode,"1") :
                                  !std::strcmp(mode,"split") || !std::strcmp(mode,"t0_2"));
    const bool enabled=selected && llmcpu_avx512() && !std::getenv("LLMCPU_NO_SGEMM") &&
                       llmcpu_use_pairs(GGML_TYPE_Q4_K,256,sizeof(block_q4_K),8,N);
    std::mt19937 gen(four ? 233 : 213);
    const unsigned saved=_mm_getcsr();
    constexpr int rows=68, pitch=rows+3;
    for (int k : {1,2,3,6,10,35,38,limit,limit+1}) {
        std::vector<block_q4_K> w(rows*k);
        std::vector<block_q8_K> x(N*k);
'''+fill+'''        if constexpr (four) {
            x[2*k].d=-0.f;
            std::fill_n(x[3*k].bsums,16,int16_t(-32768));
        }
        const auto * weights=reinterpret_cast<const char *>(w.data());
        const size_t stride=k*sizeof(block_q4_K);
        for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) for (int m : {8,12,rows}) {
            _mm_setcsr((saved&~0x6000u)|rounding);
            std::vector<float> ref(N*pitch,-17.f), out=ref;
            llmcpu_row v[N];
            for (int j=0; j<N; ++j)
                v[j]={reinterpret_cast<const char *>(x.data()+j*k),out.data()+(N-1-j)*pitch+1};
            const int width=k*256;
            auto run=[&](int64_t length,size_t step,int64_t nr,int n) {
                return four ? llmcpu_q4_four(length,weights,step,nr,v,n) :
                              llmcpu_q4_two(length,weights,step,nr,v,n);
            };
            if (run(0,stride,m,N) || run(width+1,stride,m,N) || run(width,stride+1,m,N) ||
                run(width,SIZE_MAX,m,N) || run(width,stride,INT64_MAX,N) || run(width,stride,4,N) ||
                run(width,stride,m-1,N) || run(width,stride,m,N-1) || run(width,stride,m,N+1)) std::exit(2);
            // Even a one-float overlap at the end of the first output
            // must be detected before the kernel sees the last input.
            const auto last=v[N-1];
            v[N-1].input=reinterpret_cast<const char *>(v[0].output+m-1);
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1]=last;
            v[N-1].output=v[0].output+m-1;
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1].output=reinterpret_cast<float *>(v);
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1].output=reinterpret_cast<float *>(w.data());
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1].output=reinterpret_cast<float *>(UINTPTR_MAX-3);
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1]=last;
            compare(four ? "Q4_K four declined" : "Q4_K two declined",k,ref,out);
            const bool use=enabled && k<=limit;
            if (run(width,stride,m,N)!=use) std::exit(2);
            if (use) for (int j=0;j<N;++j) for (int i=0;i<m;++i)
                stock_q4raw(width,ref.data()+1+(N-1-j)*pitch+i,0,w.data()+i*k,0,v[j].input,0,1);
            compare(four ? "Q4_K four complete inputs" : "Q4_K two complete inputs",k,ref,out);
        }
        _mm_setcsr(saved);
    }
}

''')
    return once(text,"    check_q4_two();","    check_q4_split<2>();\n    check_q4_split<4>();")


def render(tree):
    edits={
        "src/desktop/dispatch.cpp":dispatch,
        "src/desktop/matrix.cpp":matrix,
        "src/desktop/q4rows_512.hpp":declarations,
        "src/desktop/q4rows_512.inc":assembly,
        "src/desktop/rows.h":rows,
        "tests/q4raw.inc":tests,
    }
    parts=[]
    for name,edit in sorted(edits.items()):
        old=(tree/name).read_bytes().decode()
        new=edit(old)
        if old==new or not new.endswith("\n"):
            raise ValueError("Expected a change to "+name)
        parts.append(f"diff --git a/{name} b/{name}\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+name,"b/"+name))
    return "".join(parts).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    data=render(args.source)
    with args.output.open("xb") as out:
        out.write(data)
