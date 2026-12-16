"""Add AVX-512 singleton strips to the existing GGML dense Q6_K row schedule."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

HERE = Path(__file__).resolve().parent


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def kernel(text):
    anchor="end_kernel llmcpu_q6k_512,0\n"
    return once(text,anchor,anchor+"\n"+(HERE/"kernel.inc").read_text())


def cmake(text):
    anchor="    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot;]=])"
    return once(text,anchor,'''    // Operate on a single dense input in an existing GGML row ticket.
    // GGML owns the Q8_K conversion, ticket queue and final scale pass.
    if (type==GGML_TYPE_Q6_K && !params->use_ref && vec_dot_type==GGML_TYPE_Q8_K &&
        num_rows_per_vec_dot==1 && dst->type==GGML_TYPE_F32 && nb0==sizeof(float) &&
        !src0->extra && !src1->extra && ne00==ne10 && ne02==1 && ne03==1 &&
        ne11==1 && ne12==1 && ne13==1 && ir1_start==0 && ir1_end==1 &&
        nb01 && (size_t)ne01<=SIZE_MAX/nb01 &&
        llmcpu_q6_gemv(ne00,(const char *)src0->data+ir0_start*nb01,nb01,
                       wdata,(float *)dst->data+ir0_start,ir0_end-ir0_start)) return;

'''+anchor)


def rows(text):
    anchor="bool llmcpu_use_fold6(void);\n"
    return once(text,anchor,anchor+'''bool llmcpu_q6_gemv(int64_t width, const char * weights, size_t stride,
                     const void * input, float * out, int64_t rows);
''')


def dispatch(text):
    anchor='extern "C" void ggml_vec_dot_q6_K_q8_K('
    return once(text,anchor,r'''#ifndef LLMCPU_TEST_AVX2_ONLY
extern "C" void llmcpu_q6_gemv_512(int, float *, const void *, const void *, int, size_t);
#endif

extern "C" bool llmcpu_q6_gemv(int64_t width, const char * weights, size_t stride,
                                const void * input, float * out, int64_t rows) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)weights; (void)stride; (void)input; (void)out; (void)rows;
    return false;
#else
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_Q6_GEMV");
        const char * stock=std::getenv("LLMCPU_STOCK");
        return flag && !std::strcmp(flag,"1") && llmcpu_avx512() &&
               (!stock || std::strcmp(stock,"1")) && !std::getenv("LLMCPU_NO_SGEMM") &&
               !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_Q6_PAIR");
    }();
    if (!use || !weights || !input || !out || rows<4 || rows>INT32_MAX ||
        width<QK_K || width>INT32_MAX || width%QK_K ||
        stride<size_t(width/QK_K)*sizeof(block_q6_K) || size_t(rows)>SIZE_MAX/stride) return false;

    const int blocks=int(width/QK_K), full=int(rows)/4*4;
    llmcpu_q6_gemv_512(blocks,out,weights,input,full,stride);
    for (int i=full; i<rows; ++i)
        llmcpu_q6k_512(blocks,out+i,weights+size_t(i)*stride,input);
    static const bool trace=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q6_K dense strip AVX-512 VNNI\n");
    (void)trace;
    return true;
#endif
}

'''+anchor)


def tests(text):
    anchor='extern "C" bool llmcpu_use_bf16();\n'
    text=once(text,anchor,'''// Preserve GGML's signed sums, scale order and horizontal reduction.
static void check_q6_gemv() {
    const auto one=[](const char * name) {
        const char * value=std::getenv(name);
        return value && !std::strcmp(value,"1");
    };
    const bool enabled=one("LLMCPU_Q6_GEMV") && !one("LLMCPU_STOCK") && llmcpu_avx512() &&
                       !std::getenv("LLMCPU_NO_SGEMM") && !std::getenv("LLMCPU_NO_PAIRS") &&
                       !std::getenv("LLMCPU_NO_Q6_PAIR");
    std::mt19937 gen(134);
    const unsigned saved=_mm_getcsr();
    constexpr int rows=67;
    for (int k : {1,3,6,10,14,35,38,68}) {
        std::vector<block_q6_K> w((k+1)*rows);
        std::vector<block_q8_K> x(k);
        for (auto & b : w) {
            b.d=uint16_t((gen()&0x8000)|(gen()%0x3700));
            for (auto & v : b.ql) v=uint8_t(gen());
            for (auto & v : b.qh) v=uint8_t(gen());
            for (auto & v : b.scales) v=int8_t(gen());
        }
        for (auto & b : x) {
            b.d=float(int(gen()%4097)-2048)/3617.f;
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
        }
        std::memset(w[0].ql,255,sizeof(w[0].ql));
        std::memset(w[0].qh,255,sizeof(w[0].qh));
        for (auto & v : w[0].scales) v=-128;
        for (auto & v : x[0].qs) v=-128;
        for (auto & v : x[0].bsums) v=-32768;
        for (int i=0; i<k; ++i) w[k+1+i].d=0x8000;
        for (unsigned mode : {0u,0x2000u,0x4000u,0x6000u}) for (int pitch : {k,k+1}) {
            _mm_setcsr((saved&~0x6000u)|mode);
            for (int m : {1,2,3,4,5,6,7,16,63,64,67}) {
                const size_t stride=pitch*sizeof(block_q6_K);
                std::vector<float> ref(rows+2,-713.f),out=ref;
                auto run=[&](int64_t width,size_t step,int64_t count) {
                    return llmcpu_q6_gemv(width,reinterpret_cast<const char *>(w.data()),step,
                                           x.data(),out.data()+1,count);
                };
                if (run(k*256+1,stride,m) || run(k*256,k*sizeof(block_q6_K)-1,m) ||
                    run(k*256,SIZE_MAX,4) || run(k*256,stride,INT64_MAX)) std::exit(2);
                compare("Q6_K declined strip",k,ref,out);
                const bool active=enabled && m>=4;
                if (run(k*256,stride,m)!=active) std::exit(2);
                if (active) for (int i=0; i<m; ++i)
                    stock_q6k(k*256,ref.data()+i+1,0,w.data()+i*pitch,0,x.data(),0,1);
                compare("Q6_K dense strip",k,ref,out);
            }
        }
        _mm_setcsr(saved);
    }
}

'''+anchor)
    anchor='    if (argc == 2 && !std::strcmp(argv[1], "--fold6")) {'
    text=once(text,anchor,'''    if (argc == 2 && !std::strcmp(argv[1], "--q6-gemv")) {
        ggml_cpu_init();
        check_q6_gemv();
        std::puts("Q6_K dense strip controls and guarded rows match stock.");
        return 0;
    }
'''+anchor)
    text=once(text,"        check_q8k_quant();\n        check_avx2_q4();",
              "        check_q8k_quant();\n        check_q6_gemv();\n        check_avx2_q4();")
    return once(text,"    check_raw_q5();\n    check_q8k_quant();",
                "    check_raw_q5();\n    check_q6_gemv();\n    check_q8k_quant();")


def render(source):
    edits = {
        "src/desktop/CMakeLists.txt": cmake,
        "src/desktop/dispatch.cpp": dispatch,
        "src/desktop/kquants_vl.S": kernel,
        "src/desktop/rows.h": rows,
        "tests/kquants.cpp": tests,
    }
    parts=[]
    for path,edit in sorted(edits.items()):
        old=(source/path).read_bytes().decode()
        new=edit(old)
        if new==old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+path,"b/"+path))
    return "".join(parts).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    patch=render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
