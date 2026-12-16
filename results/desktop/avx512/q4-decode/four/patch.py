"""Generate the opt-in mapped Q4_K singleton kernel and its stock comparisons."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

HERE = Path(__file__).resolve().parent


def once(text, old, new, count=1):
    if text.count(old)!=count:
        raise ValueError(f"Expected {count} occurrence(s) of {old!r}")
    return text.replace(old,new)


def kernel(text):
    # Q5 minimums and the new Q4 singleton both need lane 0 of each 128 bits.
    text = once(text,".Lq5r_min_order",".Lq4r_first",2)
    tail = ".Lq4r_first:\n    .rept 4\n        .long 0,4,8,12\n    .endr\n"
    if not text.endswith(tail):
        raise ValueError("Unexpected row constants")
    return text+"\n"+(HERE/"kernel.inc").read_text()


def header(text):
    anchor = "void llmcpu_q4raw_prepared_512(int, float *, const void *, const void *);\n"
    return once(text,anchor,anchor+"void llmcpu_q4raw4_512(int, float *, const void *, const void *, int, size_t);\n")


def matrix(text):
    anchor = "    const bool q8_one = n==1 && type==GGML_TYPE_Q8_0 && !packed && k>=16 && k<=256 && lda==k;\n"
    text = once(text,anchor,anchor+'''    // Only the entire dense projection can qualify. A final column of
    // a larger prompt and the separate expert path both stay on x1.
    const bool q4_one = n==1 && type==GGML_TYPE_Q4_K && !packed && !params->use_ref && lda==k;
''')
    return once(text,"stride, rows, vectors, count, q8_one);","stride, rows, vectors, count, q8_one || q4_one);")


def rows(text):
    return once(text,"int count, bool q8_one);","int count, bool dense_one);")


def dispatch(text):
    text = once(text,"int count, bool q8_one) {","int count, bool dense_one) {")
    text = once(text,"if (q8_one)", "if (dense_one)")
    text = once(text,"if (q8_one && !llmcpu_avx512())", "if (dense_one && !llmcpu_avx512())")
    old = '''                for (int j=0; j<count; ++j) {
                    llmcpu_q4raw_prep_512(blocks,row_panel,vectors[j].input);
                    for (int64_t i=0; i<rows; ++i)
                        llmcpu_q4raw_prepared_512(blocks,vectors[j].output+i,weights+i*stride,row_panel);
                }'''
    new = r'''                static const bool four=[] {
                    const char * flag=std::getenv("LLMCPU_Q4_GEMV4");
                    return flag && !std::strcmp(flag,"1") && !std::getenv("LLMCPU_NO_PAIRS") &&
                           !std::getenv("LLMCPU_NO_SGEMM");
                }();
                // The new product reads four disjoint streams of ordinary
                // Q4_K rows. Use the same activation for any x1 suffix.
                const bool split=four && dense_one && count==1 && rows<=INT32_MAX &&
                                 stride==size_t(blocks)*sizeof(block_q4_K) && size_t(rows)<=SIZE_MAX/stride;
                for (int j=0; j<count; ++j) {
                    llmcpu_q4raw_prep_512(blocks,row_panel,vectors[j].input);
                    int64_t i=0;
                    if (split) {
                        i=rows/4*4;
                        llmcpu_q4raw4_512(blocks,vectors[j].output,weights,row_panel,int(i),stride);
                        static const bool wide=std::getenv("LLMCPU_TRACE") &&
                            std::fprintf(stderr,"llmcpu Q4_K dense x4 AVX-512 VNNI\n");
                        (void)wide;
                    }
                    for (; i<rows; ++i)
                        llmcpu_q4raw_prepared_512(blocks,vectors[j].output+i,weights+i*stride,row_panel);
                }'''
    return once(text,old,new)


def tests(text):
    anchor = "    check_raw_q45<GGML_TYPE_Q4_K,block_q4_K>(stock_q4raw);\n"
    return once(text,anchor,anchor+'''
    // Dense singletons exercise a different entry than experts or
    // prompt tails. Compare every bit, including both output guards.
    if (!llmcpu_use_pairs(GGML_TYPE_Q4_K,256,sizeof(block_q4_K),8,1)) return;
    const unsigned saved=_mm_getcsr();
    std::mt19937 gen(131);
    constexpr int rows=11;
    for (int blocks : {1,2,4,6,10,35,38,64,512,513}) {
        std::vector<block_q4_K> w(rows*(blocks+1));
        std::vector<block_q8_K> x(blocks);
        for (auto & b : w) {
            const uint16_t d[]={uint16_t(0x2400+gen()%2048),uint16_t(0x1800+gen()%2048)};
            std::memcpy(&b,d,sizeof(d));
            for (auto & v : b.scales) v=uint8_t(gen());
            for (auto & v : b.qs) v=uint8_t(gen());
        }
        const uint16_t zero[]={0x8000,0};
        for (int i=0; i<blocks; ++i) std::memcpy(&w[i],zero,sizeof(zero));
        std::memset(w[blocks].scales,255,sizeof(w[0].scales));
        std::memset(w[blocks].qs,255,sizeof(w[0].qs));
        for (auto & b : x) {
            b.d=float(int(gen()%2049)-1024)/512.f;
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
        }
        std::memset(x[0].qs,128,sizeof(x[0].qs));
        x[0].bsums[0]=x[0].bsums[1]=32767;
        x[0].bsums[2]=x[0].bsums[3]=-32768;
        for (unsigned mode : {0u,0x2000u,0x4000u,0x6000u}) for (int pitch : {blocks,blocks+1}) {
            _mm_setcsr((saved&~0x6000u)|mode);
            for (int m=8; m<=rows; ++m) {
                std::vector<float> expected(rows+2,-7.f), out=expected;
                for (int r=0; r<m; ++r)
                    stock_q4raw(blocks*256,expected.data()+1+r,0,w.data()+r*pitch,0,x.data(),0,1);
                llmcpu_row v{reinterpret_cast<const char *>(x.data()),out.data()+1};
                llmcpu_matrix_rows(GGML_TYPE_Q4_K,blocks*256,reinterpret_cast<const char *>(w.data()),
                                   pitch*sizeof(block_q4_K),m,&v,1,true);
                compare("Q4_K dense singleton",blocks,expected,out);
            }
        }
        _mm_setcsr(saved);
    }
''')


def render(source):
    edits = {
        "src/desktop/dispatch.cpp": dispatch,
        "src/desktop/matrix.cpp": matrix,
        "src/desktop/q4rows_512.hpp": header,
        "src/desktop/q4rows_512.inc": kernel,
        "src/desktop/rows.h": rows,
        "tests/q4raw.inc": tests,
    }
    parts = []
    for path, edit in sorted(edits.items()):
        old = (source / path).read_bytes().decode()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+path,"b/"+path))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    patch = render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
