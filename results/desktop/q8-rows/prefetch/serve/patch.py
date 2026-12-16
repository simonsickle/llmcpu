"""Enable the two selected dense Q8_0 loops and an unroll-only control."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text,before,after):
    if text.count(before)!=1:
        raise ValueError(f"Expected one anchor {before!r}")
    return text.replace(before,after)


def assembly(text):
    anchor=".macro rows_weights bits,addr,w,scale,pitch=64,bias=0"
    text=once(text,anchor,anchor+r""",ahead=0,hint=prefetcht0
    .if \ahead
        \hint [\addr+34*\ahead]
        \hint [\addr+r10+34*\ahead]
    .endif""")
    anchor=".macro rows_tile name,bits,count,rows,pitch=64"
    text=once(text,anchor,anchor+",repeat=1,distance=0,hint=prefetcht0")
    anchor=r".LR_body\@:"
    text=once(text,anchor,anchor+r"""
    // Only the experimental one-token loops repeat. Each pair of
    // 34-byte blocks issues at most one hint per weight stream.
    .set .LR_first\@,\repeat-1
    .rept \repeat""")
    for i,reg in enumerate(("r8","rax","rax","rax")):
        anchor=rf"rows_weights \bits,{reg},{i+16},{i+20}"
        if i<2:
            anchor+=rf",\pitch,{i+18}"
        extra="" if i<2 else ",64,0"
        text=once(text,anchor,anchor+extra+r",.LR_first\@*\distance,\hint")
    text=once(text,"    dec ecx\n    jne .LR_body\\@",r"""    dec ecx
    .if .LR_first\@
        je .LR_done\@
        .set .LR_first\@,0
    .endif
    .endr
    jne .LR_body\@
.LR_done\@:""")
    anchor=".purgem rows_weights"
    return once(text,anchor,"""rows_tile llmcpu_rows8_1_t0_8,8,1,8,64,2,8,prefetcht0
rows_tile llmcpu_rows8_1_t1_16,8,1,8,64,2,16,prefetcht1
rows_tile llmcpu_rows8_1_unroll,8,1,8,64,2
"""+anchor)


def header(text):
    text=once(text,"#include <cstdlib>","#include <cstdlib>\n#include <cstring>")
    anchor="#undef LLMCPU_ROWS"
    text=once(text,anchor,anchor+"""
llmcpu_rows_fn llmcpu_rows8_1_t0_8, llmcpu_rows8_1_t1_16, llmcpu_rows8_1_unroll;""")
    anchor="// A strip can have nonadjacent inputs and outputs."
    text=once(text,anchor,r"""static llmcpu_rows_fn * llmcpu_q8_prefetch() {
    static const auto kernel=[]() -> llmcpu_rows_fn * {
        const char * mode=std::getenv("LLMCPU_Q8_PREFETCH");
        if (!mode || std::getenv("LLMCPU_NO_PAIRS") || std::getenv("LLMCPU_NO_SGEMM")) return nullptr;
        if (!std::strcmp(mode,"t0_8")) return llmcpu_rows8_1_t0_8;
        if (!std::strcmp(mode,"t1_16")) return llmcpu_rows8_1_t1_16;
        if (!std::strcmp(mode,"unroll")) return llmcpu_rows8_1_unroll;
        return nullptr;
    }();
    return kernel;
}

"""+anchor)
    text=once(text,"bool compact5=false) {","bool compact5=false, bool dense_one=false) {")
    anchor="        const int64_t length = rows/step;"
    text=once(text,anchor,anchor+"""
        // Only a complete dense projection with one input qualifies.
        // The final call in each strip uses the ordinary x8 kernel.
        // At most 16 blocks ahead from the first of a pair fits in
        // the following row, including a full 64-byte window.
        const auto ahead = q8 && dense_one && count==1 && stride==size_t(blocks)*34 &&
                           (blocks==32 || blocks==64 || blocks==96) ? llmcpu_q8_prefetch() : nullptr;""")
    anchor="            kernel(blocks,values,weights+i*stride,scratch,length*stride);"
    text=once(text,anchor,"""            const auto run = ahead && i+1<length ? ahead : kernel;
            run(blocks,values,weights+i*stride,scratch,length*stride);""")
    anchor="        const auto single = q8 ? llmcpu_q8 : llmcpu_q5;"
    return once(text,anchor,r"""        if (ahead) {
            static const bool traced=[ahead] {
                const char * flag=std::getenv("LLMCPU_TRACE");
                const char * name=ahead==llmcpu_rows8_1_t0_8 ? "t0_8" :
                                  ahead==llmcpu_rows8_1_t1_16 ? "t1_16" : "unroll";
                return flag && !std::strcmp(flag,"1") &&
                    std::fprintf(stderr,"llmcpu Q8_0 prefetch %s AVX-512 VNNI\n",name)>0;
            }();
            (void)traced;
        }
"""+anchor)


def dispatch(text):
    anchor="    if (grouped && use_offsets && llmcpu_rows512(type, blocks, weights, stride, rows, vectors, count, packed)) {"
    return once(text,anchor,"""    if (grouped && use_offsets && llmcpu_rows512(type, blocks, weights, stride, rows, vectors, count, packed,
                                                  false, dense_one && width==int64_t(blocks)*32)) {""")


def tests(text):
    text=once(text,"{1,3,36,90,256,280", "{1,3,32,36,64,90,96,256,280")
    text=once(text,"        const int pitch = k+1, ldc = m+3;", """        // Exercise the three dense one-token widths, with and without
        // four scalar rows after the last full group of eight.
        const bool dense = k==32 || k==64 || k==96;
        if (dense && !q8) continue;
        const int pitch = dense ? k : k+1, ldc = m+3;""")
    anchor="        for (int count=1; count<=8; ++count) {"
    text=once(text,anchor,"        for (int count=1; count<=(dense ? 1 : 8); ++count) {")
    anchor="""                llmcpu_pairs(type, k*32, reinterpret_cast<const char *>(w.data()),
                             pitch*sizeof(Block), m, inputs, count);"""
    return once(text,anchor,"""                const auto weights = reinterpret_cast<const char *>(w.data());
                if (dense)
                    llmcpu_matrix_rows(type,k*32,weights,pitch*sizeof(Block),m,inputs,count,true);
                else
                    llmcpu_pairs(type,k*32,weights,pitch*sizeof(Block),m,inputs,count);""")


def render(tree):
    pieces=[]
    for key,fun in (("src/desktop/dispatch.cpp",dispatch),("src/desktop/rows_512.hpp",header),
                    ("src/desktop/rows_512.inc",assembly),("tests/rows_512.inc",tests)):
        before=(tree/key).read_bytes().decode()
        after=fun(before)
        if before==after or not after.endswith("\n"):
            raise ValueError(key)
        pieces.append("diff --git a/"+key+" b/"+key+"\n")
        pieces.extend(unified_diff(before.splitlines(True),after.splitlines(True),"a/"+key,"b/"+key))
    return "".join(pieces).encode()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("tree",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    body=render(args.tree)
    with args.out.open("xb") as output:
        output.write(body)
