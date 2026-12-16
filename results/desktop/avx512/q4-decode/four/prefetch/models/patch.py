"""Generate the two bounded software prefetch loops for mapped Q4_K decoding."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Expected {count} occurrence(s) of {old!r}")
    return text.replace(old,new)


def kernel(text):
    text=once(text,"kernel llmcpu_q4raw4_512,2,1\n",r'''.macro q4f_kernel name,distance=0,hint=prefetcht0
kernel \name,2,1
    .if \distance
        // Each stream advances by one block at a time. Look ahead
        // at most one row, and only if another row remains in it.
        xor eax,eax
        cmp ecx,\distance
        jb .Lq4f_mask\@
        mov eax,-8
.Lq4f_mask\@:
        kmovd k3,eax
    .endif
''')
    for label in (".Lq4f_group",".Lq4f_k"):
        text=once(text,label,label+r"\@",2)
    anchor=r".Lq4f_k\@:"+"\n"
    text=once(text,anchor,anchor+r'''    .if \distance
        // k1 counts remaining rows in multiples of four. Its upper
        // 29 bits are all zero for the last four-row group.
        ktestd k1,k3
        jz .Lq4f_skip\@
        .irp ptr,r8,r8+r11,r10,r10+r11
            \hint [\ptr+144*\distance+16]
            \hint [\ptr+144*\distance+80]
        .endr
.Lq4f_skip\@:
    .endif
''')
    return once(text,"end_kernel llmcpu_q4raw4_512,1\n",r'''end_kernel \name,1
.endm
q4f_kernel llmcpu_q4raw4_512
q4f_kernel llmcpu_q4raw4_prefetch_t0_2,2,prefetcht0
q4f_kernel llmcpu_q4raw4_prefetch_t1_6,6,prefetcht1
.purgem q4f_kernel
''')


def header(text):
    anchor="void llmcpu_q4raw4_512(int, float *, const void *, const void *, int, size_t);\n"
    return once(text,anchor,anchor+'''decltype(llmcpu_q4raw4_512) llmcpu_q4raw4_prefetch_t0_2;
decltype(llmcpu_q4raw4_512) llmcpu_q4raw4_prefetch_t1_6;
''')


def dispatch(text):
    anchor=r'''                        llmcpu_q4raw4_512(blocks,vectors[j].output,weights,row_panel,int(i),stride);
                        static const bool wide=std::getenv("LLMCPU_TRACE") &&
                            std::fprintf(stderr,"llmcpu Q4_K dense x4 AVX-512 VNNI\n");
                        (void)wide;'''
    return once(text,anchor,r'''                        static const int ahead=[] {
                            const char * flag=std::getenv("LLMCPU_Q4_PREFETCH");
                            if (flag && !std::strcmp(flag,"t0_2")) return 2;
                            if (flag && !std::strcmp(flag,"t1_6")) return 6;
                            return 0;
                        }();
                        const int distance=blocks>=ahead ? ahead : 0;
                        if (distance==2)
                            llmcpu_q4raw4_prefetch_t0_2(blocks,vectors[j].output,weights,row_panel,int(i),stride);
                        else if (distance==6)
                            llmcpu_q4raw4_prefetch_t1_6(blocks,vectors[j].output,weights,row_panel,int(i),stride);
                        else
                            llmcpu_q4raw4_512(blocks,vectors[j].output,weights,row_panel,int(i),stride);
                        static const bool wide=std::getenv("LLMCPU_TRACE") &&
                            std::fprintf(stderr,"llmcpu Q4_K dense x4 AVX-512 VNNI\n");
                        (void)wide;
                        if (distance) {
                            static const bool hinted=std::getenv("LLMCPU_TRACE") &&
                                std::fputs(ahead==2 ? "llmcpu Q4_K prefetch t0_2 AVX-512 VNNI\n" :
                                                     "llmcpu Q4_K prefetch t1_6 AVX-512 VNNI\n",stderr)>=0;
                            (void)hinted;
                        }''')


def tests(text):
    text=once(text,"#include <xmmintrin.h>\n",'#include <xmmintrin.h>\n#include "q4rows_512.hpp"\n')
    text=once(text,'''    constexpr int rows=11;
    for (int blocks : {1,2,4,6,10,35,38,64,512,513}) {''','''    constexpr int rows=19;
    for (int blocks : {1,2,3,4,5,6,7,10,35,38,64,512,513}) {''')
    text=once(text,"            for (int m=8; m<=rows; ++m) {",
              "            for (int m : {8,9,10,11,16,rows}) {")
    anchor='                compare("Q4_K dense singleton",blocks,expected,out);\n'
    return once(text,anchor,anchor+'''#ifndef LLMCPU_TEST_AVX2_ONLY
                // Exercise the two hint distances directly, including
                // widths below each threshold and a single group with
                // no legal lookahead. The prepared input is unaligned.
                if (pitch==blocks && m==16 && llmcpu_avx512()) {
                    std::vector<unsigned char> panel(1+288*blocks);
                    llmcpu_q4raw_prep_512(blocks,panel.data()+1,x.data());
                    for (auto fn : {llmcpu_q4raw4_prefetch_t0_2,llmcpu_q4raw4_prefetch_t1_6}) {
                        for (int count : {4,8,16}) {
                            auto ref=expected;
                            std::fill(ref.begin()+1+count,ref.end(),-7.f);
                            std::fill(out.begin(),out.end(),-7.f);
                            fn(blocks,out.data()+1,w.data(),panel.data()+1,count,pitch*sizeof(block_q4_K));
                            compare("Q4_K prefetch",blocks,ref,out);
                        }
                    }
                }
#endif
''')


def render(source):
    edits={
        "src/desktop/dispatch.cpp":dispatch,
        "src/desktop/q4rows_512.hpp":header,
        "src/desktop/q4rows_512.inc":kernel,
        "tests/q4raw.inc":tests,
    }
    parts=[]
    for name,edit in sorted(edits.items()):
        old=(source/name).read_bytes().decode()
        new=edit(old)
        if new==old or not new.endswith("\n"):
            raise ValueError(name)
        parts.append(f"diff --git a/{name} b/{name}\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+name,"b/"+name))
    return "".join(parts).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    delta=render(args.source)
    with args.output.open("xb") as out:
        out.write(delta)
