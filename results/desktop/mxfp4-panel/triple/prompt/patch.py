"""Install the tested three-row MXFP4 panel behind a separate prompt switch."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one anchor {before!r}")
    return text.replace(before, after)


def published(ext):
    expected = {
        "hpp": "b81c160666e60f7261ed044b747e091713abd4cd5b71baa28195c28fb65e285d",
        "inc": "e1370117270df86c8fb13f4d2e268cf6ed9fb9d600c33bdc3e180ee9c44ceb51",
    }
    rel = Path("results/desktop/mxfp4-panel/triple") / ("triple."+ext)
    for directory in (*Path(__file__).resolve().parents, Path.cwd()):
        if (directory / rel).is_file():
            content = (directory / rel).read_bytes()
            if sha256(content).hexdigest() != expected[ext]:
                raise ValueError("Unexpected published kernel "+str(rel))
            return content.decode()
    raise ValueError("Missing "+str(rel))


def cmake(text):
    anchor = '            "${CMAKE_CURRENT_SOURCE_DIR}/mxrows_512.inc")'
    return once(text, anchor, '''            "${CMAKE_CURRENT_SOURCE_DIR}/mxrows_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/mxtriple_512.inc")''')


def asm(text):
    anchor = '#include "mxrows_512.inc"\n'
    return once(text, anchor, anchor+'#include "mxtriple_512.inc"\n')


def rows(text):
    anchor = "int llmcpu_mx_strip(int64_t tokens);\n"
    return once(text, anchor, anchor+'''// The assigned count covers the whole expert strip. A successful
// product writes exactly the sixteen input vectors supplied to it.
bool llmcpu_mx_triple(int64_t width, size_t stride, int64_t rows, int64_t assigned);
bool llmcpu_mx_triple16(int64_t width, const char * weights, size_t stride, int64_t rows,
                        const struct llmcpu_row * vectors, int64_t assigned);
''')


def dispatch(text):
    anchor = '#include "mxrows_512.hpp"\n'
    text = once(text, anchor, anchor+'''#ifndef LLMCPU_TEST_AVX2_ONLY
#include "mxtriple_512.hpp"
#endif
''')
    anchor = 'extern "C" void llmcpu_pairs(ggml_type type, int64_t width, const char * weights, size_t stride,'
    return once(text, anchor, r'''extern "C" bool llmcpu_mx_triple(int64_t width, size_t stride, int64_t rows, int64_t assigned) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)stride; (void)rows; (void)assigned;
    return false;
#else
    static const bool enabled=[] {
        const char * flag=std::getenv("LLMCPU_MX_TRIPLE");
        return flag && !std::strcmp(flag,"1");
    }();
    return enabled && assigned>=32 && width==2880 && stride==1530 && (rows==64 || rows==128) &&
           llmcpu_use_pairs(GGML_TYPE_MXFP4,width,stride,rows,assigned);
#endif
}

extern "C" bool llmcpu_mx_triple16(int64_t width, const char * weights, size_t stride, int64_t rows,
                                   const llmcpu_row * vectors, int64_t assigned) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)weights; (void)stride; (void)rows; (void)vectors; (void)assigned;
    return false;
#else
    static_assert(triple::bytes(90,16)<=sizeof(row_panel));
    if (!llmcpu_mx_triple(width,stride,rows,assigned) ||
        !triple::product(90,weights,stride,rows,vectors,16,row_panel,sizeof(row_panel))) return false;
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        return flag && !std::strcmp(flag,"1") &&
               std::fprintf(stderr,"llmcpu MXFP4 triple AVX-512 VNNI\n")>0;
    }();
    (void)trace;
    return true;
#endif
}

''' + anchor)


def experts(text):
    anchor = '    for (int64_t first = ir1_start; first < ir1_end;) {'
    text = once(text, anchor, '''    // Decide once for all positions assigned to this expert and strip.
    // The last complete group can still share the same decoded weights.
    const bool triple = type == GGML_TYPE_MXFP4 && ir1_end-ir1_start >= 32 &&
                        !src0->extra && vec_dot_type == GGML_TYPE_Q8_0 && ne10 == ne00 &&
                        nb00 == 17 && dst->type == GGML_TYPE_F32 && nb0 == sizeof(float) &&
                        llmcpu_mx_triple(ne00, nb01, ir0_end-ir0_start, ir1_end-ir1_start);
''' + anchor)
    text = once(text, '        const int count = (int)MIN(regroup || ordered ? 32 : 8, ir1_end-first);',
                '''        const int group = triple ? 16 : (regroup || ordered ? 32 : 8);
        const int count = (int)MIN(group, ir1_end-first);''')
    anchor = '        if (src0->extra && (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0) &&'
    return once(text, anchor, '''        // A signed -128 in either panel declines the whole group before
        // writing. The ordinary loop below then handles both halves.
        if (triple && count == 16 &&
            llmcpu_mx_triple16(ne00, src0_cur+ir0_start*nb01, nb01, ir0_end-ir0_start,
                               vectors, ir1_end-ir1_start)) {
            first += count;
            continue;
        }
''' + anchor)


def tests(text):
    anchor = "static void check_mxrows() {"
    text = once(text, anchor, r'''static void check_mx_triple() {
    const char * flag=std::getenv("LLMCPU_MX_TRIPLE");
    const bool enabled=flag && !std::strcmp(flag,"1") &&
        llmcpu_use_pairs(GGML_TYPE_MXFP4,2880,1530,128,32);
    for (int rows : {16,32,64,96,128,192}) for (int assigned : {0,16,31,32,33,47,48,64,129}) {
        const bool active=enabled && (rows==64 || rows==128) && assigned>=32;
        if (llmcpu_mx_triple(2880,1530,rows,assigned)!=active ||
            llmcpu_mx_triple(2880,1531,rows,assigned) || llmcpu_mx_triple(2816,1530,rows,assigned)) std::exit(2);
    }
    if (!enabled) return;
    std::mt19937 gen(205);
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    for (int rows : {64,128}) {
        constexpr int blocks=90;
        std::vector<block_mxfp4> w(rows*blocks);
        std::vector<block_q8_0> x(16*blocks);
        for (auto & b : w) {
            b.e=uint8_t(116+gen()%16);
            for (auto & q : b.qs) q=uint8_t(gen());
        }
        for (auto & b : x) {
            b.d=uint16_t(0x1800+gen()%0x1000);
            for (auto & q : b.qs) q=int8_t(int(gen()%255)-127);
        }
        std::vector<float> ref((rows+1)*16,-19.f), out=ref;
        llmcpu_row vectors[16];
        const auto * weights=reinterpret_cast<const char *>(w.data());
        for (int j=0; j<16; ++j)
            vectors[j]={reinterpret_cast<const char *>(x.data()+j*blocks),out.data()+(15-j)*(rows+1)};
        for (bool exceptional : {false,true}) {
            if (exceptional) x.back().qs[31]=-128;
            std::fill(out.begin(),out.end(),-19.f);
            for (int j=0; j<16; ++j) for (int r=0; r<rows; ++r)
                dot(2880,ref.data()+(15-j)*(rows+1)+r,0,w.data()+r*blocks,0,vectors[j].input,0,1);
            if (llmcpu_mx_triple16(2880,weights,1530,rows,vectors,31)) std::exit(2);
            if (llmcpu_mx_triple16(2880,weights,1530,rows,vectors,32)==exceptional) std::exit(2);
            if (exceptional) {
                if (!std::all_of(out.begin(),out.end(),[](float f){return f==-19.f;})) std::exit(2);
                for (int j : {0,8}) llmcpu_pairs(GGML_TYPE_MXFP4,2880,weights,1530,rows,vectors+j,8);
            }
            compare("MXFP4 triple",blocks,ref,out);
        }
    }
    std::puts("MXFP4 triple matches 16 routed inputs at 64 and 128 rows, including signed fallback.");
}

''' + anchor)
    return once(text, anchor, anchor+"\n    check_mx_triple();")


def render(tree):
    pieces=[]
    edits={"src/desktop/"+name:fun for name,fun in (
        ("CMakeLists.txt",cmake), ("dispatch.cpp",dispatch), ("experts.inc",experts),
        ("kquants_vl.S",asm), ("mxtriple_512.hpp",None), ("mxtriple_512.inc",None), ("rows.h",rows))}
    edits["tests/mxrows.inc"]=tests
    for key, fun in sorted(edits.items()):
        f=tree/key
        old="a/"+key
        pieces.append("diff --git a/"+key+" b/"+key+"\n")
        if fun is None:
            if f.exists():
                raise ValueError("Existing file "+key)
            before=""
            after=published(f.suffix[1:])
            pieces.append("new file mode 100644\n")
            old="/dev/null"
        else:
            before=f.read_bytes().decode()
            after=fun(before)
        if before==after or not after.endswith("\n"):
            raise ValueError(key)
        pieces.extend(unified_diff(before.splitlines(True),after.splitlines(True),old,"b/"+key))
    return "".join(pieces).encode()


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("tree",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    body=render(args.tree)
    with args.out.open("xb") as output:
        output.write(body)
