"""Emit a private Windows softmax experiment over the five-entry maximum candidate."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(body,old,new):
    if body.count(old)!=1:
        raise ValueError("Expected one occurrence of "+repr(old))
    return body.replace(old,new)


def cmake(body):
    return once(body,'list(APPEND attn_deps "${leaf}_max.inc")',
                'list(APPEND attn_deps "${leaf}_max.inc" "${leaf}_softmax.inc")')


def header(body):
    body=once(body,"No C++ object or vector","No object by value or vector")
    body=once(body,'extern "C" {','''// Plain data supplied by the baseline caller. Keep both the permutation
// and the polynomial out of the Windows leaf's constant pool.
struct llmcpu_fa512_exp_data {
    int32_t order[16];
    float shift, log2e, ln2_lo, ln2_hi, p5, p4, p3, p2, p1;
    int32_t one;
    float bound;
    int32_t magnitude;
};
static_assert(offsetof(llmcpu_fa512_exp_data,shift)==64 && sizeof(llmcpu_fa512_exp_data)==112);

// See fa512_softmax.inc for the original b13171 algorithm and MIT license.
alignas(64) inline constexpr llmcpu_fa512_exp_data llmcpu_fa512_terms={
    {0,4,8,12,2,6,10,14,0,0,0,0,0,0,0,0},
    0x1.8p23f,0x1.715476p+0f,0x1.7f7d1cp-20f,0x1.62e4p-1f,
    0x1.0e4020p-7f,0x1.573e2ep-5f,0x1.555e66p-3f,0x1.fffdb6p-2f,0x1.ffffecp-1f,
    0x3f800000,86.f,0x7fffffff,
};

extern "C" {''')
    line="LLMCPU_FA512_ABI uint64_t llmcpu_fa512_maxima(float * dst, const float * src, int rows, int magnitude);"
    return once(body,line,line+'''
// Pass the raw FP32 maximum and &llmcpu_fa512_terms. Returns 1 after
// writing 64 exponentials and the FP64 sum, or 0 with no stores.
LLMCPU_FA512_ABI int llmcpu_fa512_softmax(float * row, uint32_t maximum_bits, double * sum,
                                        const llmcpu_fa512_exp_data * terms);''')


def external(body):
    return once(body,'''#undef LLMCPU_FA_TARGET

#define LLMCPU_FA_MAX_EXPORT''','''#define LLMCPU_FA_SOFTMAX_EXPORT 1
#include "fa512_softmax.inc"
#undef LLMCPU_FA_SOFTMAX_EXPORT
#undef LLMCPU_FA_TARGET

#define LLMCPU_FA_MAX_EXPORT''')


def operator(body):
    return once(body,'''bool softmax_enabled() { return false; }
ggml_float softmax(float *, float) { GGML_ABORT("Unavailable attention kernel"); }

template<int K, int N>
inline void gemm''','''#include "fa512_softmax.inc"

template<int K, int N>
inline void gemm''')


def softmax(body):
    body=once(body,"bool softmax_enabled() {","""#if !defined(LLMCPU_FA_SOFTMAX_EXPORT)
bool softmax_enabled() {""")
    body=once(body,"// Only the bounded branch",'''#endif

#if defined(LLMCPU_FA512_EXTERNAL)
ggml_float softmax(float * row, float maximum) {
    uint32_t bits;
    std::memcpy(&bits,&maximum,sizeof bits);
    double sum;
    if (!llmcpu_fa512_softmax(row,bits,&sum,&llmcpu_fa512_terms))
        return ggml_vec_soft_max_f32(64,row,row,maximum);
#else
// Only the bounded branch''')
    body=once(body,"}\n\n#endif\n\n#if defined(LLMCPU_FA512_EXTERNAL)","}\n#endif\n\n#if defined(LLMCPU_FA512_EXTERNAL)")
    body=once(body,"LLMCPU_FA_TARGET inline __m512 exp_bounded(__m512 x) {",
              """LLMCPU_FA_TARGET inline __attribute__((always_inline))
__m512 exp_bounded(__m512 x, const llmcpu_fa512_exp_data & t) {""")
    for name,term in zip("shift log2e ln2_lo ln2_hi p5 p4 p3 p2 p1 bound".split(),
                         "0x1.8p23f 0x1.715476p+0f 0x1.7f7d1cp-20f 0x1.62e4p-1f 0x1.0e4020p-7f 0x1.573e2ep-5f 0x1.555e66p-3f 0x1.fffdb6p-2f 0x1.ffffecp-1f 86.f".split()):
        body=once(body,"_mm512_set1_ps("+term+")","_mm512_set1_ps(t."+name+")")
    body=once(body,"_mm512_set1_epi32(0x3f800000)","_mm512_set1_epi32(t.one)")
    body=once(body,"inline __m512i magnitude(__m512 x) {",
              "static inline __m512i magnitude(__m512 x, int mask) {")
    body=once(body,"_mm512_set1_epi32(0x7fffffff)","_mm512_set1_epi32(mask)")
    body=once(body,"inline __m512 halve(","static inline __m512 halve(")
    line='''LLMCPU_FA_TARGET LLMCPU_FA_ENTRY
ggml_float softmax(float * row, float maximum) {'''
    body=once(body,line,'''#if defined(LLMCPU_FA_SOFTMAX_EXPORT)
extern "C" LLMCPU_FA512_ABI LLMCPU_FA_TARGET
int llmcpu_fa512_softmax(float * row, uint32_t maximum_bits, double * result,
                         const llmcpu_fa512_exp_data * terms) {
    float maximum;
    __builtin_memcpy(&maximum,&maximum_bits,sizeof maximum);
    const auto & t=*terms;
#else
'''+line+'''
    constexpr const auto & t=llmcpu_fa512_terms;
#endif''')
    for key in "abcd":
        body=once(body,"magnitude("+key+")","magnitude("+key+",t.magnitude)")
        body=once(body,"exp_bounded("+key+")","exp_bounded("+key+",t)")
    body=once(body,'''_mm512_set1_ps(t.bound))))
        return ggml_vec_soft_max_f32(64,row,row,maximum);''',
              '''_mm512_set1_ps(t.bound)))) {
#if defined(LLMCPU_FA_SOFTMAX_EXPORT)
        return 0;
#else
        return ggml_vec_soft_max_f32(64,row,row,maximum);
#endif
    }''')
    body=once(body,"_mm512_setr_epi32(0,4,8,12,2,6,10,14,0,0,0,0,0,0,0,0)",
              "_mm512_loadu_si512(t.order)")
    body=once(body,"    ggml_float sum=0;\n    for (float v : partials) sum+=v;\n\n",
              """    double sum=0;
    for (float v : partials) sum+=v;
#endif

#if defined(LLMCPU_FA_SOFTMAX_EXPORT)
    *result=sum;
    return 1;
#else
""")
    return once(body,"    return sum;\n}","    return sum;\n#endif\n}")


def render(src):
    edits={"CMakeLists.txt":cmake,"fa512.inc":operator,"fa512_external.cpp":external,
           "fa512_external.h":header,"fa512_softmax.inc":softmax}
    parts=[]
    for name,edit in edits.items():
        rel="src/desktop/"+name
        before=(src/rel).read_bytes().decode()
        after=edit(before)
        if before==after or not after.endswith("\n"):
            raise ValueError(rel)
        parts.append(f"diff --git a/{rel} b/{rel}\n")
        parts.extend(unified_diff(before.splitlines(True),after.splitlines(True),"a/"+rel,"b/"+rel))
    return "".join(parts).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    patch=render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
