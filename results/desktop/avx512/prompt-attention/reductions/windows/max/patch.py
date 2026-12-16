"""Emit a private Windows maximum experiment over llmcpu 546928c without editing its source."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(body,old,new):
    if body.count(old)!=1:
        raise ValueError("Expected one occurrence of "+repr(old))
    return body.replace(old,new)


def cmake(body):
    line='            set(obj "${CMAKE_CURRENT_BINARY_DIR}/${attn}_external.obj")'
    body=once(body,line,line+'''
            set(attn_deps "${leaf}_external.cpp" "${leaf}_external.h" "${leaf}_math.inc")
            if(attn STREQUAL "fa512")
                list(APPEND attn_deps "${leaf}_max.inc")
            endif()''')
    return once(body,'DEPENDS "${leaf}_external.cpp" "${leaf}_external.h" "${leaf}_math.inc" VERBATIM)',
                'DEPENDS ${attn_deps} VERBATIM)')


def header(body):
    body=once(body,"#include <stddef.h>","#include <stddef.h>\n#include <stdint.h>")
    line="LLMCPU_FA512_ABI int llmcpu_fa512_classify(const char * src, size_t stride, int rows, int hidden_pair);"
    return once(body,line,line+'''
// 1..64 rows of 64 scores. Bit i marks a written maximum. Other
// rows stay untouched. Pass the signless FP32 mask 0x7fffffff.
LLMCPU_FA512_ABI uint64_t llmcpu_fa512_maxima(float * dst, const float * src, int rows, int magnitude);''')


def external(body):
    return once(body,'''#undef LLMCPU_FA_TARGET
#endif''','''#undef LLMCPU_FA_TARGET

#define LLMCPU_FA_MAX_EXPORT 1
#include "fa512_max.inc"
#undef LLMCPU_FA_MAX_EXPORT
#endif''')


def operator(body):
    body=once(body,'''#if defined(LLMCPU_FA512_EXTERNAL)
bool max_requested() { return false; }
uint64_t max_rows(float *, const float *, int) { return 0; }''','''#if defined(LLMCPU_FA512_EXTERNAL)
inline uint64_t maxima(float * dst, const float * src, int rows) {
    // Supply a scalar so the Windows leaf needs no constant pool.
    return llmcpu_fa512_maxima(dst,src,rows,0x7fffffff);
}''')
    body=once(body,'#include "fa512_max.inc"\n\nbool max_requested()',
              '#include "fa512_max.inc"\n#endif\n\nbool max_requested()')
    return once(body,'''    return valid;
}
#endif
#else
bool eligible''','''    return valid;
}
#else
bool eligible''')


def maximum(body):
    body=once(body,"LLMCPU_FA_MAX_TARGET inline __m512i ordered(__m512i x) {",
              "LLMCPU_FA_MAX_TARGET static inline __m512i ordered(__m512i x, int magnitude) {")
    body=once(body,"_mm512_set1_epi32(0x7fffffff)","_mm512_set1_epi32(magnitude)")
    line='''LLMCPU_FA_MAX_TARGET __attribute__((noinline))
uint64_t maxima(float * __restrict dst, const float * __restrict src, int rows) {'''
    body=once(body,line,'''#if defined(LLMCPU_FA_MAX_EXPORT)
extern "C" LLMCPU_FA512_ABI LLMCPU_FA_MAX_TARGET
uint64_t llmcpu_fa512_maxima(float * __restrict dst, const float * __restrict src, int rows, int magnitude) {
#else
'''+line+'''
    constexpr int magnitude=0x7fffffff;
#endif''')
    for key in "abcd":
        body=once(body,"ordered("+key+")","ordered("+key+",magnitude)")
    return once(body,"key^0x7fffffff","key^magnitude")


def render(src):
    edits={"CMakeLists.txt":cmake,"fa512.inc":operator,"fa512_external.cpp":external,
           "fa512_external.h":header,"fa512_max.inc":maximum}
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
