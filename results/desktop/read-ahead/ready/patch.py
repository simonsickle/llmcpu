"""Emit an isolated opt-in mixed-residency MXFP4 scheduling change."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

HERE=Path(__file__).resolve().parent


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def cmake(text):
    old=r'''    "matrix_row_counts[i02] += 1;\n            }\n        }\n        llmcpu_hint(src0, matrix_row_counts, n_as, src1);\n    }\n\n    // reset current_chunk")'''
    text=once(text,old,'''    [=[matrix_row_counts[i02] += 1;
            }
        }
    }

#ifdef __linux__
    // Worker zero alone writes a plan into the unused tail of the first
    // counter's cache line. Other workers initialize only their own counters.
    // The normal barrier publishes the plan and each expert's counter.
    _Static_assert(CACHE_LINE_SIZE >= sizeof(atomic_int)+8, "MXFP4 ready mailbox");
    const bool can_order = type==GGML_TYPE_MXFP4 && ne12==1 && n_as==32 && n_ids==4 &&
        nth==3 && !params->use_ref && params->threadpool && !dst->src[3] &&
        ne00==2880 && ne01==2880 && ne03==1 && ne10==2880 && ne11==1 && ne13==1 &&
        src1->type==GGML_TYPE_F32 && ids->type==GGML_TYPE_I32 && ggml_is_vector(ids) &&
        dst->type==GGML_TYPE_F32 && ne0==2880 && ne1==4 && ne2==1 && ne3==1 &&
        llmcpu_ready_mode() && !ggml_is_numa();
    if (can_order && ith==0) {
        llmcpu_ready_hint(src0,matrix_row_counts,src1,atomic_current_chunk[0]+sizeof(atomic_int));
    } else
#endif
    if (ith==0) llmcpu_hint(src0, matrix_row_counts, n_as, src1);

    // reset current_chunk]=])''')
    old=r'''replace_once(MATMUL_TEXT "@RAW_MARKER@"
    "#include \"@SRC@/raw_tasks.inc\"\n    @RAW_MARKER@")'''
    new=r'''set(READY_LOOP [=[
    // Keep GGML's scale pass and the original per-expert ticket counters.
    // The global strip scheduler above always runs in its original order.
    unsigned char order[4];
    bool ordered = false;
#ifdef __linux__
    if (can_order)
        ordered = llmcpu_ready_order(atomic_current_chunk[0]+sizeof(atomic_int),ith,matrix_row_counts,order);
#endif
    for (int item = 0; item < (ordered ? 4 : n_as); ++item) {
        const int cur_a = ordered ? order[item] : item;
        const int64_t cne1 = matrix_row_counts[cur_a];]=])
replace_once(MATMUL_TEXT "@RAW_MARKER@"
    "#include \"@SRC@/raw_tasks.inc\"\n@READY_LOOP@")'''
    def expand(s):
        for name in ("RAW_MARKER","CMAKE_CURRENT_SOURCE_DIR","READY_LOOP"):
            key="SRC" if name=="CMAKE_CURRENT_SOURCE_DIR" else name
            s=s.replace("@"+key+"@","$"+"{"+name+"}")
        return s
    text=once(text,expand(old),expand(new))
    marker='                if (watch.mode) raw.lookahead=&watch;'
    text=once(text,marker,marker+'''
                if (!watch.mode && ubatch.n_tokens==1 && cparams.n_threads==3)
                    raw.ready.mode=llmcpu_ready_mode();''')
    marker="                watch.report();"
    return once(text,marker,marker+r'''
            const auto & ready=raw.ready;
            if (ready.mode && std::getenv("LLMCPU_TRACE") && (raw.routes || raw.fallback))
                std::fprintf(stderr,"llmcpu raw GGUF ready mode %u routes %u warm %u cold %u"
                                    " mixed %u ready_experts %u reordered %u errors %u\n",
                             ready.mode,ready.routes,ready.warm,ready.cold,ready.mixed,
                             ready.ready_experts,ready.reordered,ready.errors);''')


def demand(text):
    marker="    uint64_t routes=0, projections=0, demand=0, hinted=0, fallback=0;"
    return once(text,marker,marker+'''
#ifdef __linux__
    struct ReadyStats {
        unsigned mode=0,routes=0,warm=0,cold=0,mixed=0,ready_experts=0,reordered=0,errors=0;
    } ready;
#endif''')


def rows(text):
    marker='typedef void llmcpu_after_hint_fn('
    return once(text,marker,'''int llmcpu_ready_mode(void);
void llmcpu_ready_hint(const struct ggml_tensor *,const int64_t *,const struct ggml_tensor *,void *);
bool llmcpu_ready_order(const void *,int,const int64_t *,unsigned char *);
'''+marker)


def dispatch(text):
    marker='#include "rows.h"\n'
    text=once(text,marker,marker+'''#ifdef __linux__
#include "raw_ready.hpp"
#endif
''')
    marker="static std::atomic<llmcpu_after_hint_fn *> after_hint{nullptr};"
    return once(text,marker,'''extern "C" int llmcpu_ready_mode(void) {
    static const int mode=llmcpu_avx512() ? llmcpu::raw_ready_mode() : 0;
    return mode;
}

extern "C" void llmcpu_ready_hint(const ggml_tensor * t,const int64_t * counts,
                                   const ggml_tensor * input,void * mailbox) {
    llmcpu::RawReady route(t,counts);
    route.hint(mailbox,[&]{ llmcpu_hint(t,counts,32,input); });
}

extern "C" bool llmcpu_ready_order(const void * mailbox,int worker,const int64_t * counts,unsigned char * ids) {
    return llmcpu::RawOrder::read(mailbox,worker,counts,ids);
}

'''+marker)


def weights(text):
    marker='#include "raw_metadata.hpp"\n'
    text=once(text,marker,marker+'#include "raw_ready.hpp"\n')
    marker="        const auto previous=graph->hinted;"
    text=once(text,marker,marker+'''
        auto * ready=graph->ready.mode ?
            llmcpu::RawReady::begin(*graph,t,input,runs,size_t(page)) : nullptr;''')
    text=once(text,'''            if (n<=sizeof(status) && !mincore(ptr,bytes,status) &&
                    std::all_of(status,status+n,[](unsigned char v){return v&1;})) return true;''',
              '''            const bool valid=n<=sizeof(status) && !mincore(ptr,bytes,status);
            const bool warm=valid && std::all_of(status,status+n,[](unsigned char v){return v&1;});
            if (ready) ready->sample(addr,bytes,payload,valid ? status : nullptr,warm);
            if (warm) return true;''')
    marker="        if (ok && graph->lookahead) graph->lookahead->arm(graph->hinted-previous);"
    return once(text,marker,"        if (ready) ready->finish(graph->ready,ok);\n"+marker)


def render(source):
    edits={"CMakeLists.txt":cmake,"raw_ready.hpp":lambda _: (HERE/"raw_ready.hpp").read_text(),
           "dispatch.cpp":dispatch,"rows.h":rows,"raw_demand.hpp":demand,"weights.cpp":weights}
    parts=[]
    for name,edit in sorted(edits.items()):
        path="src/desktop/"+name
        if name=="raw_ready.hpp" and (source/path).exists():
            raise ValueError("Existing raw_ready.hpp")
        old=(source/path).read_bytes().decode() if name!="raw_ready.hpp" else ""
        new=edit(old)
        if new==old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        if not old:
            parts.append("new file mode 100644\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+path if old else "/dev/null","b/"+path))
    return "".join(parts).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    patch=render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
