"""Generate a reviewable private overlay on the exact measured Git source blobs."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import subprocess as sp

HERE=Path(__file__).resolve().parent
BASE="3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474"
NAMES=("CMakeLists.txt","dispatch.cpp","rows.h","raw_demand.hpp","raw_tasks.inc","weights.cpp","down_advice.hpp")


def need(ok,msg):
    if not ok:raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def edit(name,text):
    def replace(old,new):
        nonlocal text
        need(text.count(old)==1,(name,old[:80]))
        text=text.replace(old,new)
    if name=="CMakeLists.txt":
        old="    void * wdata_cur = params->wdata;\n\n    if (src1->type != vec_dot_type) {\n]=])"
        replace(old,'''#ifdef __linux__
    llmcpu_down_fn * llmcpu_down = NULL;
    uint64_t llmcpu_pending = 0;
#endif
'''+old)
        old=r'''    "matrix_row_counts[i02] += 1;\n            }\n        }\n        llmcpu_hint(src0, matrix_row_counts, n_as, src1);\n    }\n\n    // reset current_chunk")'''
        replace(old,'''    [=[matrix_row_counts[i02] += 1;
            }
        }
#ifdef __linux__
        if (llmcpu_down_shape(nth,params->use_ref,type,n_as,ne00,ne01,ne11,ne12))
            llmcpu_down = llmcpu_get_down_hint();
        if (llmcpu_down)
            llmcpu_pending = llmcpu_down(src0,src1,matrix_row_counts,0);
        else
#endif
            llmcpu_hint(src0, matrix_row_counts, n_as, src1);
    }

    // reset current_chunk]=])''')
        old="                if (watch.mode) raw.lookahead=&watch;"
        replace(old,old+'''
                else if (llmcpu::DownAdvice::configured()!=llmcpu::DownAdvice::off &&
                         llmcpu::RawLookahead::compatible()) {
                    raw.down_advice.mode=llmcpu::DownAdvice::configured();
                    const char * value=std::getenv("LLMCPU_RAW_DOWN_TIME");
                    raw.down_advice.clocks=value && !std::strcmp(value,"1");
                }''')
        old="                watch.report();"
        replace(old,old+'''
            if (raw.down_advice.mode!=llmcpu::DownAdvice::off && std::getenv("LLMCPU_TRACE") &&
                (raw.routes || raw.fallback)) raw.down_advice.report();''')
    elif name=="rows.h":
        old="llmcpu_after_hint_fn * llmcpu_after_hint(void);"
        replace(old,old+'''
typedef uint64_t llmcpu_down_fn(const struct ggml_tensor *, const struct ggml_tensor *, const int64_t *, uint64_t);
void llmcpu_set_down_hint(llmcpu_down_fn *);
llmcpu_down_fn * llmcpu_get_down_hint(void);
static inline bool llmcpu_down_shape(int nth, bool ref, enum ggml_type type, int experts,
                                     int64_t k, int64_t n, int64_t slots, int64_t tokens) {
    return nth==3 && !ref && type==GGML_TYPE_MXFP4 && experts==32 &&
           k==2880 && n==2880 && slots==1 && tokens>=2 && tokens<=64;
}''')
    elif name=="dispatch.cpp":
        old="static std::atomic<llmcpu_after_hint_fn *> after_hint{nullptr};"
        replace(old,'''static std::atomic<llmcpu_down_fn *> down_hint{nullptr};
extern "C" void llmcpu_set_down_hint(llmcpu_down_fn * fn) {
    down_hint.store(fn,std::memory_order_release);
}
extern "C" llmcpu_down_fn * llmcpu_get_down_hint() {
    return down_hint.load(std::memory_order_acquire);
}
'''+old)
    elif name=="raw_tasks.inc":
        old="#ifdef __linux__\n// After the existing barrier"
        replace(old,'''#ifdef __linux__
// This scalar is local to worker zero and this operator. Its original
// first strip and the counter initialized to nth remain untouched.
if (llmcpu_pending) llmcpu_down(src0,src1,matrix_row_counts,llmcpu_pending);
// After the existing barrier''')
    elif name=="raw_demand.hpp":
        old="// CPU worker zero runs on the graph submitter."
        replace(old,'''#ifdef __linux__
} // namespace llmcpu
#include "down_advice.hpp"
namespace llmcpu {
#endif

'''+old)
        old="    RawLookahead * lookahead=nullptr;"
        replace(old,old+'''
#ifdef __linux__
    DownAdvice down_advice;
#endif''')
        old="    bool select(const ggml_tensor * t, const int64_t * counts, int experts, Submit submit) {"
        replace(old,'''    bool select(const ggml_tensor * t, const int64_t * counts, int experts, Submit submit,
                const uint64_t * deferred=nullptr) {''')
        old="        if (!submit(runs)) return false;"
        replace(old,old+'''
        // Commit sibling suppression only after all three planes succeed.
        if (deferred && *deferred) return true;''')
    elif name=="weights.cpp":
        anchor="// Opt-in stream-gguf path. The current graph owns all projections."
        begin=text.index("        auto advise=[&](uintptr_t addr, size_t bytes, size_t payload) {",text.index(anchor))
        end=text.index("        if (ok && graph->lookahead)",begin)
        body=text[begin:end]
        replace(body,"        const bool ok=advise_runs(graph,runs,page);\n")
        inner="\n".join(line[4:] for line in body.replace("const bool ok=runs.each","return runs.each").splitlines())
        replace(anchor,'''#ifdef __linux__
using RawGraph=llmcpu::RawDemand<llama_layer>;
bool advise_runs(RawGraph * graph, const llmcpu::RawRuns & runs, long page) {
'''+inner+'''
}

uint64_t staged_demand(const ggml_tensor * t,const ggml_tensor * x,const int64_t * counts,uint64_t after) {
    auto * graph=RawGraph::current;
    if (!graph || graph->down_advice.mode==llmcpu::DownAdvice::off || graph->lookahead) {
        if (!after) llmcpu_hint(t,counts,32,x);
        return 0;
    }
    uint64_t pending=0;
    const bool ok=graph->down_advice.visit(*graph,t,x,counts,after,pending,[&](const llmcpu::RawRuns & runs) {
        return advise_runs(graph,runs,4096);
    });
    if (!ok) {
        ++graph->fallback;
        // No suppression on failure. The down projection can retry on
        // arrival. A failed ordinary selection keeps the usual fallback.
        if (!after) hint_experts(t,counts,32,x);
        return 0;
    }
    return pending;
}
#endif

'''+anchor)
        old="            llmcpu_set_after_hint(after_raw_demand);"
        replace(old,old+'''
        if (llmcpu::DownAdvice::configured()!=llmcpu::DownAdvice::off && llmcpu::RawLookahead::compatible())
            llmcpu_set_down_hint(staged_demand);''')
    elif name=="down_advice.hpp":
        need(not text,"New header must be absent")
        text=(HERE/name).read_text()
    else:raise ValueError(name)
    return text


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--headers",type=Path,help="Export only the three headers for an in-memory replay")
    p.add_argument("--source",type=Path,help="Verify candidate stage")
    p.add_argument("--base",type=Path,help="Original release tree instead of historical Git objects")
    args=p.parse_args()
    delta=[]
    before={}
    after={}
    headers={}
    for name in NAMES:
        key="src/desktop/"+name
        if name=="down_advice.hpp":
            old=b""
        elif args.base:
            old=(args.base/key).read_bytes()
        else:
            old=sp.check_output(["git","show",BASE+":"+key])
        new=edit(name,old.decode()).encode()
        need(new!=old,key)
        if old:before[key]=sha(old)
        after[key]=sha(new)
        if name in ("rows.h","raw_demand.hpp","down_advice.hpp"):headers[name]=new
        if args.source:need((args.source/key).read_bytes()==new,"Candidate drift "+key)
        delta.append(f"diff --git a/{key} b/{key}\n")
        if not old:delta.append("new file mode 100644\n")
        delta.extend(difflib.unified_diff(old.decode().splitlines(True),new.decode().splitlines(True),
                     fromfile="a/"+key if old else "/dev/null",tofile="b/"+key))
    data="".join(delta).encode()
    notes=dict(base=BASE,before=before,after=after,patch=sha(data))
    for name,raw in [("candidate.patch",data),("candidate.json",(json.dumps(notes,indent=2)+"\n").encode())]:
        if args.write:(HERE/name).write_bytes(raw)
        need((HERE/name).read_bytes()==raw,name)
    if args.headers:
        args.headers.mkdir()
        for name,data in headers.items():
            with (args.headers/name).open("xb") as file:file.write(data)
    print("Verified",len(after),"overlay files",notes["patch"])


if __name__=="__main__":main()
