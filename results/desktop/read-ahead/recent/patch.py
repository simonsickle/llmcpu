"""Generate an opt-in Linux GPT-OSS 20B recent-route experiment."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(src,anchor,replacement):
    if src.count(anchor)!=1:
        raise ValueError(f"Need one occurrence of {anchor!r}")
    return src.replace(anchor,replacement)


def cmake(src):
    anchor=r'#include \"$' + r'{CMAKE_CURRENT_SOURCE_DIR}/raw_lookahead.hpp\"\n#endif\n@CONTEXT_TEXT@'
    src=once(src,anchor,anchor.replace(r'\n#endif',r'\n#include \"$' + r'{CMAKE_CURRENT_SOURCE_DIR}/raw_recent.hpp\"\n#endif'))
    anchor='replace_once(CONTEXT_TEXT "const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);" [=['
    src=once(src,anchor,'''replace_once(CONTEXT_TEXT "    t_start_us = model.t_start_us;" [=[#ifdef __linux__
    llmcpu::RawRecent::context();
#endif
    t_start_us = model.t_start_us;]=])
'''+anchor)
    anchor="    const auto status = [&] {\n        if (llmcpu::raw_demand_enabled()"
    src=once(src,anchor,'''    const auto status = [&] {
#ifdef __linux__
        const auto recent_id=llmcpu::RawRecent::graph();
#endif
        if (llmcpu::raw_demand_enabled()''')
    anchor='            llmcpu::RawLookahead watch;'
    src=once(src,anchor,anchor+'\n            llmcpu::RawRecent recent;')
    anchor='                if (watch.mode) raw.lookahead=&watch;'
    src=once(src,anchor,anchor+'''
                if (recent_id && !watch.mode && ubatch.n_tokens==1 && ubatch.pos && ubatch.seq_id_unq &&
                        cparams.causal_attn && llmcpu::RawLookahead::compatible() &&
                        recent.start(llmcpu::RawRecent::configured(),recent_id,ubatch.seq_id_unq[0],
                                     ubatch.pos[0],llmcpu::RawRecent::now_us(),llmcpu::RawRecent::faults()))
                    raw.recent=&recent;''')
    anchor='            if (raw.lookahead && std::getenv("LLMCPU_TRACE") && (raw.routes || raw.fallback))'
    return once(src,anchor,'''            if (raw.recent) {
                recent.finish(raw,result==GGML_STATUS_SUCCESS);
                if (std::getenv("LLMCPU_TRACE")) recent.report();
            }
'''+anchor)


def demand(src):
    anchor="struct RawLookahead;"
    src=once(src,anchor,anchor+"\nstruct RawRecent;")
    anchor="    RawLookahead * lookahead=nullptr;"
    return once(src,anchor,anchor+'''
#ifdef __linux__
    RawRecent * recent=nullptr;
#endif''')


def weights(src):
    anchor='#include "raw_metadata.hpp"'
    src=once(src,anchor,anchor+'\n#include "raw_recent.hpp"')
    anchor='''        const bool ok=runs.each([&](uintptr_t addr,size_t bytes) {
            return llmcpu::raw_page_runs(addr,bytes,size_t(page),advise);
        });'''
    return once(src,anchor,'''        if (auto * recent=graph->recent) {
            const auto index=graph->index_of(t); // select() checked the index and every sibling
            const auto & layer=graph->owner()[index];
            const bool layout=llmcpu::RawLookahead::plane(layer.ffn_gate_exps) &&
                llmcpu::RawLookahead::plane(layer.ffn_up_exps) &&
                llmcpu::RawLookahead::plane(layer.ffn_down_exps) && size_t(page)==llmcpu::RawRecent::page;
            if (recent->record(index,runs,layout)) return recent->scan(runs,*graph,advise);
        }
'''+anchor)


def render(source):
    files={"CMakeLists.txt":cmake,"weights.cpp":weights,"raw_demand.hpp":demand,
           "raw_recent.hpp":lambda _: Path(__file__).with_name("raw_recent.hpp").read_text()}
    result=[]
    for name,edit in sorted(files.items()):
        path=f"src/desktop/{name}"
        added=name=="raw_recent.hpp"
        if added and (source/path).exists():
            raise ValueError(f"Already present {path}")
        old="" if added else (source/path).read_bytes().decode()
        new=edit(old)
        if old==new or not new.endswith("\n"):
            raise ValueError(f"Unchanged or truncated {path}")
        result.append(f"diff --git a/{path} b/{path}\n")
        if added:
            result.append("new file mode 100644\n")
        result.extend(unified_diff(old.splitlines(True),new.splitlines(True),"/dev/null" if added else "a/"+path,"b/"+path))
    return "".join(result).encode()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    body=render(args.source)
    with args.output.open("xb") as f:
        f.write(body)
