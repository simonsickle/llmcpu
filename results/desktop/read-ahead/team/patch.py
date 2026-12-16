"""Emit an opt-in GPT-OSS team submission diff without mutating the source export."""
import argparse
import difflib
from pathlib import Path

REL = Path("src/desktop")
HERE = Path(__file__).resolve().parent

def replace(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f"Expected one occurrence: {anchor!r}")
    return text.replace(anchor, replacement)

def cmake(text):
    old = r'''    "matrix_row_counts[i02] += 1;\n            }\n        }\n        llmcpu_hint(src0, matrix_row_counts, n_as, src1);\n    }\n\n    // reset current_chunk")'''
    new = r'''    [=[matrix_row_counts[i02] += 1;
            }
        }
    }

#ifdef __linux__
    // All workers make the same choice from immutable operation metadata.
    // No counter has been initialized yet. The mailbox is retired before
    // worker zero starts writing the first counter below.
    if (nth==3 && params->threadpool && !params->use_ref && type==GGML_TYPE_MXFP4 &&
        n_ids==4 && n_as==32 && ne00==2880 && ne01==2880 && ne11==1 &&
        ne12>=2 && ne12<=64 && llmcpu_team_enabled()) {
        _Static_assert(CACHE_LINE_SIZE >= sizeof(void *), "team mailbox");
        llmcpu_team_hint(src0,matrix_row_counts,n_as,src1,ith,atomic_current_chunk[0],
                         params->threadpool,ggml_barrier);
    } else
#endif
    if (ith==0) llmcpu_hint(src0, matrix_row_counts, n_as, src1);

    // reset current_chunk]=])'''
    text = replace(text, old, new)
    marker = '                watch.report();\n'
    return replace(text, marker, marker+r'''            if (raw.team_routes && std::getenv("LLMCPU_TRACE"))
                std::fprintf(stderr,"llmcpu raw GGUF team routes %llu windows %llu helper_windows %llu"
                                    " selected_bytes %llu hint_bytes %llu errors %llu\n",
                             (unsigned long long)raw.team_routes,(unsigned long long)raw.team_windows,
                             (unsigned long long)raw.team_helpers,(unsigned long long)raw.team_selected,
                             (unsigned long long)raw.team_hinted,(unsigned long long)raw.team_errors);
''')

def rows(text):
    marker = 'typedef void llmcpu_after_hint_fn('
    return replace(text, marker, '''bool llmcpu_team_enabled(void);
void llmcpu_team_hint(const struct ggml_tensor *,const int64_t *,int,const struct ggml_tensor *,
                      int,void *,struct ggml_threadpool *,void (*)(struct ggml_threadpool *));
'''+marker)

def dispatch(text):
    marker = '#include "rows.h"\n'
    text = replace(text, marker, marker+'''#ifdef __linux__
#include "raw_team.hpp"
#endif
''')
    marker = 'static std::atomic<llmcpu_after_hint_fn *> after_hint{nullptr};'
    return replace(text, marker, '''extern "C" bool llmcpu_team_enabled(void) {
    return llmcpu::raw_team_enabled();
}

extern "C" void llmcpu_team_hint(const ggml_tensor * t,const int64_t * counts,int experts,
                                 const ggml_tensor * input,int worker,void * mailbox,
                                 ggml_threadpool * pool,void (*wait)(ggml_threadpool *)) {
    llmcpu::RawTeamGroup group(mailbox,pool,wait);
    if (worker) group.assist(worker);
    else group.submit([&] { llmcpu_hint(t,counts,experts,input); });
}

'''+marker)

def demand(text):
    marker = '    uint64_t routes=0, projections=0, demand=0, hinted=0, fallback=0;\n'
    return replace(text, marker, marker+'''#ifdef __linux__
    uint64_t team_routes=0, team_windows=0, team_helpers=0;
    uint64_t team_selected=0, team_hinted=0, team_errors=0;
#endif
''')

def weights(text):
    marker = '#include "raw_metadata.hpp"\n'
    text = replace(text, marker, marker+'#include "raw_team.hpp"\n')
    old = '''        auto advise=[&](uintptr_t addr, size_t bytes, size_t payload) {
            graph->demand+=payload;
            unsigned char status[512]; // 2 MiB at 4 KiB per page
            const size_t n=1+(bytes-1)/size_t(page);
            auto * ptr=reinterpret_cast<void *>(addr);
            if (n<=sizeof(status) && !mincore(ptr,bytes,status) &&
                    std::all_of(status,status+n,[](unsigned char v){return v&1;})) return true;
            if (madvise(ptr,bytes,MADV_WILLNEED)) return false;
            graph->hinted+=payload;
            return true;
        };'''
    new = '''        // Keep residency and advice identical on both schedules. A worker
        // owns its status array and never touches graph accounting directly.
        const auto probe=[](uintptr_t addr,size_t bytes,size_t) {
            unsigned char status[512]; // 2 MiB at 4 KiB per page
            const size_t n=1+(bytes-1)/size_t(page);
            auto * ptr=reinterpret_cast<void *>(addr);
            if (n<=sizeof(status) && !mincore(ptr,bytes,status) &&
                    std::all_of(status,status+n,[](unsigned char v){return v&1;})) return 0;
            return madvise(ptr,bytes,MADV_WILLNEED) ? -1 : 1;
        };
        if (llmcpu::raw_team_route(*graph,t,input,runs)) {
            llmcpu::RawTeamQueue queue;
            if (queue.prepare(runs,size_t(page)) &&
                llmcpu::RawTeamGroup::current->apply([&](int worker) { queue.run(worker,probe); })) {
                const auto stats=queue.totals();
                ++graph->team_routes;
                graph->team_windows+=stats.windows;
                graph->team_helpers+=stats.helper_windows;
                graph->team_selected+=stats.selected_bytes;
                graph->team_hinted+=stats.hint_bytes;
                graph->team_errors+=stats.errors;
                graph->demand+=stats.selected_bytes;
                graph->hinted+=stats.hint_bytes;
                return !stats.errors && stats.windows==queue.size();
            }
        }
        auto advise=[&](uintptr_t addr,size_t bytes,size_t payload) {
            graph->demand+=payload;
            const int status=probe(addr,bytes,payload);
            if (status>0) graph->hinted+=payload;
            return status>=0;
        };'''
    return replace(text, old, new)

def emit(name, before, after):
    path = (REL/name).as_posix()
    if not after.endswith("\n") or before == after:
        raise ValueError(f"Missing change or final newline for {name}")
    a, b = "a/"+path, "b/"+path
    header = f"diff --git {a} {b}\n"
    if not before:
        header += "new file mode 100644\n"
    return header+"".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile=a if before else "/dev/null", tofile=b, n=3))

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    directory = args.source / REL
    writes = []
    for name, fn in (("CMakeLists.txt", cmake), ("dispatch.cpp", dispatch),
                     ("raw_demand.hpp", demand), ("rows.h", rows), ("weights.cpp", weights)):
        original = (directory/name).read_bytes().decode("utf-8")
        writes.append(emit(name, original, fn(original)))
    new_name = "raw_team.hpp"
    if (directory/new_name).exists():
        cli.error(f"{directory/new_name} already exists")
    writes.append(emit(new_name, "", (HERE/new_name).read_text(encoding="utf-8")))
    with args.output.open("xb") as out:
        out.write("".join(writes).encode("utf-8"))
    print("Wrote", len(writes), "file changes to", args.output)

if __name__ == "__main__":
    main()
