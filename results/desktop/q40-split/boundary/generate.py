"""Apply a small, checked instrumentation overlay to the published warm profiler."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/q40-split/profile.cpp").is_file())
PARENT = ROOT/"results/desktop/q40-split"
BASE = {"profile.cpp":"c7d71ddd36afa52aa6128a5270d0903a80e4047f49faa27b4d5dd27559891c31",
        "experiment.py":"2885ce1799ce2cc49ced8e17f3d8797da123075fff340c0cc20e38b61a2e148b"}
for path, expected in BASE.items():
    if sha256((PARENT/path).read_bytes()).hexdigest() != expected:
        raise ValueError("Changed parent study " + path)
sys.path.insert(0, str(PARENT))
import experiment as old

LENGTHS = (15,16,17,24,31,32,33,48,64)
COUNTERS = ("projections","gates","one_full","one_tail","two_full","two_tail")
WRAPS = ("llmcpu_dense_packed","llmcpu_use_q40_large","llmcpu_q40_prompt512")


def source():
    cpp = (PARENT/"profile.cpp").read_text()

    def replace(start, new, end=None):
        nonlocal cpp
        old.need(cpp.count(start) == 1, "Expected one site for " + start)
        i = cpp.index(start)
        j = cpp.index(end, i) if end else i + len(start)
        cpp = cpp[:i] + new + cpp[j:]

    replace(cpp.splitlines()[0], "// Linux x86-64 production split boundary profiler.")
    replace("struct llmcpu_row;", '#include "ggml-cpu-impl.h"\n#include "rows.h"\n#include <type_traits>\n#include <cstddef>')
    replace("gates{0}, full{0}, tail{0};", ", ".join(c+"{0}" for c in COUNTERS)+";")
    replace('extern "C" bool __wrap_llmcpu_use_q40_large()', (HERE/"panels.inc").read_text()+"\n",
            "namespace {\nusing ns=")
    replace("    int gates,panels;", "    int "+",".join(COUNTERS)+";")
    replace("    const auto ids=input(vocab,n);", f'''    target.store(n);
    const auto basis=input(vocab,128);
    require(input_digest(basis)=="{old.INPUTS[128]}","different 128-token basis");
    const std::vector<llama_token> ids(basis.end()-n,basis.end());''')
    replace("c.gates=0; c.full=0; c.tail=0;", " ".join(f"c.{k}=0;" for k in COUNTERS))
    replace("        int gates=0, panels=0;", '''        int projections=0,gates=0,one_full=0,one_tail=0,two_full=0,two_tail=0;
        for (auto & c:counters) {
            const int one=enabled ? n_down*((n%32)/16) : 0;
            const int two=enabled ? n_down*(n/32) : 0;
            require(c.projections==n_down && c.gates==(n>=16 ? n_down : 0) &&
                    c.one_full==8*one && c.one_tail==one &&
                    c.two_full==8*two && c.two_tail==two,
                    "wrong worker coverage, panel count or gate");
            projections+=c.projections;
            gates+=c.gates;
            one_full+=c.one_full;
            one_tail+=c.one_tail;
            two_full+=c.two_full;
            two_tail+=c.two_tail;
        }
''', "        auto * row=llama_get_logits_ith")
    replace("gates,panels});", ",".join(COUNTERS)+"});")
    replace(r'\"gates\":%d,\"split_x2_calls\":%d', ",".join(r'\"'+c+r'\":%d' for c in COUNTERS))
    replace("s.gates,s.panels);", ",".join("s."+c for c in COUNTERS)+");")
    replace('    std::puts("]}");', r'''    std::printf("],\"basis\":[");
    for (size_t i=0;i<basis.size();++i) std::printf("%s%d",i?",":"",int(basis[i]));
    std::puts("]}");''')
    replace("128|256 pairs poll", "length pairs poll")
    replace("(n==128 || n==256)", "("+" || ".join(f"n=={n}" for n in LENGTHS)+")")
    return cpp.encode()


if __name__ == "__main__":
    sys.stdout.buffer.write(source())
