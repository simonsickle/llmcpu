"""Derive the in-process replay from the released, audited 16-step probe."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/probe/probe.cpp").is_file())
BASE = ROOT/"results/desktop/kv-wide/probe"
SOURCE = "1b79b839c52c2c3504d7e0ccf11df24f11e180f71b33222a0e74276434fc897f"
FIRST = ((0,1,2),(1,2,0),(2,0,1),(0,2,1),(2,1,0),(1,0,2))
ORDERS = FIRST + tuple(tuple(reversed(t)) for t in (FIRST[3:]+FIRST[:3]))


def reducer():
    def body(path):
        code = path.read_bytes()
        start = b"static void ggml_flash_attn_ext_reduce_partials("
        stop = b"static void ggml_compute_forward_flash_attn_ext_f16("
        if code.count(start) != 1 or code.count(stop) != 1:
            raise ValueError("Unexpected reduction boundaries")
        return code[code.index(start):code.index(stop)].rstrip()+b"\n"
    upstream = body(Path(".deps/llama.cpp/ggml/src/ggml-cpu/ops.cpp"))
    if upstream != body(Path("build/linux/desktop-ops.cpp")):
        raise ValueError("b13171 reduction changed")
    return upstream


def probe():
    raw = (BASE/"probe.cpp").read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Different base probe")
    code = raw.decode()

    def replace(a,b):
        nonlocal code
        if code.count(a) != 1:
            raise ValueError("Changed source near "+a[:64])
        code = code.replace(a,b)

    def section(a,b,value):
        first = code.index(a)
        replace(code[first:code.index(b,first)],value)

    section("// Linux x86-64", '#include "llama.h"', '// Isolated Qwen3 4B three-arm replay.\n')
    section('extern "C" int kvwide_mode', 'const std::vector<std::pair', '''
extern "C" int quad_mode(int mode,int trace);
extern "C" int quad_counts(uint64_t * data);
extern "C" int quad_guard(int enabled);
''')
    cells = ",".join("{"+",".join(map(str,row))+"}" for row in ORDERS)
    section("constexpr int first[]", "constexpr size_t bytes",
            "constexpr int order[][3]={"+cells+"};\nconstexpr int lengths[]={2048,3584};\n")
    replace("Counts=std::array<uint64_t,4>", "Counts=std::array<uint64_t,9>")
    replace("bool grouped,dual,timed;", "bool timed;")
    replace("kvwide_mode(mode,int(audit))", "quad_mode(mode,int(audit))")
    section("            kvwide_counts(got.data());", "            if (audit) hits.push_back(got);", r'''            need(quad_counts(got.data()),"unsupported attention call");
            if (audit) {
                expected[mode]=uint64_t(36)*threads;
                const uint64_t rows=uint64_t(groups)*(prefix+i+1);
                if (mode==1) expected[7]=expected[8]=rows*2;
                if (mode==2) expected[3]=expected[4]=rows;
            }
            if (got!=expected) {
                std::fprintf(stderr,"wrong coverage prefix=%d step=%d mode=%d\n",prefix,i,mode);
                for (size_t j=0;j<got.size();++j)
                    std::fprintf(stderr," #%zu: %llu/%llu\n",j,(unsigned long long)got[j],
                                 (unsigned long long)expected[j]);
                need(false,"wrong attention coverage");
            }
''')
    section("        // The 517-token probe", "        for (int i=base;", '''        const int base=prefix;
        need(quad_mode(-1,0),"prefill reset");
''')
    section("        if (!timed && grouped)", "        std::vector<std::string> scores;", '''        const int seed=compare(0,true);
        for (int mode=0;mode<3;++mode) trial(-1,mode,mode,seed,mode==0);
        if (timed) {
            for (int group=0;group<int(std::size(order));++group)
                for (int place=0;place<3;++place)
                    trial(group,place,order[group][place],seed,false);
        }
        for (int place=0;place<3;++place) trial(-2,place,2-place,seed,false);
''')
    section('    need(argc==6,', '    cpu_set_t mask;', r'''    if (argc==3 && !std::strcmp(argv[1],"--guard")) {
        need(!std::strcmp(argv[2],"on") || !std::strcmp(argv[2],"off"),"guard action");
        return quad_guard(!std::strcmp(argv[2],"on"));
    }
    need(argc==6,"quad model.gguf qwen3-4b check|time fd prefix-or-zero");
    const bool small=false;
    const std::string action=argv[3];
    const bool timed=action=="time";
    need(!std::strcmp(argv[2],"qwen3-4b") && (timed || action=="check"),"phase or alias");
    const int selected=std::atoi(argv[5]);
    need(!selected || selected==2048 || selected==3584,"length");
    const int fd=std::atoi(argv[4]);
    FILE * stream=timed?nullptr:(fd>=3?fdopen(fd,"wb"):nullptr);
    need(timed?fd==-1:bool(stream),"score stream");
    need(flag("LLMCPU_GROUPED_KV","1") && flag("LLMCPU_KV512","1") &&
         flag("LLMCPU_QUAD_TEST","1") && flag("LLMCPU_AVX512","512") && flag("LLMCPU_STOCK","0") &&
         flag("LLMCPU_TRACE",timed?nullptr:"1"),"runtime switches");
''')
    replace("kvwide_mode(1,1)==int(dual) && kvwide_mode(0,0)", "quad_mode(1,1) && quad_mode(2,1) && quad_mode(-1,0)")
    if code.count("lengths[2]") != 2:
        raise ValueError("Changed length references")
    code = code.replace("lengths[2]", "lengths[1]")
    replace("layers*(heads/2),grouped,dual,timed,stream,", "layers*8,timed,stream,")
    replace('        if (grouped) need(std::fgetc(stream)==EOF && !std::ferror(stream),"trailing score bytes");\n',"")
    return code.encode()


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    for name,data in (("reducer.inc",reducer()),("quad.cpp",probe())):
        with (dest/name).open("xb") as stream:
            stream.write(data)
        print(sha256(data).hexdigest(),name)
