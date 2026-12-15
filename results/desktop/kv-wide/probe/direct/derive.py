"""Generate the two-process scheduler from the verified single-process harness."""
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"probe.cpp"
BASE="1b79b839c52c2c3504d7e0ccf11df24f11e180f71b33222a0e74276434fc897f"


def make():
    raw=SOURCE.read_bytes()
    if sha256(raw).hexdigest()!=BASE:
        raise ValueError("Wrong ancestor")
    s=raw.decode()

    def edit(before,after):
        nonlocal s
        if s.count(before)!=1:
            raise ValueError("Unexpected source location "+before)
        s=s.replace(before,after)

    edit("#include <utility>","#include <utility>\n#include <unistd.h>")
    edit("bool grouped,dual,timed;\n    FILE * vectors;", "bool grouped,timed;\n    int fd;")
    edit('            if (vectors) need(std::fwrite(row,1,bytes,vectors)==bytes,"write reference");\n',"")
    edit("        std::vector<Counts> hits;", """        std::vector<Counts> hits;
        int64_t first_ns=0,last_ns=0;""")
    edit("                wall.push_back(finish-start);","""                if (!i) first_ns=start;
                last_ns=finish;
                wall.push_back(finish-start);""")
    edit("        rewind(prefix);", """        rewind(prefix);
        if (save) {
            const ssize_t total=ssize_t(bytes)*(steps+1);
            need(!grouped && pwrite(fd,ref.data(),size_t(total),0)==total,"publish score bytes");
        }""")
    edit('        array(usage);', r'''        array(usage);
        std::cout<<",\"window\":["<<first_ns<<','<<last_ns<<']';''')
    edit("    void run(int n) {",'''    void wait(char op) {
        need(std::fgetc(stdin)==op,"controller command or pipe");
    }

    void run(int n) {
        wait('P');''')
    left=s.index("        if (!timed && grouped) {")
    right=s.index("        std::vector<std::string> scores;",left)
    s=s[:left]+r'''        // Do not permit the first timed token until both parties have checked
        // their prompt logits, coverage and the same 17 complete score vectors.
        const int mode=int(grouped);
        const int seed=compare(0,true);
        std::cout<<"{\"prefix\":"<<n<<",\"seed\":"<<seed<<",\"score\":"<<hash(ref.data())<<'}'<<std::endl;
        wait('W');
        if (grouped) {
            const ssize_t total=ssize_t(bytes)*(steps+1);
            need(pread(fd,ref.data(),size_t(total),0)==total,"read default bytes");
            need(compare(0,false)==seed,"prompt winner");
        }
        trial(-1,mode,mode,seed,!grouped);
        wait('D');
'''+s[right:]
    edit(r'''        array(scores);
        std::cout<<'}'<<std::endl;''',r'''        array(scores);
        std::cout<<'}'<<std::endl;
        if (timed) for (int pair=0;pair<int(std::size(first));++pair) {
            wait('T');
            trial(pair,first[pair]^mode,mode,seed,false);
        }
        wait('E');
        trial(-2,1-mode,mode,seed,false);''')
    edit('need(argc==6,"kvbench model.gguf alias plain|old|wide|time fd prefix-or-zero");',
         'need(argc==7,"direct model.gguf alias plain|wide check|time fd prefix-or-zero");')
    left=s.index('    const bool grouped=action!=')
    right=s.index('    need(flag("LLMCPU_GROUPED_KV"',left)
    s=s[:left]+'''    const bool grouped=action=="wide",timed=!std::strcmp(argv[4],"time");
    need((small || !std::strcmp(argv[2],"qwen3-4b")) && (grouped || action=="plain") &&
         (timed || !std::strcmp(argv[4],"check")),"alias or phase");
    const int selected=std::atoi(argv[6]);
    need(!selected || std::find(std::begin(lengths),std::end(lengths),selected)!=std::end(lengths),"length");
    const int fd=std::atoi(argv[5]);
    need(fd>=3,"score buffer");
'''+s[right:]
    edit('flag("LLMCPU_KV512",dual?', 'flag("LLMCPU_KV512",grouped?')
    edit('kvwide_mode(1,1)==int(dual)','kvwide_mode(1,1)==int(grouped)')
    edit('    std::string text{std::istreambuf_iterator<char>(std::cin),std::istreambuf_iterator<char>()};',r'''    uint32_t size=0;
    need(std::fread(&size,sizeof(size),1,stdin)==1 && size>0 && size<32768,"prompt size");
    std::string text(size,'\0');
    need(std::fread(text.data(),1,size,stdin)==size,"prompt data");''')
    edit("grouped,dual,timed,stream,","grouped,timed,fd,")
    left=s.index('    inventory(model,small);')
    right=s.index('    llama_batch_ext_free(batch);',left)
    s=s[:left]+'''    probe.wait('Q');
    inventory(model,small);
'''+s[right:]
    return s.encode()


if __name__=="__main__":
    print(make().decode(),end="")
