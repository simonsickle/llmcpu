"""Build a width comparison from the frozen GGML graph oracle."""
from pathlib import Path
from hashlib import sha256
import sys

BASE = "ca7ad6d049167cefbcb4768f090df77b27ac8f057f3fa200bec381ae2df318f1"


def edited(text):
    if sha256(text.encode("utf-8")).hexdigest() != BASE:
        raise ValueError("Expected the archived graph.cpp")
    text = text.replace("paired replay. The linker switches only the two row kernels.",
                        "worker sweep. Only the raw row schedule changes.")
    text = text.replace("tiles[2]{}", "calls{0}")
    text = text.replace("int strip=0;", """constexpr int bands[]={0,64,160,320,480,960};
constexpr int order[]={0,1,5,2,4,3};  // even-order balanced Latin square""")
    text = text[:text.index("template<int N>")] + r''' } // namespace

extern "C" {
int __real_llmcpu_mx_strip(int64_t);
int __wrap_llmcpu_mx_strip(int64_t tokens) {
    const auto now=mode.load(std::memory_order_relaxed);
    claim(now);
    if (now&8) {
        need((tokens==1 || tokens==2) && __real_llmcpu_mx_strip(tokens)==0,"default schedule");
        calls.fetch_add(1,std::memory_order_relaxed);
    }
    return bands[now&7];
}
#ifdef COUNT_PANELS
uint32_t __real_llmcpu_mxprepare512(int,void *,const llmcpu_row *,int);
uint32_t __wrap_llmcpu_mxprepare512(int pairs,void *packed,const llmcpu_row *v,int n) {
    need(pairs==45 && (n==1 || n==2),"panel shape");
    prepared[n-1].fetch_add(1,std::memory_order_relaxed);
    return __real_llmcpu_mxprepare512(pairs,packed,v,n);
}
#endif
}

''' + text[text.index("namespace {\nuint32_t word"):]
    text = text.replace("mode.store((++epoch<<2) | (audit ? 2 : 0) | arm);",
                        "mode.store((++epoch<<4) | (audit ? 8 : 0) | arm);")
    text = text.replace("for (int i:{0,1}) { tiles[i]=0; prepared[i]=0; }", "calls=0; prepared[0]=prepared[1]=0;")
    text = text[:text.index("        if (audit) {")] + r'''        if (audit) {
            need(calls==3*matrices,"worker schedule coverage");
#ifdef COUNT_PANELS
            const int strip=bands[arm];
            const unsigned one=matrices*(fan*inputs-2*shared), two=matrices*shared;
            need(prepared[0]==one*(width/(strip?strip:64)) && prepared[1]==two*(width/(strip?strip:16)),
                 "activation coverage");
            std::printf("{\"kind\":\"check\",\"width\":%d,\"variant\":%d,\"mask\":%u,"
                        "\"panels\":[%u,%u],\"calls\":%u,\"scores\":%d}\n",strip,variant,
                        cpus.load(),prepared[0].load(),prepared[1].load(),calls.load(),matrices*scores);
#endif
        }
''' + text[text.index("        return ns;"):]
    text = text[:text.index('        std::printf("{\\"kind\\":\\"shape')] + r'''        std::printf("{\"kind\":\"shape\",\"inputs\":%d,\"shared\":%d,\"hot\":%d,"
                    "\"banks\":%d,\"distinct_bytes\":%zu}\n",inputs,shared,int(hot),
                    storage.banks,matrix*storage.unique*(hot?1:matrices));
#ifdef COUNT_PANELS
        need(rounds==0 && reps==0,"panel counts only");
        for (int direction:{0,1}) for (int i=0;i<6;++i)
            for (int v:{0,1}) g.run(direction ? 5-i : i,v,true);
#else
        need(rounds>0 && reps>0,"timing without panel wrappers");
        for (int a=0;a<6;++a) g.run(a,0,true);
        for (int r=0;r<rounds;++r) for (int pos=0;pos<6;++pos) {
            const int arm=(order[pos]+r)%6;
            for (int i:{0,1}) g.run(arm,i,false);
            std::vector<long long> times(reps);
            for (int i=0;i<reps;++i) times[i]=g.run(arm,i%2,false);
            std::printf("{\"kind\":\"sample\",\"round\":%d,\"width\":%d,\"scores\":%d,\"ns\":[",
                        r+1,bands[arm],(reps+2)*matrices*g.scores);
            for (int i=0;i<reps;++i) std::printf("%s%lld",i?",":"",times[i]);
            std::puts("]}");
            std::fflush(stdout);
        }
        for (int a=5;a>=0;--a) g.run(a,1,true);
#endif
''' + text[text.index("    }\n    ggml_threadpool_free(pool);"):]
    text = text.replace("(rounds==1 || rounds==4 || rounds==8 || rounds==12)", "(rounds==0 || rounds==6 || rounds==12)")
    text = text.replace("reps>=2", "reps>=0")
    text = text[:text.index("    strip=llmcpu_mx_strip(n);")] + '''    need(__real_llmcpu_mx_strip(n)==0 && llmcpu_avx512() &&
''' + text[text.index("         llmcpu_use_pairs("):]
    return route_masks(text.replace("\n } // namespace", "\n} // namespace"))


def route_masks(text):
    """Use one virtual bank per projection and populate only the selected experts."""
    text = text.replace("struct Storage {", r'''struct Routing {
    uint32_t bits[layers][2]{};
    unsigned unique=0, dual=0;

    void read(int inputs) {
        for (auto &r:bits) {
            for (int t=0;t<inputs;++t) {
                need(std::scanf("%8x",&r[t])==1 && __builtin_popcount(r[t])==4,"expected four experts");
            }
            dual+=__builtin_popcount(r[0]&r[1]);
            unique+=__builtin_popcount(r[0]|r[1]);
        }
        char extra;
        need(std::scanf(" %c",&extra)==EOF,"unexpected expert masks");
        std::printf("{\"kind\":\"masks\",\"values\":[");
        for (int l=0;l<layers;++l)
            std::printf("%s[\"%08x\",\"%08x\"]",l?",":"",bits[l][0],bits[l][1]);
        std::puts("]}");
    }
    int at(int l,int t,int index) const {
        auto mask=bits[l][t];
        for (int i=0;i<index;++i) mask&=mask-1;
        need(mask!=0,"route index");
        return __builtin_ctz(mask);
    }
} routing;

struct Storage {''')
    text=text.replace("const int unique, sets, banks;","static constexpr int banks=matrices;")
    text=text[:text.index("    Storage(int count")] + r'''    Storage() : bytes(size_t(banks)*bank_bytes) {
        base=static_cast<char *>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        need(base!=MAP_FAILED,"matrix allocation");
        uint32_t seed=0x4152;
        // Populate one distinct matrix per active expert per projection.
        // Leave holes between selected expert IDs in the 32-expert bank.
        for (int j=0;j<matrices;++j) {
            const auto *mask=routing.bits[j/3];
            for (uint32_t used=mask[0]|mask[1];used;used&=used-1) {
                auto *w=reinterpret_cast<block_mxfp4 *>(base+j*bank_bytes+__builtin_ctz(used)*matrix);
                for (size_t i=0;i<matrix/17;++i) {
                    w[i].e=110+word(seed)%19;
                    for (int b=0;b<16;b+=4) {
                        const auto code=word(seed);
                        std::memcpy(w[i].qs+b,&code,4);
                    }
                }
            }
        }
''' + text[text.index("        need(!mprotect"):]
    text=text[:text.index("    int bank(")] + r'''    ggml_tensor *at(int j) const { return weights[j]; }
''' + text[text.index("    ~Storage()"):]
    text=text.replace("const int inputs, shared, scores;","const int inputs, scores;")
    text=text.replace("int n,int overlap,","int n,").replace("inputs(n), shared(overlap),","inputs(n),")
    text=text.replace("        std::vector<uint32_t> touched(s.banks);\n","")
    text=text.replace("s.offset(l)+(t && index>=shared ? fan+index-shared : index)","routing.at(l,t,index)")
    text=text[:text.index("                need(__builtin_popcount(mask_now)")] + r'''                need(mask_now==(routing.bits[l][0]|routing.bits[l][1]),"expert union");
''' + text[text.index("                y[j]=ggml_mul_mat_id"):]
    text=text.replace("const unsigned one=matrices*(fan*inputs-2*shared), two=matrices*shared;",
                      "const unsigned one=3*(routing.unique-routing.dual), two=3*routing.dual;")
    text=text.replace("int inputs,int shared,bool hot,int rounds,int reps","int inputs,int rounds,int reps")
    text=text.replace("Storage storage(inputs*fan-shared,hot);","routing.read(inputs);\n    Storage storage;")
    text=text.replace("Graph g(storage,inputs,shared,pool);","Graph g(storage,inputs,pool);")
    text=text[:text.index('        std::printf("{\\"kind\\":\\"shape')] + r'''        std::printf("{\"kind\":\"shape\",\"inputs\":%d,\"shared\":%u,"
                    "\"banks\":%d,\"distinct_bytes\":%zu}\n",inputs,routing.dual,
                    storage.banks,matrix*routing.unique*3);
''' + text[text.index("#ifdef COUNT_PANELS\n        need(rounds"):]
    text=text[:text.index("    need(argc==6")] + r'''    need(argc==4,"graph inputs rounds reps");
    const int n=std::atoi(argv[1]),rounds=std::atoi(argv[2]),reps=std::atoi(argv[3]);
    need((n==1 || n==2) && (rounds==0 || rounds==6 || rounds==12) &&
         reps>=0 && reps<=16 && reps%2==0,"parameters");
''' + text[text.index("    cpu_set_t set;",text.index("int main(")):]
    return text.replace("study(n,s,hot,rounds,reps);","study(n,rounds,reps);")


if __name__=="__main__":
    base,out = map(Path,sys.argv[1:])
    data = edited(base.read_bytes().decode("utf-8"))
    with out.open("xb") as f:
        f.write(data.encode("utf-8"))
    print("Generated",sha256(out.read_bytes()).hexdigest(),out)
