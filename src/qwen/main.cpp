#ifdef WITH_LLAMA
#include "llama_reference.hpp"
using Target=qw::Reference;
#else
#include "engine.hpp"
using Target=qw::Engine;
#endif
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <sched.h>
#include <charconv>
#include <memory>
using namespace qw;

// OpenMP may see more vCPUs than the VM is allowed to run concurrently.
// Use the smaller allowance unless the caller explicitly requests a team.
static int available_threads() {
    int n=omp_get_num_procs();
    if (std::getenv("OMP_NUM_THREADS")) n=std::min(n,omp_get_max_threads());
    long long quota,period;
    std::ifstream cpu("/sys/fs/cgroup/cpu.max");
    if(cpu>>quota>>period && quota>0 && period>0)
        n=std::min(n,int((quota+period-1)/period));
    return std::clamp(n,1,256);
}
static int number(const string &s) {
    int v;
    auto [ptr,ec]=std::from_chars(s.data(),s.data()+s.size(),v);
    require(ec==std::errc{} && ptr==s.data()+s.size(),"Expected an integer");
    return v;
}
struct Options {
    string model,input,dump,draft;
    int speculate=3,branches=0,shortlist=0;
    float margin=0,confidence=0;
    bool separate_draft_kv=false,screen_head=false,shadow_head=false;
    int threads=available_threads(),steps=64,repeat=1,lookup=0,streams=1,group=24;
    bool single_math=false,batch_math=false,raw=false,huge=true,profile=false,stop=false,score=false,warm=true,serial=false;
    static float decimal(const string &v) {
        size_t pos;
        float x=std::stof(v,&pos);
        require(pos==v.size() && std::isfinite(x) && x>=0,"Expected a finite nonnegative decimal");
        return x;
    }
    Options(int argc,char **argv) {
        require(argc>=2,"Usage: qwen MODEL.gguf [--input token_ids.txt] [--steps N] "
                "[--threads N] [--draft PATH [--separate-draft-kv]] [--lookup 0..47] "
                "[--repeat N] [--profile] [--stop] [--screen-head | --shadow-head]");
        model=argv[1];
        for(int i=2;i<argc;i++) {
            string key=argv[i];
            auto value=[&]() {require(i+1<argc,"Missing option value");return string(argv[++i]);};
            if(key=="--input") input=value();
            else if(key=="--draft") draft=value();
            else if(key=="--separate-draft-kv") separate_draft_kv=true;
            else if(key=="--speculate") speculate=number(value());
            else if(key=="--branches") branches=number(value());
            else if(key=="--margin") margin=decimal(value());
            else if(key=="--confidence") confidence=decimal(value());
            else if(key=="--shortlist") shortlist=number(value());
            else if(key=="--steps") steps=number(value());
            else if(key=="--threads") threads=number(value());
            else if(key=="--repeat") repeat=number(value());
            else if(key=="--streams") streams=number(value());
            else if(key=="--lookup") lookup=number(value());
            else if(key=="--group") group=number(value());
            else if(key=="--dump") dump=value();
            else if(key=="--screen-head" || key=="--shadow-head") {
                require(!screen_head,"Choose only one head screening mode");
                screen_head=true;
                shadow_head=key=="--shadow-head";
            }
            else if(key=="--raw") raw=true;
            else if(key=="--single-math") single_math=true;
            else if(key=="--batch-math") batch_math=true;
            else if(key=="--stop") stop=true;
            else if(key=="--profile") profile=true;
            else if(key=="--score") score=true;
            else if(key=="--no-huge") huge=false;
            else if(key=="--no-warmup") warm=false;
            else if(key=="--serial") serial=true;
            else throw std::runtime_error("Unknown argument "+key);
        }
        require((!shortlist && !confidence) || (!draft.empty() && shortlist>=0 &&
                shortlist<=151936 && confidence<=1 && (!confidence || (margin>0 && branches))),
                "Shortlists require a draft. A confidence in (0,1] also needs alternate branches");
        require(branches>=0 && branches<=3 && (!branches || (!draft.empty() && margin>0)),
                "--branches requires a draft and a positive margin");
        require(!separate_draft_kv || !draft.empty(),"--separate-draft-kv requires a draft");
        require(draft.empty() || (streams==1 && !score && speculate>=1 && speculate<lanes),
                "Drafting uses one stream and 1-5 proposals");
        require(threads>=1 && threads<=256 && steps>=1 && steps<=32768 && repeat>=1 &&
                streams>=1 && streams<=max_batch && group>=1 && group<=(batch_math?512:max_batch) &&
                lookup>=0 && lookup<max_batch,"Invalid thread, step, stream, group or lookup count");
        require(!batch_math || (score && !serial && !single_math),"--batch-math is for grouped scoring");
        require(streams==1 || (!lookup && !score && !stop),"Use fixed-length decoding with multiple streams");
        require(dump.empty() || (score && repeat==1),"--dump requires --score and one trial");
        require(!score || !lookup,"Scoring and speculation cannot be combined");
#if defined(QW_AVX2) || defined(WITH_LLAMA) || defined(CHECK_BATCH_VERIFIER)
        require(!screen_head,"Head screening needs the standalone AVX-512 BF16 runner");
#endif
        require(!screen_head || (!score && !raw && draft.empty() && !lookup && streams==1),
                "Head screening requires direct single-stream greedy decoding");
    }
};
static vector<vector<int>> prompts(const Options &o) {
    vector<vector<int>> v;
    if (o.input.empty()) {
        for(int i=0;i<o.streams;i++) v.push_back({i?1000+i:151643});
    } else {
        std::ifstream file(o.input);
        require(bool(file),"Cannot open input token IDs");
        string line;
        while(std::getline(file,line)){
            std::istringstream is(line);
            vector<int> ids;
            for(string token;is>>token;){
                int id=number(token);
                require(id>=0 && id<151936,"Bad token ID");
                ids.push_back(id);
            }
            require(is.eof() && !ids.empty() && ids.size()<=32768,"Invalid token sequence");
            v.push_back(std::move(ids));
        }
    }
    require(!v.empty(),"No inputs");
    if(o.streams>1){
        require(int(v.size())==o.streams,"Need one input per stream");
        for(auto &s:v) require(s.size()==v.front().size(),"Use equal input lengths for streams");
    }
    return v;
}

static int argmax(const float *x,int n){
#ifdef QW_AVX2
    auto m=_mm256_set1_ps(-INFINITY);
    for(int i=0;i<n;i+=8) m=_mm256_max_ps(m,_mm256_loadu_ps(x+i));
    alignas(32) float values[8]; _mm256_store_ps(values,m);
    auto top=_mm256_set1_ps(*std::max_element(values,values+8));
    for(int i=0;i<n;i+=8) {
        int mask=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x+i),top,_CMP_EQ_OQ));
        if(mask) return i+__builtin_ctz(mask);
    }
#else
    __m512 m=_mm512_set1_ps(-INFINITY);
    for(int i=0;i<n;i+=16) m=_mm512_max_ps(m,_mm512_loadu_ps(x+i));
    float top=_mm512_reduce_max_ps(m);
    for(int i=0;i<n;i+=16){
        auto mask=_mm512_cmpeq_ps_mask(_mm512_loadu_ps(x+i),_mm512_set1_ps(top));
        if(mask) return i+__builtin_ctz(mask);
    }
#endif
    throw std::runtime_error("Nonfinite logits");
}
static void ids_json(const vector<int> &ids) {
    std::cout<<"[";
    for(size_t i=0;i<ids.size();i++) std::cout<<(i?",":"")<<ids[i];
    std::cout<<"]";
}

// Predict a continuation using only the already available prefix. The decoder
// accepts tokens until the first mismatch, including the correct replacement.
static int propose(const vector<int> &ids,Request *r,int limit) {
    int n=int(ids.size());
    int best=1, index=0;
    for(int i=n-2;i>=1;i--) {
        if(ids[i]!=ids.back()) continue;
        int len=1;
        while(len<32 && len<=i && ids[i-len]==ids[n-1-len]) len++;
        if(len>best){best=len;index=i+1;}
        if(best==32) break;
    }
    if (!index) return 0;
    int k=std::min(limit,n-index);
    for(int j=0;j<k;j++) r[j+1]={ids[index+j],n+j,0};
    return k;
}

// A draft may lag behind after a full acceptance or an n-gram proposal.
// Fill any gap with already committed tokens, then autoregress locally.
// The first proposal requires logits for just the final committed position.
static int suggest(Engine &draft,const vector<int>& ids,Request *r,int max_new,
                   int &cursor,float margin,int branches,int &side_count,float cutoff) {
    if(!max_new) return 0;
    const int n=int(ids.size());
    // The verifier has committed exactly [0,n-1). A shared draft writes
    // only the unsampled tail. The next target pass regenerates every one
    // of these KV rows before attention, including any rejected guesses.
    cursor=draft.shared_prefix?n-1:std::min(cursor,n-1);
    Request fill[max_batch];
    while(n-cursor>max_batch){
        for(int i=0;i<max_batch;i++) fill[i]={ids[cursor+i],cursor+i,0};
        draft.evaluate(fill,max_batch,false);
        cursor+=max_batch;
    }
    int batch=n-cursor;
    for(int i=0;i<batch;i++) fill[i]={ids[cursor+i],cursor+i,0};
    draft.evaluate(fill,batch);
    cursor=n;
    Request alternates[lanes];
    float confidence=1;
    int depth=0;
    for(int j=0;j<max_new;j++){
        if(j){
            draft.evaluate(r+j,1);
            cursor++;
        }
        auto y=draft.row(0);
        int id=argmax(y,draft.vocab);
        r[j+1]={id,n+j,0};
        depth=j+1;
        if (margin>0 && (branches || j+1<max_new)) {
            // If there is little separation between candidates, spend spare
            // lanes on alternative leaves. Each attends only to its own path.
            struct Candidate {float score=-INFINITY; int id=-1;};
            Candidate next[3];
#ifdef QW_AVX2
            auto threshold=_mm256_set1_ps(y[id]-margin);
            for(int i=0;i<draft.vocab;i+=8){
                unsigned mask=_mm256_movemask_ps(_mm256_cmp_ps(threshold,_mm256_loadu_ps(y+i),_CMP_LT_OQ));
#else
            __m512 threshold=_mm512_set1_ps(y[id]-margin);
            for(int i=0;i<draft.vocab;i+=16){
                unsigned mask=_mm512_cmplt_ps_mask(threshold,_mm512_loadu_ps(y+i));
#endif
                while(mask) {
                    int k=i+__builtin_ctz(mask); mask&=mask-1;
                    if(k==id) continue;
                    Candidate c{y[k],k};
                    for(auto &q:next) if(c.score>q.score) std::swap(c,q);
                }
            }
            if(next[0].id>=0) {
                // Lower the remaining confidence when alternatives are close.
                // A side slot may attach to any earlier position on the path.
                float denom=1;
                for(int a=0;a<branches && next[a].id>=0;a++) {
                    denom+=std::exp(next[a].score-y[id]);
                    if(depth+1+side_count<lanes) {
                        alternates[side_count]={next[a].id,n+j,0,side_count};
                        side_count++;
                    }
                }
                confidence/=denom;
                if(!cutoff || confidence<cutoff) break;
            }
        }
        if(depth+1+side_count==lanes) break;
    }
    for(int i=0;i<side_count;i++) r[depth+1+i]=alternates[i];
    return depth;
}

static void generate(Target &e,const Options &o,vector<vector<int>> ids,int trial,Engine *draft) {
    int cursor=0,draft_steps=0,leaves=0,hits=0;
    if(draft) {
        draft->clear();
        draft->start_draft(o.shortlist,ids[0]);
    }
    e.clear();
    int prefix=ids[0].size();
    int emitted=0,passes=0,drafts=0,accepted=0;
    bool stop=false;
    auto eos=[&](int id){return o.stop && (e.vocab==32000?id==2:id==151645 || id==151643);};
    Request r[512];
    double begin=omp_get_wtime();
    int prefill=o.serial?1:o.group;
#ifdef WITH_LLAMA
    prefill=o.serial || o.single_math?1:512;
#endif
    // Leave the final prompt token for the first sampled step.
    for(int s=0;s<o.streams;s++) for(int pos=0;pos<prefix-1;){
        // Match the arithmetic in the native 512-token prompt batches,
        // even when physically processing them in smaller groups.
        int remaining=prefix-1-pos;
        int ref=std::min(512,remaining+pos%512);
        int n=std::min(prefill,ref-pos%512);
        for(int j=0;j<n;j++) r[j]={ids[s][pos+j],pos+j,s};
        e.evaluate(r,n,false,o.serial || o.single_math?1:ref);
        pos+=n;
    }
    double t=omp_get_wtime();
    while(emitted<o.steps && !stop) {
        for(int s=0;s<o.streams;s++)
            r[s]={ids[s].back(),int(ids[s].size())-1,s};
        int n=o.lookup?1+propose(ids[0],r,std::min(o.steps-emitted-1,o.lookup)):o.streams;
        int side=0;
        if(draft && n==1){
            n=1+suggest(*draft,ids[0],r,std::min(o.steps-emitted-1,o.speculate),cursor,o.margin,o.branches,side,o.confidence);
            draft_steps+=n-1;
        }
#ifdef CHECK_BATCH_VERIFIER
        // Test only. llama.cpp batches candidates with GEMM. Independently
        // reproduce that arithmetic to validate its alternate-sequence adapter.
        e.evaluate(r,n+side,true,n+side);
#elif defined(QW_AVX2) || defined(WITH_LLAMA)
        e.evaluate(r,n+side);
#else
        // Scoring, warm-up and verification always request complete logits.
        e.evaluate(r,n+side,true,1,o.screen_head?Engine::Output::greedy:Engine::Output::full);
#endif
        leaves+=side;
        passes++;
        if(o.streams>1){
            for(int s=0;s<n;s++) ids[s].push_back(argmax(e.row(s),e.vocab));
            emitted++;
        } else {
            drafts+=n-1;
            for(int j=0;j<n;j++){
                int predicted=argmax(e.row(j),e.vocab);
                ids[0].push_back(predicted);
                emitted++;
                stop=eos(predicted);
                if(j+1<n && (stop || predicted!=r[j+1].id)){
                    // An alternate may replace a draft token that has already
                    // populated the draft cache. Recompute from that point.
                    cursor=std::min(cursor,r[j+1].pos);
                    if(!stop) {
                        for(int a=n;a<n+side;a++) if(r[a].pos==r[j+1].pos && r[a].id==predicted) {
                            e.commit(r[a]);
                            int bonus=argmax(e.row(a),e.vocab);
                            ids[0].push_back(bonus);
                            hits++; emitted++;
                            stop=eos(bonus);
                            break;
                        }
                    }
                    e.rewind(int(ids[0].size())-1);
                    break;
                }
                if(j+1<n) accepted++;
            }
        }
    }
    double end=omp_get_wtime();
    std::cout<<"{\"trial\":"<<trial<<",\"prompt_tokens\":"<<prefix
             <<",\"generated\":"<<emitted<<",\"streams\":"<<o.streams
             <<",\"prefill_s\":"<<t-begin<<",\"decode_s\":"<<end-t
             <<",\"tps\":"<<emitted*o.streams/(end-t)<<",\"passes\":"<<passes
             <<",\"leaves\":"<<leaves<<",\"hits\":"<<hits
             <<",\"draft_model_tokens\":"<<draft_steps<<",\"drafts\":"<<drafts<<",\"accepted\":"<<accepted<<",\"outputs\":[";
    for(int s=0;s<o.streams;s++){
        if(s)std::cout<<",";
        ids_json(vector<int>(ids[s].begin()+prefix,ids[s].end()));
    }
    std::cout<<"]}"<<std::endl;
#ifndef WITH_LLAMA
    if(o.profile) e.profile.print();
#endif
}

static void score(Target &e,const Options &o,const vector<int>& ids,std::ofstream &dump){
    e.clear();
    require(ids.size()>1,"Need targets for scoring");
    int correct=0, n=ids.size()-1;
    double nll=0;
    vector<int> predictions;
    for(int pos=0;pos<n;){
        int ref=o.serial?1:std::min(n-pos+pos%o.group,o.group);
        int batch=o.serial?1:ref-pos%o.group;
#ifndef WITH_LLAMA
        batch=std::min(batch,max_batch);
#endif
        Request r[512];
        for(int b=0;b<batch;b++) r[b]={ids[pos+b],pos+b,0};
        e.evaluate(r,batch,true,o.batch_math?ref:1);
        for(int b=0;b<batch;b++){
            auto x=e.row(b);
            int target=ids[pos+b+1], top=argmax(x,e.vocab);
            predictions.push_back(top);
            correct+=top==target;
            double sum=0;
            for(int j=0;j<e.vocab;j++) sum+=std::exp(double(x[j])-x[top]);
            nll+=std::log(sum)+x[top]-x[target];
            if(dump.is_open()) dump.write(reinterpret_cast<const char *>(x),e.vocab*4);
        }
        pos+=batch;
    }
    require(std::isfinite(nll),"Nonfinite loss");
    std::cout<<"{\"positions\":"<<n<<",\"correct\":"<<correct<<",\"nll\":"<<nll
             <<",\"ppl\":"<<std::exp(nll/n)<<",\"top\":";
    ids_json(predictions);
    std::cout<<"}"<<std::endl;
}
int main(int argc,char **argv) try {
    Options o(argc,argv);
    auto sequences=prompts(o);
    int cap=0;
    for(auto &p:sequences) cap=std::max(cap,int(p.size())+(o.score?0:o.steps-1));
    require(cap<=32768 && cap*o.streams<=65536,"Exceeded context capacity");
#ifdef QW_AVX2
    require(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
            __builtin_cpu_supports("f16c"),"This build needs AVX2, FMA and F16C");
    std::fprintf(stderr,"simd=avx2 draft=%s\n",has_avx_vnni()?"avx-vnni":"avx2");
#else
    require(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("avx512bf16"),"This build needs AVX-512 BF16, DQ, VL and BW");
    require(o.draft.empty() || __builtin_cpu_supports("avx512vnni"),"INT4 drafts need VNNI");
    require(!o.screen_head || __builtin_cpu_supports("avx512vnni"),"Head screening requires AVX-512 VNNI");
#endif
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    vector<int> worker(o.threads,-1);
    #pragma omp parallel
    worker[omp_get_thread_num()]=sched_getcpu();
    require(worker.back()>=0,"Requested thread count exceeds available OpenMP team");
    if(o.profile) {
        std::cerr<<"initial_worker_cpus";
        for(int i:worker) std::cerr<<" "<<i;
        std::cerr<<"\n";
    }
    double start=omp_get_wtime();
#ifdef WITH_LLAMA
    Target e(o.model.c_str(),cap,o.streams,o.branches>0);
#elif defined(QW_AVX2)
    Target e(o.model.c_str(),cap,o.streams,!o.raw,o.huge);
#else
    const auto head=o.screen_head && !o.shadow_head?Engine::Output::greedy:Engine::Output::full;
    Target e(o.model.c_str(),cap,o.streams,!o.raw,o.huge,false,nullptr,head);
    if(o.shadow_head) e.enable_screen(true,o.huge);
#endif
    std::unique_ptr<Engine> draft;
    if (!o.draft.empty()){
        const Engine *verifier=nullptr;
#if !defined(WITH_LLAMA) && !defined(CHECK_BATCH_VERIFIER)
        if(!o.separate_draft_kv) verifier=&e;
#endif
        draft=std::make_unique<Engine>(o.draft.c_str(),cap,1,false,o.huge,true,verifier);
        if(o.profile) std::fprintf(stderr,"draft_kv=%s\n",draft->shared_prefix?"verified-prefix":"separate");
        require(draft->vocab==e.vocab,"Expected identical token vocabularies");
    }
    require(e.vocab==151936 || e.vocab==32000,"Unexpected vocabulary size");
    if(o.input.empty() && e.vocab==32000) sequences.front()[0]=1;
    for(const auto &s:sequences) for(int id:s) require(id<e.vocab,"Token outside vocabulary");
    e.timing=o.profile;
    std::fprintf(stderr,"threads=%d context=%d setup_s=%.4f ",o.threads,cap,omp_get_wtime()-start);
#ifdef WITH_LLAMA
    std::fprintf(stderr,"backend=llama.cpp\n");
#else
    std::fprintf(stderr,"backend=%s body_bytes=%zu vocab_bytes=%zu\n",
                 o.raw?"bf16":"lossless",e.body_bytes,e.classifier.bytes);
#endif
    std::ofstream dump;
    if(!o.dump.empty()) {
        dump.exceptions(std::ios::badbit|std::ios::failbit);
        dump.open(o.dump,std::ios::binary);
    }
    std::cout<<std::setprecision(10);
    if(o.warm) {
        Request r{sequences[0][0],0,0}; e.evaluate(&r,1);
    }
    for(int rep=0;rep<o.repeat;rep++){
        if(o.streams>1) generate(e,o,sequences,rep+1,draft.get());
        else for(auto &p:sequences){
            if(o.score) score(e,o,p,dump);
            else generate(e,o,{p},rep+1,draft.get());
        }
    }
#if !defined(QW_AVX2) && !defined(WITH_LLAMA)
    if(e.screen) {
        const auto &s=*e.screen;
        std::fprintf(stderr,"screen_rows=%zu screen_kept=%zu screen_errors=%zu screen_fallbacks=%zu\n"
                            "screen_checked=%zu\n",s.screened,s.kept,s.errors,s.fallbacks,s.checked);
    }
#endif
    if(dump.is_open()) dump.close();
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"error: %s\n",e.what()); return 1;
}
