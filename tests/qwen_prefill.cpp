// Real-checkpoint A/B inside one engine. Treat a full logits-producing
// prefill of each chunk as the control, then repeat without prefill logits.
#include "engine.hpp"
#include <cstdio>
#include <fstream>
#include <string>
using namespace qw;
int main(int argc,char **argv) {
    if(argc<3 || argc>4 || (argc==4 && std::string(argv[3])!="draft")) {
        std::fprintf(stderr,"Usage: %s model.gguf ids.txt [draft]\n",argv[0]);
        return 1;
    }
    const bool draft=argc==4;
    omp_set_dynamic(0);
    std::ifstream input(argv[2]);
    int ids[129];
    for(auto &id:ids) require(bool(input>>id),"Need 129 IDs");
    Engine e(argv[1],129,1,!draft,true,draft);
    auto &k=e.context->keys;
    auto &v=e.context->values;
    for(int len:{1,16,48,64,128}) {
        vector<uint16_t> old_k,old_v;
        vector<float> old_logits;
        for(bool full:{true,false}) {
            std::fill(k.begin(),k.end(),0x7e00);
            std::fill(v.begin(),v.end(),0x7e00);
            for(int i=0;i<len;i+=max_batch) {
                int count=std::min(len-i,max_batch);
                Request r[max_batch];
                for(int j=0;j<count;j++) r[j]={ids[i+j],i+j,0};
                e.evaluate(r,count,full,len);
            }
            if(full) {
                old_k=k;
                old_v=v;
            } else require(old_k==k && old_v==v,"Prompt KV differs");
            Request last{ids[len],len,0};
            e.evaluate(&last,1,true,1);
            auto logits=e.row(0);
            for(int j=0;j<e.vocab;j++) require(std::isfinite(logits[j]),"Invalid logits");
            if(full) old_logits.assign(logits,logits+e.vocab);
            else require(!std::memcmp(old_logits.data(),logits,e.vocab*sizeof(float)),"Logits differ");
        }
        std::printf("full cache and %d next-token logits identical at length %d\n",e.vocab,len);
    }
}
