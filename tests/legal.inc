#include "legal.hpp"

// Compare the proof with exhaustive greedy search on the same legal
// mask. Include sparse projections, a missing residue class, partial
// final vectors, clustered high scores and ties at the cutoff.
static void check_legal_choices() {
    std::mt19937 random(882891);
    int picked=0, fallback=0;
    auto run=[&](const std::vector<float> & x, const std::vector<uint8_t> & allowed) {
        auto choice=llmcpu::legal_choice(int(x.size()),x.data(),[&](llama_token_data_array & set) {
            for (size_t i=0; i<set.size; ++i) {
                auto & item=set.data[i];
                GGML_ASSERT(item.id>=0 && item.id<int(x.size()) && item.logit==x[item.id]);
                if (!allowed[item.id]) item.logit=-INFINITY;
            }
        });
        if (choice.id<0) { ++fallback; return choice; }
        ++picked;
        GGML_ASSERT(choice.checked>=1 && choice.checked<=287 && allowed[choice.id]);
        for (int i=0; i<int(x.size()); ++i)
            if (allowed[i] && i!=choice.id) GGML_ASSERT(x[i]<x[choice.id]);
        return choice;
    };
    for (int n : {32,33,63,64,65,255,256,257,200058,248320}) {
        std::vector<float> x(n);
        std::vector<uint8_t> legal(n);
        for (int r=0; r<(n>256?32:128); ++r) {
            for (int i=0; i<n; ++i) {
                x[i]=r%4==1 && i%32==3 ? -INFINITY : float(int(random()%10000000)-5000000);
                legal[i]=(random()%(1+r%51))==0;
            }
            if (r%4==2) {
                std::fill(x.begin(),x.end(),-INFINITY);
                x[n-1]=41.f; x[2]=38.f; legal[n-1]=0; legal[2]=1;
                GGML_ASSERT(run(x,legal).id==2);
                continue;
            }
            if (r%4==3) {
                x[n-1]=x[0]=10000000.f; legal[0]=legal[n-1]=1;
                GGML_ASSERT(run(x,legal).id<0);
                continue;
            }
            run(x,legal);
        }
        std::fill(x.begin(),x.end(),-INFINITY);
        std::fill(legal.begin(),legal.end(),1);
        x[n-1]=-0.f;
        GGML_ASSERT(run(x,legal).id==n-1);
        for (int bad : {0,17,n-1}) {
            for (float value : {NAN,INFINITY}) {
                x[bad]=value;
                GGML_ASSERT(run(x,legal).id<0);
            }
            x[bad]=-INFINITY;
        }
        GGML_ASSERT(run(x,legal).id<0);
    }
    // At equal logits, include the entire cutoff plateau or fall back.
    std::vector<float> x(288,1.f);
    std::vector<uint8_t> bit(288,0);
    bit[0]=1;
    GGML_ASSERT(run(x,bit).id<0);
    std::fill(x.begin()+256,x.end(),0.f);
    GGML_ASSERT(run(x,bit).id==0);
    std::fill(bit.begin(),bit.end(),0);
    bit[287]=1;
    GGML_ASSERT(run(x,bit).id<0);
    auto changed=llmcpu::legal_choice(288,x.data(),[](llama_token_data_array & list) {
        list.data[0].logit+=1.f;
    });
    GGML_ASSERT(changed.id<0 && picked>0 && fallback>0);
    std::printf("AVX2 grammar selection, %d certified winners and %d safe fallbacks passed.\n",picked,fallback);
}
