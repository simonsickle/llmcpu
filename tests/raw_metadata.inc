#include "raw_metadata.hpp"

static void check_raw_metadata() {
    auto check=[](bool ok) {
        if (!ok) {
            std::fputs("Mapped metadata priority test failed.\n",stderr);
            std::exit(2);
        }
    };
    using Plan=llmcpu::RawMetadata;
    // No physical tensor allocation. PROT_NONE also catches any accidental
    // data copy or dereference while inspecting ggml shape descriptors.
    constexpr size_t mapped=152u<<20;
    auto * p=static_cast<char *>(mmap(nullptr,mapped,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
    check(p!=MAP_FAILED);
    auto * buf=ggml_backend_cpu_buffer_from_ptr(p,mapped);
    check(buf);
    ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::array<ggml_tensor,73> ts{};
    std::vector<ggml_tensor *> direct;
    struct Span { const void * addr; size_t size; };
    std::vector<Span> dense={{p,128}};
    size_t offset=32;
    for (int i=0;i<72;++i) {
        auto & t=ts[i];
        t.type=GGML_TYPE_F32;
        t.buffer=buf;
        t.data=p+offset;
        t.ne[0]=i%3==1 ? 32 : 2880;
        t.ne[1]=i%3==2 ? 32 : 1;
        t.ne[2]=t.ne[3]=1;
        t.nb[0]=4; t.nb[1]=size_t(t.ne[0])*4; t.nb[2]=t.nb[3]=t.nb[1]*size_t(t.ne[1]);
        const auto * suffix=i%3==0 ? "post_attention_norm.weight" :
                            i%3==1 ? "ffn_gate_inp.bias" : "ffn_gate_inp.weight";
        std::snprintf(t.name,sizeof(t.name),"blk.%d.%s",i/3,suffix);
        direct.push_back(&t);
        if (i%3==2) dense.push_back({t.data,t.nb[2]});
        offset+=t.nb[2];
    }
    auto & marker=ts[72];
    marker.buffer=buf; marker.type=GGML_TYPE_MXFP4; marker.data=p+offset;
    marker.ne[0]=marker.ne[1]=2880; marker.ne[2]=32; marker.ne[3]=1;
    marker.nb[0]=17; marker.nb[1]=1530; marker.nb[2]=4406400; marker.nb[3]=4406400*32;
    ggml_set_name(&marker,"blk.0.ffn_gate_exps.weight");
    direct.push_back(&marker);
    std::reverse(direct.begin(),direct.end());
    Plan plan;
    check(plan.collect(direct) && plan.tensors==72 && plan.logical==9126912);
    uintptr_t next=uintptr_t(p);
    auto advise=[&](uintptr_t addr,size_t length) {
        check(addr==next && length && length<=Plan::gate_bytes+4095);
        next=addr+((length+4095)/4096)*4096;
        return true;
    };
    auto cold=[](uintptr_t,size_t){ return 0; };
    check(plan.submit(cold,advise));
    check(plan.sent==plan.pages && plan.pages==(offset+4095)/4096 && next==uintptr_t(p)+plan.pages*4096);
    check(plan.remove_gates(dense) && dense.size()==1 && dense[0].size==128);
    Plan warm;
    check(warm.collect(direct));
    check(warm.submit([](uintptr_t,size_t bytes){return int((bytes+4095)/4096);},advise));
    check(!warm.sent && !warm.calls && warm.pages==plan.pages);
    Plan bad;
    check(bad.collect(direct));
    check(!bad.submit([](uintptr_t,size_t){return -1;},advise) && !bad.sent);
    check(!bad.submit(cold,[](uintptr_t,size_t){return false;}) && !bad.sent);
    check(!bad.remove_gates(dense) && dense.size()==1);
    direct.push_back(&ts[1]);
    check(!Plan().collect(direct));
    direct.pop_back();
    std::swap(ts[0].data,ts[1].data);
    check(!Plan().collect(direct));
    std::swap(ts[0].data,ts[1].data);
    ts[0].view_src=&ts[1];
    check(!Plan().collect(direct));
    ts[0].view_src=nullptr;
    direct.pop_back();
    check(!Plan().collect(direct));
    ggml_backend_buffer_free(buf);
    check(!munmap(p,mapped));
}
