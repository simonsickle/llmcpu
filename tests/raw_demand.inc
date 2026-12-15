#include "raw_demand.hpp"
#ifdef __linux__
#include "raw_lookahead.inc"
#endif

// No OS hints or files. Simulate CPU_Mapped buffers covering two different
// GGUF regions, neither of which needs to start on a page boundary.
static void check_raw_demand() {
#ifdef __linux__
    check_raw_lookahead();
#endif
    auto check=[](bool ok) {
        if (!ok) {
            std::fputs("Raw GGUF demand check failed.\n",stderr);
            std::exit(2);
        }
    };
    constexpr size_t page=4096, chunk=2u<<20;
    unsigned pieces=0;
    check(llmcpu::raw_page_runs(16*page+32,chunk+120,page,[&](uintptr_t addr,size_t bytes,size_t real) {
        check(addr==16*page+chunk*pieces && addr%page==0 && bytes<=chunk);
        check(pieces ? (bytes==152 && real==152) : (bytes==chunk && real==chunk-32));
        ++pieces;
        return true;
    }));
    check(pieces==2);
    auto never=[](uintptr_t,size_t,size_t)->bool { std::exit(2); };
    check(!llmcpu::raw_page_runs(UINTPTR_MAX-7,8,page,never));
    check(!llmcpu::raw_page_runs(16*page,32,0,never));
    check(!llmcpu::raw_page_runs(16*page,0,page,never));

    alignas(64) static unsigned char data[8192];
    auto * a=ggml_backend_cpu_buffer_from_ptr(data+64,2048);
    auto * b=ggml_backend_cpu_buffer_from_ptr(data+4096+64,2048);
    check(a && b);
    ggml_backend_buffer_set_usage(a,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(b,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto tensor=[](ggml_backend_buffer_t buffer, size_t offset, const char * name) {
        ggml_tensor w{};
        w.buffer=buffer;
        w.type=GGML_TYPE_F32;
        w.data=static_cast<unsigned char *>(ggml_backend_buffer_get_base(buffer))+offset;
        w.ne[0]=16; w.ne[1]=2; w.ne[2]=4; w.ne[3]=1;
        w.nb[0]=4; w.nb[1]=64; w.nb[2]=128; w.nb[3]=512;
        ggml_set_name(&w,name);
        return w;
    };
    auto up=tensor(a,32,"blk.0.ffn_up_exps.weight");
    auto gate=tensor(b,32,"blk.0.ffn_gate_exps.weight");
    auto down=tensor(b,1536,"blk.0.ffn_down_exps.weight"); // reaches the last byte
    auto joined=tensor(a,1024,"blk.1.ffn_gate_up_exps.weight");
    auto other=tensor(b,576,"blk.1.ffn_down_exps.weight");
    struct Layer {
        const ggml_tensor * ffn_gate_up_exps, * ffn_up_exps, * ffn_gate_exps, * ffn_down_exps;
    };
    const std::vector<Layer> model={{nullptr,&up,&gate,&down},{&joined,nullptr,nullptr,&other}};
    using Graph=llmcpu::RawDemand<Layer>;
    const int64_t active[]={1,2,0,1}, changed[]={0,0,1,0}, invalid[]={-1,1,1,1};
    std::vector<std::pair<uintptr_t,size_t>> requests;
    auto issue=[&](const llmcpu::RawRuns & group) {
        return group.each([&](uintptr_t ptr,size_t bytes) {
            requests.emplace_back(ptr,bytes);
            return true;
        });
    };
    check(!Graph::current);
    {
        Graph graph(model);
        check(Graph::current==&graph);
        {
            Graph nested(model);
            check(Graph::current==&nested);
            std::thread worker([&] { check(!Graph::current); });
            worker.join();
        }
        check(Graph::current==&graph);
        check(graph.select(&gate,active,4,issue) && requests.size()==6);
        size_t pos=0;
        for (const auto * w : {&gate,&up,&down}) {
            check(requests[pos].first==uintptr_t(w->data) && requests[pos].second==256);
            check(requests[pos+1].first==uintptr_t(w->data)+384 && requests[pos+1].second==128);
            pos+=2;
        }
        check(graph.select(&up,active,4,issue) && graph.select(&down,active,4,issue));
        check(requests.size()==6 && graph.routes==1 && graph.projections==3);
        check(graph.select(&down,active,4,issue) && requests.size()==12); // same bank revisited
        check(graph.select(&up,changed,4,issue) && requests.size()==15);
        check(graph.select(&joined,active,4,issue) && requests.size()==19);
        check(graph.select(&other,active,4,issue) && requests.size()==19);
        check(graph.routes==4 && graph.projections==11);
        // Invalid sibling metadata must reject the whole visit before any hint.
        const auto saved=down;
        down.data=static_cast<unsigned char *>(down.data)+1;
        check(!graph.select(&gate,active,4,issue));
        down=saved;
        down.view_src=&up;
        check(!graph.select(&up,active,4,issue));
        down=saved;
        ggml_backend_buffer_set_usage(b,GGML_BACKEND_BUFFER_USAGE_ANY);
        check(!graph.select(&up,active,4,issue));
        ggml_backend_buffer_set_usage(b,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto alias=up;
        check(!graph.select(&alias,active,4,issue));
        ggml_set_name(&alias,"blk.9999999999999999999999999.ffn_up_exps.weight");
        check(!graph.select(&alias,active,4,issue));
        check(!graph.select(&gate,invalid,4,issue) && !graph.select(&gate,active,1025,issue));
        check(!graph.select(&gate,active,4,[](const llmcpu::RawRuns &) { return false; }));
        check(requests.size()==19);
        check(graph.select(&gate,active,4,issue) && requests.size()==25);
    }
    check(!Graph::current);
    ggml_backend_buffer_free(a);
    ggml_backend_buffer_free(b);
    std::puts("Raw GGUF demand grouping, bounds, page alignment and owner scopes passed.");
}
