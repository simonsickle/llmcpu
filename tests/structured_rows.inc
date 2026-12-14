// Compare the selected output rows to an actual full ggml projection.
// Exercise gaps at both ends, a padded vocabulary and more workers than
// selected rows, then drop the plan and check the next ordinary request.
static void check_structured_rows() {
    constexpr int width=256, size=65536, rows=size+32;
    for (auto kind : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K}) for (int columns : {1,3,16}) {
        auto * weights = ggml_init({ggml_tensor_overhead()*2,nullptr,true});
        auto * w = ggml_new_tensor_2d(weights,kind,width,rows);
        auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(weights,ggml_backend_cpu_buffer_type());
        if (!buf) std::exit(2);
        // Repeat a small quantized panel, preserving actual weight
        // layouts while avoiding a second large floating-point matrix.
        std::vector<float> x(width*32);
        for (auto & v : x) v=float(int(rng()%11749)-5874)/2231.f;
        const size_t bytes = ggml_quantize_chunk(kind,x.data(),w->data,0,32,width,nullptr);
        if (bytes != w->nb[1]*32) std::exit(2);
        for (int i=32; i<rows; i+=32)
            std::memcpy(static_cast<char *>(w->data)+w->nb[1]*i,w->data,bytes);
        auto * ctx = ggml_init({8u<<20,nullptr,false});
        auto * input = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,columns);
        std::memcpy(input->data,x.data(),columns*width*sizeof(float));
        auto * out = ggml_mul_mat(ctx,w,input);
        const auto * y = static_cast<const float *>(out->data);
        auto * graph = ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,out);
        for (int n : {1,3,8}) {
            auto params = ggml_threadpool_params_default(n);
            auto * pool = ggml_threadpool_new(&params);
            auto plan = ggml_graph_plan(graph,n,pool);
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data = work.data();
            auto run = [&](const llmcpu_selection * selection) {
                llmcpu_verify_range scope{};
                if (columns>1) {
                    scope.tokens=columns;
                    scope.flags=15;
                }
                scope.selection=selection;
                llmcpu_set_verify(scope);
                if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) std::exit(2);
                llmcpu_set_verify({});
            };
            run(nullptr);
            std::vector<float> expected(y,y+rows*columns);
            for (std::vector<int32_t> ids : {std::vector<int32_t>{31}, {0,1,size-1},
                                            {7,12,15,23,30,3107,5641,23844,45136,65530}}) {
                // Neighboring columns use different sets. An unrestricted
                // final column must retain all rows at the same addresses.
                std::vector<llmcpu_selection> selected(columns);
                const int32_t other[]={0,73,82};
                for (int j=0; j<columns; ++j)
                    selected[j]=j%2==0 ? llmcpu_selection{w,ids.data(),int(ids.size()),size,true}
                                       : llmcpu_selection{w,other,3,size,true};
                if (columns>1) selected.back()={w,nullptr,rows,rows,true};
                run(selected.data());
                if (std::memcmp(expected.data(),y,expected.size()*sizeof(float))) std::exit(2);
                for (auto & plan : selected) plan.check=false;
                run(selected.data());
                for (int i=0;i<rows*columns;++i) {
                    const auto & plan=selected[i/rows];
                    const bool valid=!plan.ids || std::binary_search(plan.ids,plan.ids+plan.count,i%rows);
                    if (valid ? std::memcmp(expected.data()+i,y+i,sizeof(float)) != 0 : y[i]!=-INFINITY) {
                        std::fprintf(stderr,"Grammar row mismatch type=%s workers=%d row=%d active=%d count=%d first=%d expected=%.11g observed=%.11g\n",
                                     ggml_type_name(kind),n,i,int(valid),int(ids.size()),ids.front(),expected[i],y[i]);
                        std::exit(2);
                    }
                }
            }
            run(nullptr);
            if (std::memcmp(expected.data(),y,expected.size()*sizeof(float))) std::exit(2);
            ggml_threadpool_free(pool);
        }
        ggml_free(ctx);
        ggml_backend_buffer_free(buf);
        ggml_free(weights);
    }
    std::puts("Grammar-selected Q6_K and Q8_0 rows, 1/3/16 columns, masked gaps and subsequent full projections match.");
}
