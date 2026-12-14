extern "C" bool llmcpu_qsa_strip(ggml_tensor *, int, int, int);
extern "C" uint64_t llmcpu_qsa_visible(int, uint32_t *, const void *, size_t);

static void check_cache_attention(bool benchmark) {
#ifdef _WIN32
    _putenv_s("LLMCPU_GROUPED_KV","1");
#else
    setenv("LLMCPU_GROUPED_KV","1",1);
#endif
    constexpr int streams=2, tokens=8, heads=16, width=256;
    std::mt19937 rng(191354);
    for (int pass=0; pass<128; ++pass) {
        uint16_t masks[8][35];
        uint32_t expected[8]{}, got[8], live=0;
        for (int t=0;t<8;++t) {
            for (int i=0;i<32;++i) {
                const bool use=rng()%3!=0;
                masks[t][i+1]=use ? 0 : 0xfc00;
                expected[t]|=uint32_t(use)<<i;
            }
            live|=expected[t];
        }
        if (llmcpu_qsa_visible(8,got,masks[0]+1,sizeof(masks[0]))!=live ||
                std::memcmp(expected,got,sizeof got)) std::exit(2);
        masks[pass%8][pass%32+1]=pass%2 ? 0x8000 : 0x3400;
        if (!(llmcpu_qsa_visible(8,got,masks[0]+1,sizeof(masks[0]))>>32)) std::exit(2);
    }
    auto options=ggml_threadpool_params_default(1);
    auto * pool=ggml_threadpool_new(&options);
    int cases=0;
    for (int length : {256,768,2048,4352}) {
        if (!benchmark && length!=256) continue;
        auto * ctx=ggml_init({40u<<20,nullptr,false});
        auto * empty=ggml_new_graph_custom(ctx,8,false);
        auto plan=ggml_graph_plan(empty,1,pool);
        if (ggml_graph_compute(empty,&plan)!=GGML_STATUS_SUCCESS) std::exit(2);
        auto * q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,width,tokens,heads,streams);
        auto * k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,2,length);
        auto * v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,2,length);
        auto * mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,length,tokens,1,streams);
        auto * rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,length,streams);
        auto value=[&] {return float(int(rng()%2003)-1001)/719.f;};
        for (int i=0;i<ggml_nelements(q);++i) static_cast<float *>(q->data)[i]=value();
        for (auto * x : {k,v}) {
            for (int i=0;i<ggml_nelements(x);++i) static_cast<ggml_fp16_t *>(x->data)[i]=ggml_fp32_to_fp16(value());
            std::swap(x->ne[1],x->ne[2]);
            std::swap(x->nb[1],x->nb[2]);
        }
        auto * y=ggml_flash_attn_ext_rows(ctx,q,k,v,mask,rows,.0625f,0,0);
        std::vector<float> work(32768);
        ggml_compute_params params{};
        params.threadpool=pool;
        params.nth=1;
        params.wdata=work.data();
        params.wsize=work.size()*sizeof(float);
        const int count=int(ggml_nelements(y));
        auto * out=static_cast<float *>(y->data);
        for (int mode : {0,1,2,3}) {
            for (int s=0;s<streams;++s) for (int i=0;i<length;++i) {
                auto & cell=static_cast<int32_t *>(rows->data)[s*length+i];
                cell=mode==1 ? int(rng()%length) : i;
                if (mode==2 && i%11==0) cell=-1;
                for (int t=0;t<tokens;++t) {
                    const bool skip=mode==3 || (mode==1 && ((t==4 && !s) || rng()%4==0)) ||
                                    i>=length*(s+1)/streams-8+t;
                    static_cast<ggml_fp16_t *>(mask->data)[(s*tokens+t)*length+i]=skip ? 0xfc00 : 0;
                }
            }
            auto run=[&](int h) {
                if (h==0) return ggml_compute_forward_flash_attn_ext(&params,y);
                for (int s=0;s<streams;++s) for (int first=0;first<heads;first+=h) {
                    if (!llmcpu_qsa_strip(y,s,first,h)) {
                        std::fprintf(stderr,"QSA strip rejected valid geometry, mode %d, heads %d\n",mode,h);
                        std::exit(2);
                    }
                }
            };
            params.use_ref=true;
            run(0);
            std::vector<float> reference(out,out+count);
            params.use_ref=false;
            for (int h : {0,2,4,8}) {
                std::fill_n(out,count,-313.f);
                run(h);
                for (int i=0;i<count;++i) if (std::memcmp(out+i,reference.data()+i,4)) {
                    std::fprintf(stderr,"QSA strip mismatch %d cells mode %d heads %d at %d, %.10g vs %.10g\n",
                                 length,mode,h,i,out[i],reference[i]);
                    std::exit(2);
                }
                ++cases;
            }
            if (benchmark && (mode==0 || mode==1)) {
                const int configs[]={0,2,4,8};
                double times[4][7];
                for (int round=0;round<7;++round) for (int b=0;b<4;++b) {
                    const int i=(round+b)%4;
                    auto start=std::chrono::steady_clock::now();
                    run(configs[i]);
                    times[i][round]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                }
                for (auto & a:times) std::sort(a,a+7);
                std::printf("QSA %4d keys, pattern %d, grouped %.1f us, 2/4/8 heads %.3fx %.3fx %.3fx\n",
                    length,mode,times[0][3],times[0][3]/times[1][3],times[0][3]/times[2][3],times[0][3]/times[3][3]);
            }
        }
        auto * mp=static_cast<ggml_fp16_t *>(mask->data);
        mp[length*7+length-1]=0x3c00; // unsupported late bias
        if (llmcpu_qsa_strip(y,0,0,2) || llmcpu_qsa_strip(y,0,0,3) ||
            llmcpu_qsa_strip(y,0,4,8) || llmcpu_qsa_strip(y,streams,0,2)) std::exit(2);
        // Check that fallback rewrites earlier entries in the same job.
        std::fill_n(mp,length*tokens*streams,ggml_fp32_to_fp16(.125f));
        params.use_ref=true;
        ggml_compute_forward_flash_attn_ext(&params,y);
        std::vector<float> ref(out,out+count);
        std::fill_n(out,count,101.f);
        params.use_ref=false;
        ggml_compute_forward_flash_attn_ext(&params,y);
        if (std::memcmp(ref.data(),out,ref.size()*4)) std::exit(2);
        ggml_free(ctx);
    }
    ggml_threadpool_free(pool);
    std::printf("QSA cache reuse matched %d attention outputs plus mask and fallback checks.\n",cases);
}
