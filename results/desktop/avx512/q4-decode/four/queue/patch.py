"""Reconstruct the four-row Q4_K queue changes from a static x4 source tree."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def tiles(text):
    anchor="// Consecutive tickets refer to the same token panel until the last\n"
    return once(text,anchor,r'''// Both static and queued dense products require the four-row opt-in.
inline bool q4_gemv4() {
    static const bool enabled=[] {
        const char * flag=std::getenv("LLMCPU_Q4_GEMV4");
        return flag && flag[0]=='1' && !flag[1] && !std::getenv("LLMCPU_NO_PAIRS") &&
               !std::getenv("LLMCPU_NO_SGEMM");
    }();
    return enabled;
}

// The GGML CPU allocator aligns tensors to 32 bytes. Assign 64-byte
// output lines to workers, trimming a possible half-line at either edge.
// The padding here is only for computing cuts. No kernel touches it.
struct Q4RowQueue {
    int pad;
    Q8RowPlan plan;

    static bool requested() {
        static const bool use=[] {
            const char * flag=std::getenv("LLMCPU_Q4_QUEUE");
            return flag && flag[0]=='1' && !flag[1] && q4_gemv4();
        }();
        return use;
    }

    // The caller guarantees 256 or more rows per worker in multiples
    // of 16. Round up to a whole number of rounds of at most 128 rows.
    Q4RowQueue(int rows, int workers, uintptr_t out)
        : pad((out%64)/sizeof(float)), plan(rows+2*pad,workers,16,128) {}

    Q8RowPlan::Strip operator[](int job) const {
        const auto strip=plan[job];
        const int first=job==0 ? 0 : strip.first-pad;
        const int end=strip.first+strip.rows-pad-(job+1==plan.jobs ? pad : 0);
        return {first,end-first};
    }
};

'''+anchor)


def dispatch(text):
    old='''                static const bool four=[] {
                    const char * flag=std::getenv("LLMCPU_Q4_GEMV4");
                    return flag && !std::strcmp(flag,"1") && !std::getenv("LLMCPU_NO_PAIRS") &&
                           !std::getenv("LLMCPU_NO_SGEMM");
                }();
'''
    return once(text,old,"                const bool four=llmcpu::q4_gemv4();\n")


def matrix(text):
    anchor="#ifdef LLMCPU_HAVE_Q8_AVX2\n    if (q8_one && llmcpu_avx512() && llmcpu::q8_avx2::default_rows()) {"
    return once(text,anchor,r'''#ifndef LLMCPU_TEST_AVX2_ONLY
    // The activation barrier sets current_chunk to nth. All workers
    // take the same branch before any claim. Each ticket owns complete
    // rows, with the same dot products and final scale pass as before.
    if (q4_one && params->nth>1 && params->threadpool && m>=256LL*params->nth &&
        m<=INT32_MAX-16 && m%16==0 && k>=4 && k<=64 && ldb==k && ldc==m &&
        reinterpret_cast<uintptr_t>(c)%32==0 && llmcpu::Q4RowQueue::requested() &&
        llmcpu_avx512() && !ggml_is_numa()) {
        const llmcpu::Q4RowQueue queue(int(m),params->nth,reinterpret_cast<uintptr_t>(c));
        for (int j=params->ith; j<queue.plan.jobs; j=ggml_threadpool_chunk_add(params->threadpool,1)) {
            const auto strip=queue[j];
            tile(strip.first,strip.rows,0,1);
        }
        static const bool trace=std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q4_K x4 row queue AVX-512 VNNI\n");
        (void)trace;
        return true;
    }
#endif
'''+anchor)


def tests(text):
    anchor='''static void check_raw_q4() {
    check_raw_q45<GGML_TYPE_Q4_K,block_q4_K>(stock_q4raw);
'''
    return once(text,anchor,r'''// Uneven workers, both GGML output alignments and a nearly maximal
// number of rows. Check coverage and the cache line between each pair.
static void check_q4_queue() {
    for (int workers : {2,3,4,13,127}) for (int offset : {0,32}) {
        for (int m : {256*workers,256*workers+16,9728*workers,INT32_MAX-31}) {
            const llmcpu::Q4RowQueue q(m,workers,offset);
            const int jobs=q.plan.jobs;
            if (jobs<2*workers || jobs%workers || jobs>INT32_MAX-workers) std::exit(2);
            int next=0;
            for (int j=0; j<jobs; ++j) {
                if (jobs>100000 && j==3) {
                    j=jobs-3;
                    next=q[j-1].first+q[j-1].rows;
                }
                const auto r=q[j];
                if (r.first!=next || r.rows<8 || r.rows>128 || r.rows%4 ||
                    (j && (uint64_t(r.first)*sizeof(float)+offset)%64)) std::exit(2);
                next+=r.rows;
            }
            if (next!=m) std::exit(2);
        }
    }

    const auto one=[](const char * name) {
        const char * flag=std::getenv(name);
        return flag && !std::strcmp(flag,"1");
    };
    const auto type=GGML_TYPE_Q4_K;
    const bool dense=llmcpu_use_pairs(type,256,sizeof(block_q4_K),8,1) && !std::getenv("LLMCPU_NO_SGEMM");
    const bool enabled=dense && one("LLMCPU_Q4_GEMV4") && one("LLMCPU_Q4_QUEUE") &&
                       llmcpu_avx512() && !ggml_is_numa();
    auto opts=ggml_threadpool_params_default(1);
    auto * pool=ggml_threadpool_new(&opts);
    std::mt19937 gen(150);
    auto fill=[&](block_q4_K & b) {
        const uint16_t scales[]={uint16_t(0x2800+gen()%1024),uint16_t(0x2400+gen()%1024)};
        std::memcpy(&b,scales,sizeof(scales));
        for (auto & v : b.scales) v=uint8_t(gen());
        for (auto & v : b.qs) v=uint8_t(gen());
    };

    // Run the last worker to completion before the others even start.
    // It must skip their first tickets. Every worker eventually takes
    // exactly one extra ticket beyond the end.
    auto trial=[&](int k,int rows,int threads,int offset,int mode) {
        const int pitch=k+(mode==1);
        std::vector<block_q4_K> w(rows*pitch);
        std::vector<block_q8_K> x(k+1);
        for (auto & b : w) fill(b);
        for (auto & b : x) {
            b.d=float(int(gen()%2049)-1024)/512.f;
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
            b.qs[255]=-128;
        }
        alignas(64) float data[1024+48];
        std::fill_n(data,1024+48,-111.f);
        float * out=data+16+offset;
        std::vector<float> expected(data,data+1024+48);
        if (dense) for (int i=0; i<rows; ++i)
            stock_q4raw(k*256,expected.data()+16+offset+i,0,w.data()+i*pitch,0,x.data(),0,1);

        ggml_compute_params p{};
        p.nth=threads;
        p.use_ref=mode==2;
        p.threadpool=mode==3 ? nullptr : pool;
        const bool queued=enabled && threads>1 && mode==0 && k>=4 && k<=64 &&
                          rows>=256*threads && !(rows%16) && !(offset%8);
        const int jobs=queued ? ((rows+(offset ? 16 : 0)-1)/(128*threads)+1)*threads : 0;
        ggml_threadpool_chunk_set(pool,threads);
        for (p.ith=threads-1; p.ith>=0; --p.ith) {
            const bool used=llmcpu_dense_packed(&p,rows,1,k,w.data(),pitch,x.data(),k+(mode==4),
                    out,rows+(mode==5),type,GGML_TYPE_Q8_K,GGML_TYPE_F32,mode==6 ? w.data() : nullptr);
            if (used!=dense) std::exit(2);
            if (queued && p.ith==threads-1 && (out[0]!=-111.f ||
                    ggml_threadpool_chunk_add(pool,0)!=jobs+1)) std::exit(2);
        }
        if (ggml_threadpool_chunk_add(pool,0)!=threads+jobs) std::exit(2);
        compare("Q4_K queued rows and guards",k,expected,{data,data+1024+48});
    };
    for (int m : {752,764,768,772,784,1024}) for (int offset : {0,1,8})
        trial(6,m,3,offset,0);
    for (int mode=1; mode<=6; ++mode) trial(10,1024,3,8,mode);
    for (int t : {1,2,4}) trial(4,1024,t,0,0);
    for (int k : {3,35,38,64,65}) trial(k,768,3,8,0);
    ggml_threadpool_free(pool);

    // Exercise the real concurrent graph, including input conversion
    // and a new counter initialization on every repeated invocation.
    constexpr int rows=1024, blocks=6, width=blocks*256;
    auto * ctx=ggml_init({4u<<20,nullptr,false});
    auto * w=ggml_new_tensor_2d(ctx,type,width,rows);
    auto * x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,1);
    auto * y=ggml_mul_mat(ctx,w,x);
    auto * graph=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(graph,y);
    auto * weights=static_cast<block_q4_K *>(w->data);
    auto * input=static_cast<float *>(x->data);
    for (int i=0; i<blocks*rows; ++i) fill(weights[i]);
    for (int t : {2,3,4,3}) {
        for (int i=0; i<width; ++i) input[i]=float(int(gen()%2049)-1024)/512.f;
        block_q8_K quant[blocks];
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input,quant,width);
        std::vector<float> expected(rows);
        for (int i=0; i<rows; ++i)
            stock_q4raw(width,expected.data()+i,0,weights+i*blocks,0,quant,0,1);
        auto plan=ggml_graph_plan(graph,t,nullptr);
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data=scratch.data();
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) std::exit(2);
        auto * data=static_cast<float *>(y->data);
        compare("Q4_K concurrent queue",t,expected,{data,data+rows});
    }
    ggml_free(ctx);
    std::puts("Q4_K queue cuts, guards, counter and four concurrent graphs match stock.");
}

'''+anchor+'    check_q4_queue();\n')


def render(source):
    edits = {
        "src/desktop/dispatch.cpp": dispatch,
        "src/desktop/matrix.cpp": matrix,
        "src/desktop/tiles.hpp": tiles,
        "tests/q4raw.inc": tests,
    }
    parts=[]
    for path,edit in sorted(edits.items()):
        old=(source/path).read_bytes().decode()
        new=edit(old)
        if new==old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+path,"b/"+path))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    patch=render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
