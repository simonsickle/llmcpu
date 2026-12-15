namespace {
int tested_pairs=0, legal_pairs=0, malformed=0, states=0;
int hits=0, misses=0, requests=0, chunks=0, columns=0, writes=0;
int plain_controls=0, geometry_controls=0;
using llmcpu_slots::prefix_oss;
using llmcpu_slots::prefix_oss_rewind;

template<class T, class F>
void altered(T &current,T changed,F check) {
    const auto saved=current;
    current=changed;
    check();
    current=saved;
}

void geometry() {
    llama_context ctx;
    auto &m=ctx.m;
    auto &c=ctx.params;
    CHECK(prefix_oss(&ctx));
    auto decline=[&] {CHECK(!prefix_oss(&ctx));++geometry_controls;};
    for (int n:{1,2,3,4,8,16}) {
        c.n_threads=c.n_threads_batch=n;
        CHECK(prefix_oss(&ctx));
    }
    c.n_threads=c.n_threads_batch=17;
    decline();
    c.n_threads=c.n_threads_batch=3;
    altered(c.n_threads_batch,4,decline);
    altered(c.n_ctx_seq,4096,decline);
    altered(c.n_batch,1024,decline);
    altered(c.n_ubatch,128,decline);
    altered(c.n_seq_max,2,decline);
    for (auto b:{&c.training,&c.embeddings,&c.embeddings_nextn,&c.kv_unified,&c.kv_quantized,&c.moe_random_routing})
        altered(*b,true,decline);
    for (auto b:{&c.flash_attn,&c.causal_attn}) altered(*b,false,decline);
    altered(m.arch,0,decline);
    altered(m.hparams.n_swa,uint32_t(256),decline);
    altered(m.hparams.swa_type,LLAMA_SWA_TYPE_CHUNKED,decline);
    altered(m.files[0].path,std::string("different.gguf"),decline);
    altered(m.files[0].size,uint64_t(1),decline);
    altered(m.files[0].addr,static_cast<void *>(nullptr),decline);
    altered(m.layers[23].ffn_gate_exps,static_cast<ggml_tensor *>(nullptr),decline);
    altered(expert.contiguous,false,decline);
    altered(expert.ne[2],int64_t(31),decline);
    altered(router.type,GGML_TYPE_F16,decline);
    for (auto *kv:{ctx.memory.get_base(),ctx.memory.get_swa()}) {
        altered(kv->n_stream,uint32_t(2),decline);
        altered(kv->k,GGML_TYPE_F32,decline);
        altered(kv->v,GGML_TYPE_F32,decline);
    }
    llama_memory_i other;
    altered(ctx.active,static_cast<llama_memory_i *>(&other),[&] {
        decline();
        CHECK(!prefix_oss_rewind(&ctx,256,257));
    });
    ctx.memory.get_swa()->v_cells[0].resize(2048);
    decline();
    ctx.memory.get_swa()->v_cells[0].resize(512);
    ctx.memory.get_base()->v_cells[0].resize(1024);
    decline();
}

void credit() {
    llama_context ctx;
    server_slot slot(ctx);
    slot.request.size=513;
    slot.stats={3,257,256};
    auto decline=[&] {slot.release();CHECK(slot.llmcpu_prefilled==0); ++plain_controls;};
    slot.release();
    CHECK(slot.llmcpu_prefilled==513);
    altered(slot.request.type,0,decline);
    altered(slot.request.parent,true,decline);
    altered(slot.request.child,true,decline);
    altered(slot.request.n_tokens_shared,256,decline);
    altered(slot.request.params.n_cache_reuse,1,decline);
    altered(slot.request.params.n_cmpl,2,decline);
    altered(slot.request.params.sampling.temp,1.0f,decline);
    altered(slot.request.params.sampling.backend_sampling,true,decline);
    altered(slot.lora,std::vector<int>{1},decline);
    altered(slot.alora_invocation_start,0,decline);
    altered(slot.inp_embd,std::vector<int>{1},decline);
    for (auto b:{&slot.audio_stream,&slot.rt,&slot.prompt.tokens.has_mtmd,&slot.truncated})
        altered(*b,true,decline);
    altered(slot.stats.n_gen,uint64_t(0),decline);
    altered(slot.stats.n_prompt_processed,uint64_t(256),decline);
    altered(slot.stats.n_prompt_processed,uint64_t(258),decline);
    slot.release();
    CHECK(slot.llmcpu_prefilled==513 && guard_retry(slot));
    slot.prompt_clear();
    CHECK(slot.llmcpu_prefilled==0);
    slot.llmcpu_blocks=false;
    CHECK(!guard_retry(slot));
}

void install(llama_kv_cache &kv,int p,int token=-1) {
    auto &cells=kv.v_cells[0];
    int i=p%kv.get_size();
    if (!cells.is_empty(i)) cells.rm(i);
    cells.pos_set(i,p);
    cells.seq_add(i,0);
    llama_kv_cell_ext ext;
    ext.tok=token<0 ? 1000+p : token;
    cells.ext_set(i,ext);
    kv.v_heads[0]=i+1;
}
void seed(llama_context &ctx,int total,int first_swa=-1) {
    ctx.memory.clear(false);
    if (first_swa<0) first_swa=std::max(0,total-512);
    for (int p=0;p<total;++p) {
        install(*ctx.memory.get_base(),p);
        if (p>=first_swa) install(*ctx.memory.get_swa(),p);
    }
}

void boundary() {
    llama_context ctx;
    for (int total=1;total<=2048;++total) {
        for (auto *kv:{ctx.memory.get_base(),ctx.memory.get_swa()}) install(*kv,total-1);
        for (int cut=256;cut<2048;cut+=256) {
            const bool expected=cut<total && total<=cut+256;
            CHECK(prefix_oss_rewind(&ctx,cut,total)==expected);
            ++tested_pairs;
            legal_pairs+=int(expected);
        }
    }
    CHECK(tested_pairs==14336 && legal_pairs==1792);
    for (int cut:{-256,-1,0,1,128,255,257,511,513,1793,2048,INT32_MAX})
        CHECK(!prefix_oss_rewind(&ctx,cut,2048));
    for (int total:{INT32_MIN,0,255,256,2049,INT32_MAX})
        CHECK(!prefix_oss_rewind(&ctx,256,total));
    // Same count and extrema can hide a bad physical write order.
    for (bool ring:{false,true}) {
        auto *kv=ring ? ctx.memory.get_swa() : ctx.memory.get_base();
        auto &cells=kv->v_cells[0];
        constexpr int cut=768,total=805;
        auto reject=[&] {CHECK(!prefix_oss_rewind(&ctx,cut,total));++malformed;};
        seed(ctx,total);
        CHECK(prefix_oss_rewind(&ctx,cut,total));
        const int i=(cut-2)%kv->get_size(),j=i+1;
        cells.rm(i);cells.rm(j);
        cells.pos_set(i,cut-1);cells.seq_add(i,0);
        cells.pos_set(j,cut-2);cells.seq_add(j,0);
        reject();
        seed(ctx,total);
        cells.rm(i);
        reject();
        seed(ctx,total);
        cells.rm(i); cells.pos_set(i,cut-1); cells.seq_add(i,0);
        reject();
        seed(ctx,total);
        cells.rm(i); cells.pos_set(i,cut-2); cells.seq_add(i,1);
        reject();
        seed(ctx,total);
        cells.rm((total-1)%kv->get_size());
        reject();
        seed(ctx,total);
        cells.rm(cells.seq_pos_min(0)%kv->get_size());
        if (ring) CHECK(prefix_oss_rewind(&ctx,cut,total)); else reject();
        seed(ctx,total);
        cells.reset();
        reject();
    }
    for (int first:{511,512,513,640,641,767}) {
        seed(ctx,805,first);
        CHECK(prefix_oss_rewind(&ctx,768,805)==(first<=512));
        ++states;
    }
    // A deliberate violation of the construction invariant. The public
    // cell view does not expose the allocator cursor. No queue operation
    // sets a lower cursor while leaving these cells intact.
    seed(ctx,769);
    auto *ring=ctx.memory.get_swa();
    CHECK(ring->v_heads[0]==257);
    ring->v_heads[0]=0;
    CHECK(prefix_oss_rewind(&ctx,768,769));
    ctx.memory.seq_rm(0,768,-1);
    std::vector<int> ids(769,1);
    llama_ubatch one(ids,768,1);
    one.finish();
    auto wrong=ring->find_slot(one,false);
    CHECK(!wrong.empty() && wrong.head()==0 && wrong.head()!=768%512);
    std::puts("CONTROL synthetic stale cursor breaks modulo placement outside the queue contract");
}

void check_chunk(llama_kv_cache &kv,const llama_kv_cache::slot_info &where,
                 const llama_ubatch &batch,const std::vector<int> &ids) {
    int start=batch.pos.front(),end=batch.pos.back()+1;
    const int capacity=int(kv.get_size());
    CHECK(where.size()==batch.n_tokens);
    for (int p=start;p<end;++p) {
        CHECK(where.idxs[0][p-start]==uint32_t(p%capacity));
        ++writes;
    }
    kv.apply_ubatch(where,batch);
    const auto &cells=kv.get_cells(0);
    CHECK(kv.v_heads[0]==uint32_t((end-1)%capacity+1));
    CHECK(cells.seq_pos_max(0)==end-1);
    const int first=cells.seq_pos_min(0);
    const int visible=kv.n_swa ? std::max(0,start-127) : 0;
    CHECK(first>=0 && first<=visible && int(cells.get_used())==end-first);
    CHECK(kv.get_n_kv(where)==uint32_t(std::min(capacity,GGML_PAD(end,256))));
    const auto padded=kv.get_n_kv_rows(batch);
    CHECK(padded==uint32_t(GGML_PAD(end-visible,256)));
    const auto slices=get_kv_rows_slices(batch,1,kv.n_swa,kv.swa_type);
    std::vector<int32_t> rows(padded,-2),expected;
    cells.get_seq_cells(slices,rows.data(),padded);
    // Indices visible to at least one query in a fresh matching ubatch.
    for (int p=visible;p<end;++p) {
        int i=p%capacity;
        CHECK(cells.seq_has(i,0) && cells.pos_get(i)==p && cells.ext_get(i).tok==ids[p]);
        expected.push_back(i);
        ++columns;
    }
    std::sort(expected.begin(),expected.end());
    expected.resize(padded,-1);
    CHECK(rows==expected);
}

void evaluate(llama_context &ctx,const std::vector<int> &ids,int start,int end) {
    CHECK(start>=0 && start<end && end<=int(ids.size()));
    std::vector<llama_ubatch> batches;
    for (int offset=start;offset<end;offset+=256)
        batches.emplace_back(ids,offset,std::min(256,end-offset));
    for (auto &b:batches) b.finish();
    for (auto *kv:{ctx.memory.get_base(),ctx.memory.get_swa()}) {
        const auto old_head=kv->v_heads[0];
        const auto old_map=kv->get_cells(0).seq_pos_get(0);
        auto positions=kv->prepare(batches);
        CHECK(positions.size()==batches.size());
        CHECK(old_head==kv->v_heads[0] && old_map==kv->get_cells(0).seq_pos_get(0));
        for (size_t i=0;i<batches.size();++i) check_chunk(*kv,positions[i],batches[i],ids);
    }
    chunks+=int(batches.size());
}

struct Queue {
    llama_context ctx;
    server_slot slot{ctx};
    void submit(int count,int generated,int expected,bool reuse=true,int change=-1,bool copy_answer=false) {
        CHECK(count>=1 && generated>=1 && count+generated+2<=2048);
        server_tokens next;
        for (int p=0;p<count;++p) next.ids.push_back(1000+p);
        if (change>=0) next.ids.at(change)+=9000;
        if (copy_answer) {
            CHECK(slot.prompt.n_tokens()<=count);
            std::copy(slot.prompt.tokens.ids.begin(),slot.prompt.tokens.ids.end(),next.ids.begin());
        }
        slot.request.size=count;
        const int past=reuse ? choose(slot,&ctx,next) : 0;
        CHECK(expected==past);
        if (past) {
            CHECK(past<count && past<slot.llmcpu_prefilled);
            const auto prior=slot.prompt.get_reuse(past,true,128,ctx.memory.seq_pos_min(0));
            CHECK(!prior.ckpt && prior.n_past==past && prior.pos_next==past);
            ++hits;
        } else ++misses;
        slot.prompt.tokens.keep_first(past);
        const int old_clears=clears;
        truncate_at(slot,&ctx,slot.prompt.tokens.pos_next());
        CHECK(clears==old_clears+int(!past));
        for (auto *kv:{ctx.memory.get_base(),ctx.memory.get_swa()}) {
            CHECK(kv->v_heads[0]==uint32_t(past)%kv->get_size());
            CHECK(kv->seq_pos_max(0)==past-1);
        }
        evaluate(ctx,next.ids,past,count);
        for (int i=1;i<generated;++i) {
            next.ids.push_back(50000+count+i);
            evaluate(ctx,next.ids,count+i-1,count+i);
        }
        slot.prompt.tokens=next;
        slot.stats={uint64_t(generated),uint64_t(count-past),uint64_t(past)};
        slot.release();
        CHECK(slot.llmcpu_prefilled==count && slot.prompt.n_tokens()==count+generated-1);
        ++requests;
    }
};

void sequential() {
    Queue q;
    q.submit(256,1,0,false);
    q.submit(257,1,0);
    q.submit(257,1,256);
    q.submit(512,1,256);
    q.submit(513,1,256);
    q.submit(513,1,512);
    q.submit(510,2,0);
    q.submit(510,3,256);
    q.submit(510,4,256);
    q.submit(257,1,0);
    q.submit(1022,2,256);
    q.submit(1022,3,768);
    q.submit(1022,4,768);
    q.submit(769,1,0);
    q.submit(769,1,768);
    q.submit(513,1,0);
    q.submit(512,1,0);
    q.submit(257,1,256);
    q.submit(257,2,256);
    q.submit(257,256,256);
    q.submit(513,1,256,true,-1,true);
    q.submit(513,1,0);
    for (int cut=256;cut<=1792;cut+=256) {
        q.submit(cut+1,1,0,false);
        q.submit(cut+1,1,cut);
        q.submit(cut+1,1,cut,true,cut);
        q.submit(cut+1,1,0,true,cut-1);
        q.submit(cut+1,1,0);
        if (cut<1792) {
            q.submit(cut+255,2,cut);
            q.submit(cut+255,3,cut);
            q.submit(cut+1,1,0);
        } else {
            q.submit(2045,1,cut);
            q.submit(1793,1,cut);
        }
    }
    q.submit(2045,1,0,false);
    q.submit(257,1,0);
    q.submit(2045,1,256);
    q.submit(2045,1,1792);
    q.submit(769,1,0,false);
    // Corrupt only the physical order. Preserve both sequence extrema,
    // the number of used cells and the apparent common token prefix.
    auto &cells=q.ctx.memory.get_swa()->v_cells[0];
    cells.rm(1);cells.rm(2);
    cells.pos_set(1,514);cells.seq_add(1,0);
    cells.pos_set(2,513);cells.seq_add(2,0);
    CHECK(!prefix_oss_rewind(&q.ctx,768,769));
    q.submit(769,1,0);
    q.submit(769,1,768);
    server_tokens same=q.slot.prompt.tokens;
    CHECK(choose(q.slot,&q.ctx,same,42)==0);
    q.slot.request.params.n_cache_reuse=1;
    CHECK(choose(q.slot,&q.ctx,same)==0);
    q.slot.request.params.n_cache_reuse=0;
    q.slot.prompt_clear();
    CHECK(q.slot.llmcpu_prefilled==0);
    q.submit(769,1,0);
}
} // namespace

int main() {
    try {
        geometry();
        credit();
        boundary();
        sequential();
        CHECK(hits+misses==requests && misses==clears);
        std::printf("PASS cuts=%d legal=%d malformed=%d sparse=%d geometry=%d credit=%d "
                    "requests=%d hits=%d misses=%d clears=%d batches=%d writes=%d columns=%d\n",
                    tested_pairs,legal_pairs,malformed,states,geometry_controls,plain_controls,
                    requests,hits,misses,clears,chunks,writes,columns);
    } catch (const std::exception &e) {
        std::fprintf(stderr,"FAIL %s after %d requests and %d batches\n",e.what(),requests,chunks);
        return 1;
    }
}
