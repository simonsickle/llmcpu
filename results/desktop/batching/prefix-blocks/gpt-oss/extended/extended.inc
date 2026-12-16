// Run after the original b13171 guard, with the original controls still active.
namespace {
void extend_cases() {
    using llmcpu_slots::prefix_oss_extended;
    llama_context ctx;
    int pairs=0, legal=0, extra=0, hostile=0, starts=0;
    for (int total=1;total<=2048;++total) {
        for (auto *kv:{ctx.memory.get_base(),ctx.memory.get_swa()}) install(*kv,total-1);
        for (int cut=256;cut<2048;cut+=256) {
            const int prior=std::min(total,cut+256);
            const bool valid=prefix_oss_extended(&ctx,cut,total,prior);
            const bool old=cut<total && total<=cut+256;
            const bool more=cut%512==0 && total>cut+256 && total<=cut+384;
            CHECK(valid==(old||more));
            ++pairs;
            legal+=int(valid);
            extra+=int(more);
        }
    }
    CHECK(pairs==14336 && legal==2176 && extra==384);
    for (int cut:{512,1024,1536}) {
        const int prior=cut+256,total=cut+384;
        seed(ctx,total);
        CHECK(prefix_oss_extended(&ctx,cut,total,prior));
        CHECK(!prefix_oss_rewind(&ctx,cut,total));
        for (int bad:{INT32_MIN,-1,0,cut,prior+1,total,total+1,INT32_MAX})
            CHECK(!prefix_oss_extended(&ctx,cut,total,bad));
        CHECK(!prefix_oss_extended(nullptr,cut,total,prior));
        CHECK(!prefix_oss_extended(&ctx,INT32_MIN,total,prior));
        CHECK(!prefix_oss_extended(&ctx,cut,INT32_MAX,prior));
        CHECK(!prefix_oss_extended(&ctx,cut,prior-1,prior));
        CHECK(!prefix_oss_extended(&ctx,cut+1,total,prior));
        // Check every column, including earlier, masked-out base cells.
        for (auto *kv:{ctx.memory.get_base(),ctx.memory.get_swa()}) {
            auto &cells=kv->v_cells[0];
            const int cap=kv->get_size();
            for (int pos:{cut-128,cut-2,cut,cut+255,total-2}) {
                seed(ctx,total);
                int i=pos%cap, j=i+1;
                cells.rm(i); cells.rm(j);
                cells.pos_set(i,pos+1); cells.seq_add(i,0);
                cells.pos_set(j,pos); cells.seq_add(j,0);
                CHECK(!prefix_oss_extended(&ctx,cut,total,prior));
                ++hostile;
            }
            seed(ctx,total);
            const int i=(cut-1)%cap;
            cells.rm(i);
            CHECK(!prefix_oss_extended(&ctx,cut,total,prior));
            cells.pos_set(i,cut-1); cells.seq_add(i,1);
            CHECK(!prefix_oss_extended(&ctx,cut,total,prior));
            hostile+=2;
        }
        for (int low:{cut-128,cut-127,cut-1}) {
            seed(ctx,cut+1,low);
            CHECK(prefix_oss_extended(&ctx,cut,cut+1,cut+1)==(low==cut-128));
            ++hostile;
        }
        // The earliest removed cell is zero at every even boundary.
        // A stale external ring cursor cannot change the next write.
        for (int cursor:{0,1,256,511,512}) {
            seed(ctx,total);
            auto *swa=ctx.memory.get_swa();
            swa->v_heads[0]=cursor;
            CHECK(prefix_oss_extended(&ctx,cut,total,prior));
            CHECK(ctx.memory.seq_rm(0,cut,-1));
            CHECK(swa->v_heads[0]==0);
            std::vector<int> ids(cut+1);
            llama_ubatch one(ids,cut,1);
            one.finish();
            auto slot=swa->find_slot(one,false);
            CHECK(!slot.empty() && slot.head()==0);
            ++starts;
        }
    }
    // At odd block boundaries an oversized rewind would free column
    // zero rather than 256. Check that rejection protects the cursor.
    for (int cut:{256,768,1280}) {
        seed(ctx,cut+257);
        CHECK(!prefix_oss_extended(&ctx,cut,cut+257,cut+256));
        CHECK(ctx.memory.seq_rm(0,cut,-1));
        auto *swa=ctx.memory.get_swa();
        CHECK(swa->v_heads[0]==0);
        std::vector<int> ids(cut+1);
        llama_ubatch one(ids,cut,1);
        one.finish();
        auto wrong=swa->find_slot(one,false);
        CHECK(!wrong.empty() && wrong.head()==0 && wrong.head()!=cut%512);
        ++hostile;
    }
    std::printf("PASS aligned cuts=%d legal=%d extra=%d hostile=%d zero_starts=%d\n",
                pairs,legal,extra,hostile,starts);
}

void extend_chains() {
    Queue q;
    q.slot.llmcpu_extend_rewind=true;
    const int prev_requests=requests, prev_hits=hits, prev_misses=misses, prev_clears=clears;
    const int prev_chunks=chunks, prev_writes=writes, prev_columns=columns;
    for (int cut:{512,1024,1536}) {
        // At the longest allowed distance, the oldest surviving position
        // is cut-128. Check the shortest legal suffix and later writes.
        q.submit(cut+256,129,0,false);
        q.submit(cut+1,1,cut);
        CHECK(q.ctx.memory.get_swa()->seq_pos_min(0)==cut-128);
        q.submit(cut+257,1,cut);
        q.submit(cut+257,1,cut+256);
        // Moving back from a later prompt block is deliberately excluded.
        q.submit(cut+1,1,0);
        q.submit(cut+256,130,cut);
        q.submit(cut+1,1,0);
        q.submit(cut+255,3,cut);
        q.submit(cut+256,1,cut);
        q.submit(cut+256,2,cut);
        auto &cells=q.ctx.memory.get_swa()->v_cells[0];
        cells.rm(510); cells.rm(511);
        cells.pos_set(510,cut-1); cells.seq_add(510,0);
        cells.pos_set(511,cut-2); cells.seq_add(511,0);
        q.submit(cut+1,1,0);
        q.submit(cut+255,3,cut);
        q.submit(cut+1,1,0,true,cut-1);
        q.submit(cut+1,1,0);
        // Odd boundaries still cannot span column zero.
        q.submit(cut-1,3,0,false);
        q.submit(cut-255,1,0);
    }
    CHECK(hits+misses==requests && misses==clears);
    std::printf("PASS extended requests=%d hits=%d misses=%d clears=%d batches=%d writes=%d columns=%d\n",
                requests-prev_requests,hits-prev_hits,misses-prev_misses,clears-prev_clears,
                chunks-prev_chunks,writes-prev_writes,columns-prev_columns);
}
} // namespace
