    if (llmcpu_slots::active.owner==this) {
        const auto * gaps=llmcpu_slots::gap_rows(ubatch.data.get());
        bool eligible=llmcpu_slots::active.count==int(ubatch.n_tokens) &&
            ubatch.n_tokens>=2 && ubatch.n_tokens<=8 &&
            (!gaps || gaps->matches(ubatch.seq_id_unq,ubatch.n_seqs_unq)) &&
            (ubatch.n_tokens<=4 || llmcpu_slots::supported(this)==llmcpu_slots::pool8) &&
            ubatch.equal_seqs() &&
            ubatch.n_seq_tokens==1 && ubatch.n_seqs==ubatch.n_tokens &&
            ubatch.n_seqs_unq==ubatch.n_tokens && ubatch.n_pos==1 && ubatch.token &&
            !ubatch.embd && ubatch.pos && ubatch.output && ubatch.n_seq_id && ubatch.seq_id &&
            int(n_outputs)==int(ubatch.n_tokens) && !verify.flags && (!loras || loras->empty());
        for (uint32_t i=0; eligible && i<ubatch.n_tokens; ++i) {
            eligible=ubatch.n_seq_id[i]==1 && ubatch.seq_id[i] && ubatch.output[i] &&
                ubatch.seq_id[i][0]==(gaps ? gaps->ids[i] : ubatch.seq_id[0][0]+int(i)) &&
                ubatch.pos[i]>0 && ubatch.pos[i]<256;
        }
        if (!eligible) {
            // Never silently run an unexpected graph under the exact label.
            ret=GGML_STATUS_FAILED;
            return nullptr;
        }
        verify={0,int(ubatch.n_tokens),3,0,nullptr,nullptr};
        static const bool reported=[] {
            if (llmcpu_slots::option("LLMCPU_TRACE","1")) std::fprintf(stderr,"llmcpu independent rows 3\n");
            return true;
        }();
        (void)reported;
        if (ubatch.n_tokens==8) {
            static const bool wide=llmcpu_slots::option("LLMCPU_TRACE","1") &&
                std::fprintf(stderr,"llmcpu independent eight rows\n");
            (void)wide;
        }
        if (gaps) {
            static const bool indexed=llmcpu_slots::option("LLMCPU_TRACE","1") &&
                std::fprintf(stderr,"llmcpu indexed slot rows\n");
            (void)indexed;
        }
        if (gaps && llmcpu_slots::trace()) {
            std::fprintf(stderr,"llmcpu gaps rows %d",gaps->count);
            for (int i=0; i<gaps->count; ++i) std::fprintf(stderr," %d",gaps->ids[i]);
            std::fputc('\n',stderr);
        }
        if (llmcpu_slots::trace())
            std::fprintf(stderr,"llmcpu slots order %u %d\n",ubatch.n_tokens,verify.flags);
    }
