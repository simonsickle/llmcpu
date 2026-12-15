// No model evaluation: run real tokenizer pieces through the full grammar
// and the indexed mask at each prefix of known valid utterances.
static int check_grammar(const char * path) {
#ifdef _WIN32
    _putenv_s("LLMCPU_GRAMMAR_ROWS","check");
#else
    setenv("LLMCPU_GRAMMAR_ROWS","check",1);
#endif
    auto options = llama_model_default_params();
    options.n_gpu_layers = 0;
    options.vocab_only = true;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(path,options),llama_model_free);
    if (!model) return 3;
    const auto * vocab = llama_model_get_vocab(model.get());
    ggml_tensor head{};
    head.ne[1] = vocab->n_tokens();
    int checks=0, fallback=0;
    auto example = [&](const char * grammar, const std::string & text, int first) {
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> parser(
            llama_sampler_init_grammar(vocab,grammar,"root"),llama_sampler_free);
        GGML_ASSERT(parser);
        std::vector<llama_token> tokens(text.size()+8);
        const int n = llama_tokenize(vocab,text.data(),int(text.size()),tokens.data(),int(tokens.size()),false,false);
        GGML_ASSERT(n>0);
        for (int pos=0;pos<=n;++pos) {
            llmcpu_grammar_watch(parser.get(),parser.get());
            auto * plan = llmcpu_grammar_plan(&head,vocab);
            if (!pos && first>=0) GGML_ASSERT(int(plan!=nullptr)==first);
            if (plan) ++checks;
            else ++fallback;
            if (pos==n) break;
            llama_token_data token{tokens[pos],0.f,0.f};
            llama_token_data_array test{&token,1,-1,false};
            llama_sampler_apply(parser.get(),&test);
            GGML_ASSERT(token.logit == 0.f);
            if (plan) GGML_ASSERT(plan->check && std::binary_search(plan->ids,plan->ids+plan->count,token.id));
            llama_sampler_accept(parser.get(),token.id);
        }
        llmcpu_grammar_clear(parser.get());
        GGML_ASSERT(!llmcpu_grammar_plan(&head,vocab));
    };
    example(R"(root ::= "[" [0-9]+ ("," [0-9]+)* "]")","[1,16,49]",true);
    example(R"(root ::= "yes" | "no" | "never")","never",true);
    example(R"(root ::= " " ("key" | "17" | " ")?)"," key",true);
    example(R"(root ::= " " .+)"," coffee",false);
    example(R"(root ::= " " [\u00c0-\u00ff]+)"," \xc3\xa9",false);
    example(R"(root ::= " " [0-9]+ | "!" | "\n")"," 120",true);
    example(R"(root ::= [A-Z] [a-z]+ [!?])","Hello!",-1);
    example(R"(root ::= [^0-9]+)","coffee",false);
    example(R"(root ::= .+)","any",false);
    example(R"(root ::= [\u00c0-\u00ff]+)","\xc3\xa9",false);
    example(R"(root ::= "a" [\u00c0-\u00ff] "!")","a\xc3\xa9!",true);
    // A draft can read the live grammar, even repeatedly. It must not
    // advance it. A choice of digit or a free string ends the literal.
    auto literal = [&](const char * grammar, const std::string & next) {
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(
            llama_sampler_init_grammar(vocab,grammar,"root"),llama_sampler_free);
        GGML_ASSERT(sampler);
        const auto comma = vocab->tokenize(",",false,false);
        GGML_ASSERT(!comma.empty());
        const auto * g = llmcpu_grammar_state(sampler.get());
        GGML_ASSERT(g);
        GGML_ASSERT(llmcpu_schema_ready(g,comma.back()));
        GGML_ASSERT(!llmcpu_schema_ready(g,LLAMA_TOKEN_NULL));
        auto suspended=*g;
        suspended.awaiting_trigger=true;
        GGML_ASSERT(!llmcpu_schema_ready(&suspended,comma.back()));
        suspended.awaiting_trigger=false;
        suspended.partial_utf8.n_remain=1;
        GGML_ASSERT(!llmcpu_schema_ready(&suspended,comma.back()));
        suspended.partial_utf8.n_remain=0;
        suspended.stacks.clear();
        GGML_ASSERT(!llmcpu_schema_ready(&suspended,comma.back()));
        const auto ids = llmcpu_literal_draft(g,comma.back(),32);
        GGML_ASSERT(ids==vocab->tokenize(next,false,false));
        GGML_ASSERT(llmcpu_literal_draft(g,comma.back(),32)==ids);
        GGML_ASSERT(llmcpu_literal_draft(g,LLAMA_TOKEN_NULL,32).empty());
        GGML_ASSERT(llmcpu_literal_draft(g,comma.back(),0).empty());
        if (!ids.empty()) {
            GGML_ASSERT(llmcpu_literal_draft(g,comma.back(),1)==std::vector<llama_token>{ids.front()});
            for (auto id : ids) {
                llama_token_data token{id,0.f,0.f};
                llama_token_data_array test{&token,1,-1,false};
                llama_sampler_apply(sampler.get(),&test);
                GGML_ASSERT(token.logit==0.f);
                llama_sampler_accept(sampler.get(),id);
            }
        }
    };
    literal(R"(root ::= " "? "\"averageTemperature\":" " "? [0-9]+)", " \"averageTemperature\":");
    literal(R"(root ::= "path_A" | "path_B")","path_");
    // A template may reserve a control ID far beyond an ASCII run.
    literal(R"(root ::= "fieldName" <[0]>)","fieldName");
    literal(R"(root ::= "yes" | "no")","");
    literal(R"(root ::= [^a]+)","");
    literal(R"(root ::= "x"? "y"?)","");
    literal(R"(root ::= [\u00c0-\u00ff]+)","");
    GGML_ASSERT(llmcpu_literal_draft(nullptr,0,2).empty());
    // Replay the pieces before a literal. Formatting affects only proposals.
    // Stop before selecting a number, including in nested objects, and never
    // force a line break that the parser disallows.
    auto formatted = [&](const char * previous, const char * expected, bool compact=false) {
        const char * grammar=compact ? R"(root ::= "\"value\":" [0-9]+)" :
            R"(root ::= (" " | "\n" [ ]{0,10})? "\"value\":" " "? [0-9]+)";
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> parser(
            llama_sampler_init_grammar(vocab,grammar,"root"),llama_sampler_free);
        GGML_ASSERT(parser);
        const auto * g=llmcpu_grammar_state(parser.get());
        const auto history=vocab->tokenize(previous,false,false);
        GGML_ASSERT(!history.empty());
        const auto proposed=llmcpu_literal_draft(g,history.back(),15,history);
        GGML_ASSERT(proposed==vocab->tokenize(expected,false,false));
        GGML_ASSERT(proposed==llmcpu_literal_draft(g,history.back(),15,history));
        for (auto id : proposed) {
            llama_token_data token{id,0.f,0.f};
            llama_token_data_array test{&token,1,-1,false};
            llama_sampler_apply(parser.get(),&test);
            GGML_ASSERT(token.logit==0.f);
            llama_sampler_accept(parser.get(),id);
        }
    };
    formatted("{","\n  \"value\": ");
    formatted("{\"other\": 2,"," \"value\": ");
    formatted("[\n  {","\n    \"value\": ");
    formatted("[\n  {\n    \"other\": 2,","\n    \"value\": ");
    formatted("{","\"value\":",true);
    auto batch = [&](const char * grammar, const char * text, bool dense) {
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> parser(
            llama_sampler_init_grammar(vocab,grammar,"root"),llama_sampler_free);
        GGML_ASSERT(parser);
        auto draft=vocab->tokenize(text,false,false);
        const auto comma=vocab->tokenize(",",false,false).back();
        std::vector<llama_token> input{comma};
        input.insert(input.end(),draft.begin(),draft.end());
        const int n=int(input.size());
        GGML_ASSERT(n>=2 && n<=16);
        llmcpu_stage_grammar(parser.get(),parser.get(),comma,draft);
        GGML_ASSERT(!llmcpu_grammar_plan(&head,vocab));
        const auto * plan=llmcpu_grammar_batch(&head,vocab,input.data(),n);
        GGML_ASSERT(plan && (plan[n-1].ids==nullptr)==dense);
        if (dense) GGML_ASSERT(plan[n-1].count==head.ne[1]);
        auto padded=head;
        padded.ne[1]+=966;
        plan=llmcpu_grammar_batch(&padded,vocab,input.data(),n);
        GGML_ASSERT(plan && plan[0].vocab==head.ne[1] && plan[0].weight==&padded);
        if (dense) GGML_ASSERT(plan[n-1].count==padded.ne[1] && plan[n-1].vocab==padded.ne[1]);
        auto truncated=head;
        --truncated.ne[1];
        GGML_ASSERT(!llmcpu_grammar_batch(&truncated,vocab,input.data(),n));
        plan=llmcpu_grammar_batch(&head,vocab,input.data(),n);
        GGML_ASSERT(plan && plan[n-1].vocab==head.ne[1]);
        for (int j=0; j<n-1; ++j)
            GGML_ASSERT(plan[j].check && plan[j].ids &&
                        std::binary_search(plan[j].ids,plan[j].ids+plan[j].count,input[j+1]));
        // Reject partial views, a different anchor, and any changed proposal.
        GGML_ASSERT(!llmcpu_grammar_batch(&head,vocab,input.data(),n-1));
        for (auto & token : input) {
            token^=1;
            GGML_ASSERT(!llmcpu_grammar_batch(&head,vocab,input.data(),n));
            token^=1;
        }
        // An inadmissible first piece must never advance the live sampler.
        auto wrong=draft;
        wrong[0]=comma;
        llmcpu_stage_grammar(parser.get(),parser.get(),comma,wrong);
        GGML_ASSERT(!llmcpu_grammar_batch(&head,vocab,input.data(),n));
        llmcpu_stage_grammar(parser.get(),parser.get(),comma,draft);
        GGML_ASSERT(llmcpu_grammar_batch(&head,vocab,input.data(),n));
        llmcpu_grammar_clear(parser.get());
        GGML_ASSERT(!llmcpu_grammar_batch(&head,vocab,input.data(),n));
    };
    batch(R"(root ::= "nextMeasurement:" [0-9]+)", "nextMeasurement:",false);
    batch(R"(root ::= (" " | "\n" [ ]{0,8})? "\"value\":" " "? [0-9]+)", "\n  \"value\": ",false);
    batch(R"(root ::= "finalAnswer:" .+)", "finalAnswer:",true);
    batch(R"(root ::= "fieldName" <[0]>)", "fieldName",true);
    GGML_ASSERT(checks>0 && fallback>0);
    std::printf("%u vocabulary rows, %d exact masks, %d complete projections\n",vocab->n_tokens(),checks,fallback);
    return 0;
}
