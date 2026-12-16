"""Process a one-token Qwen draft's missing cache row with its next anchor."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("Expected one anchor "+old)
    return text.replace(old,new)


def cmake(text):
    text=once(text,"include(dspark.cmake)","include(dspark.cmake)\ninclude(simple_pair.cmake)")
    return once(text,"                common_speculative_draft(spec.get());",r'''                if (drafting.size()==1 && drafting.front()->simple_tail.pos>=0) {
                    auto & slot=*drafting.front();
                    extern void llmcpu_simple_draft(common_speculative *, llama_token);
                    llmcpu_simple_draft(spec.get(),slot.simple_tail.token);
                    if (slot.spec_draft.size()!=1 ||
                        llama_memory_seq_pos_max(llama_get_memory(ctx_dft),0)!=slot.simple_kv.base)
                        throw std::runtime_error("Failed to process paired draft rows");
                    slot.simple_tail={};
                    if (std::getenv("LLMCPU_TRACE_DRAFT")) std::fprintf(stderr,"llmcpu simple paired\n");
                } else {
                    common_speculative_draft(spec.get());
                }''')


PAIR=r'''# A deferred token is passed by value to just one private draft call.
# Keep the ordinary entry point and all its accounting and sampling.
set(SIMPLE_DRAFT [=[SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {]=])
replace_once(DRAFT_TEXT "${SIMPLE_DRAFT}" "${SIMPLE_DRAFT}
        draft(dparams,LLAMA_TOKEN_NULL);
    }

    void draft(common_speculative_draft_params_vec & dparams, llama_token tail) {")
replace_once(DRAFT_TEXT "            batch.add(dp.id_last, dp.pos0, seq_id, true);" [=[
            if (tail>=0) batch.add(tail,dp.pos0-1,seq_id,false);
            batch.add(dp.id_last, dp.pos0, seq_id, true);
]=])
# Nonnegative logits indices name input rows. Only row 1 of the paired
# batch emits logits. Subsequent iterations are ordinary one-row drafts.
replace_once(DRAFT_TEXT "const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);" [=[
                const int row=tail>=0 && i==0 ? 1 : i_batch;
                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, row, true);
]=])
replace_once(DRAFT_TEXT "void common_speculative_draft(common_speculative * spec) {" [=[
void llmcpu_simple_draft(common_speculative * spec, llama_token tail);
void common_speculative_draft(common_speculative * spec) {
    llmcpu_simple_draft(spec,LLAMA_TOKEN_NULL);
}
void llmcpu_simple_draft(common_speculative * spec, llama_token tail) {
    if (tail>=0 && (!spec || spec->impls.size()!=1 || spec->dparams.size()!=1 ||
            spec->impls.front()->type!=COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE ||
            spec->impls.front()->n_max!=1 || !spec->dparams.front().drafting ||
            spec->dparams.front().result_q || spec->dparams.front().pos0<2))
        throw std::runtime_error("Unexpected paired draft configuration");
]=])
replace_once(DRAFT_TEXT "            impl->draft(dparams);" [=[
            if (tail>=0) {
                static_cast<common_speculative_impl_draft_simple *>(impl.get())->draft(dparams,tail);
            } else {
                impl->draft(dparams);
            }
]=])
'''


def state(text):
    text=once(text,"#include <array>","#include <array>\n#include <cstddef>")
    anchor="// Keep at most one draft-simple pass within one slot."
    text=once(text,anchor,'''// The last confirmed proposal can lag one row behind the target.
// The extra target token will be the next anchor, absent from both KVs.
struct SimpleTail {
    int32_t pos=-1, token=-1, anchor=-1;
    bool valid(const std::vector<int32_t> & prompt,int32_t next,int32_t latest,int32_t last) const {
        return pos>0 && token>=0 && anchor>=0 && latest==pos-1 && int64_t(pos)+1==next &&
            prompt.size()==std::size_t(next) && prompt.back()==token && last==anchor;
    }
};

'''+anchor)
    anchor="        return int(kept==width);\n    }"
    return once(text,anchor,anchor+'''

    template<class Task>
    static bool can_pair(const Task & task) {
        const auto & p=task.params;
        const auto & s=p.sampling;
        return !task.is_parent() && !task.is_child() && !task.n_tokens_shared &&
            p.n_predict>0 && p.n_cmpl==1 && !p.cache_prompt && !p.n_cache_reuse &&
            p.t_max_predict_ms<=0 && s.temp==0 && !s.backend_sampling &&
            s.grammar.empty() && !s.grammar_lazy && s.json_schema.empty();
    }

    // The prompt already includes the two verification rows, but the
    // budget still includes both returned IDs. Allow two more next time.
    SimpleTail defer(const std::vector<int32_t> & result,int remaining,int next_cap) const {
        if (width!=1 || next_cap<=0 || remaining<4 || missing(result)!=1) return {};
        return {base+1,expected[1],result.back()};
    }''')


def server(text):
    text=once(text,"    llmcpu::SimpleKV simple_kv;",'''    bool allow_simple_pair = false;
    llmcpu::SimpleKV simple_kv;
    llmcpu::SimpleTail simple_tail;''')
    text=once(text,"        simple_kv = {};",'''        simple_kv = {};
        // A natural stop or cancellation can leave the draft one row
        // behind. Discard both contexts before the slot can be reused.
        if (simple_tail.pos>=0) prompt_clear();
        simple_tail = {};''')
    anchor=r'                std::fprintf(stderr,"llmcpu simple tokenizer verified\n");'
    text=once(text,anchor,anchor+r'''
                slot.allow_simple_pair=flag("LLMCPU_SIMPLE_PAIR","1") && dr.n_max==1 &&
                    !params_base.cache_ram_mib && params_base.slot_save_path.empty() &&
                    llama_n_batch(ctx_dft)>=2 && llama_n_ubatch(ctx_dft)>=2 &&
                    llama_n_batch(ctx_tgt)>=2 && llama_n_ubatch(ctx_tgt)>=2 &&
                    llama_n_ctx_seq(ctx_dft)>=llama_n_ctx_seq(ctx_tgt);
                if (slot.allow_simple_pair)
                    std::fprintf(stderr,"llmcpu simple pair enabled\n");''')
    text=once(text,'''                            slot.simple_kv.begin(slot.prompt.tokens.pos_next(),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_dft),slot.id),slot.sampled,
                                std::min(n_draft_max,params_base.speculative.draft.n_max));
                        }''','''                            const auto next=slot.prompt.tokens.pos_next();
                            auto latest=llama_memory_seq_pos_max(llama_get_memory(ctx_dft),slot.id);
                            if (slot.simple_tail.pos>=0) {
                                if (!slot.simple_tail.valid(slot.spec_prompt,next,latest,slot.sampled))
                                    throw std::runtime_error("Mismatched paired draft prefix");
                                latest=slot.simple_tail.pos;
                            }
                            slot.simple_kv.begin(next,latest,slot.sampled,
                                std::min(n_draft_max,params_base.speculative.draft.n_max));
                        }
                        if (slot.simple_tail.pos>=0 && slot.simple_kv.width!=1)
                            throw std::runtime_error("Missing paired draft anchor");''')
    return once(text,"                    if (fill) {",'''                    if (fill && slot.allow_simple_pair && slot.task->type==SERVER_TASK_TYPE_COMPLETION &&
                        llmcpu::SimpleKV::can_pair(*slot.task))
                        slot.simple_tail=saved.defer(accepted,slot.n_remaining(),slot.get_n_draft_max());
                    if (fill && slot.simple_tail.pos<0) {''')


def tests(text):
    anchor="            ref.insert(ref.end(),proposals.begin(),proposals.end());"
    text=once(text,anchor,anchor+'''
            // Only a full width-one verdict with room for another pair
            // can merge the missing row with the very next anchor.
            const auto tail=s.defer(result,4,1);
            if ((tail.pos>=0)!=(k==1 && n==1) || s.defer(result,-1,1).pos>=0 ||
                s.defer(result,3,1).pos>=0 || s.defer(result,4,0).pos>=0 ||
                s.defer(result,4,-1).pos>=0 || s.defer({},4,1).pos>=0) std::exit(1);
            if (tail.pos>=0) {
                const auto next=base+2;
                if (!tail.valid(ref,next,next-2,300) || tail.valid(ref,next-1,next-2,300) ||
                    tail.valid(ref,next,next-1,300) || tail.valid(ref,next,next-2,299) ||
                    tail.valid({},next,next-2,300) ||
                    llmcpu::SimpleTail{}.valid(ref,next,next-2,300)) std::exit(1);
                auto pair=ref;
                ++pair.back();
                if (tail.valid(pair,next,next-2,300)) std::exit(1);
                pair.pop_back();
                pair.insert(pair.end(),{tail.token,tail.anchor});
                auto replay=ref;
                replay.push_back(result.back());
                State second;
                if (pair!=replay || !second.begin(next,tail.pos,tail.anchor,1) ||
                    !second.stage({400},next) || second.missing({401})!=0 ||
                    second.defer({401},10,2).pos>=0) std::exit(1);
            }''')
    anchor='    std::puts("Draft-simple prefix and all 135 target verdict lengths passed.");'
    return once(text,anchor,'''    struct Task {
        int n_tokens_shared=0;
        bool parent=false, child=false;
        bool is_parent() const { return parent; }
        bool is_child() const { return child; }
        struct Params {
            int n_predict=4, n_cmpl=1, n_cache_reuse=0, t_max_predict_ms=-1;
            bool cache_prompt=false;
            struct Sampling {
                float temp=0;
                bool backend_sampling=false, grammar_lazy=false;
                std::string grammar, json_schema;
            } sampling;
        } params;
    } task;
    if (!State::can_pair(task)) std::exit(1);
    auto reject=[&]() {
        if (State::can_pair(task)) std::exit(1);
        task={};
    };
    task.parent=true; reject();
    task.child=true; reject();
    task.n_tokens_shared=1; reject();
    task.params.n_predict=-1; reject();
    task.params.n_predict=0; reject();
    task.params.n_cmpl=2; reject();
    task.params.cache_prompt=true; reject();
    task.params.n_cache_reuse=1; reject();
    task.params.t_max_predict_ms=1; reject();
    task.params.sampling.temp=1; reject();
    task.params.sampling.backend_sampling=true; reject();
    task.params.sampling.grammar="x"; reject();
    task.params.sampling.grammar_lazy=true; reject();
    task.params.sampling.json_schema="{}"; reject();
'''+anchor)


def render(source):
    parts=[]
    for name,edit in (("src/desktop/CMakeLists.txt",cmake),
                      ("src/desktop/simple_kv.cmake",server),
                      ("src/desktop/simple_kv.hpp",state),
                      ("src/desktop/simple_pair.cmake",None),
                      ("tests/simple_kv.inc",tests)):
        path=source/name
        parts.append(f"diff --git a/{name} b/{name}\n")
        if edit is None:
            if path.exists():
                raise ValueError("Existing source "+name)
            parts.append("new file mode 100644\n")
            old,new,base="",PAIR,"/dev/null"
        else:
            old=path.read_bytes().decode()
            new,base=edit(old),"a/"+name
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),base,"b/"+name))
    return "".join(parts).encode()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.out.open("xb") as f:
        f.write(render(a.source))
