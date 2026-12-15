    llmcpu_slots::policy slot_policy() const {
        using namespace llmcpu_slots;
        auto mode=slots.empty() ? native : slots.front().llmcpu_mode;
        if (mode==native || spec || mctx || batch.has_embd()) return native;
        for (const auto & slot : slots) {
            if (!slot.is_processing()) continue;
            const auto & task=slot.task;
            // A parent may activate children in decode() before a later
            // view is rendered. Leave coupled requests entirely alone.
            if (!task || task->type!=SERVER_TASK_TYPE_COMPLETION || task->is_child() ||
                task->is_parent() || task->n_tokens_shared || task->params.n_cmpl!=1 ||
                !slot.lora.empty() || !slot.inp_embd.empty() || slot.audio_stream ||
                slot.rt || task->params.return_progress) return native;
            if (task->params.cache_prompt || task->params.sampling.temp!=0 ||
                task->params.sampling.backend_sampling) mode=serial;
        }
        for (const auto & row : batch.tokens) {
            if (row.i_embd>=0 || row.span || row.span_type || row.attn_scope ||
                row.id_slot<0 || row.id_slot>=params_base.n_parallel) return native;
        }
        return mode;
    }
