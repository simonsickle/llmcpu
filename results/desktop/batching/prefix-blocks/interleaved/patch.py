"""Generate the four-slot full-block launcher and CPU integration."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


HEADER = r'''bool prefix_slots(const llama_context * ctx);

// A slot is a retained document, not an extra generation worker. Reject
// concurrent tasks and implicit or wrapped IDs before the server selects
// a slot. The JSON Lines client reserves two additional context positions.
template<class Slots, class Task>
bool prefix_request(const Slots & slots, const Task & task) {
    if (slots.size()!=4 || task.id_slot<0 || task.id_slot>=4 || task.is_parent() ||
        task.is_child() || task.n_tokens_shared || task.params.n_cache_reuse ||
        task.params.n_cmpl!=1 || task.params.sampling.temp!=0 ||
        task.params.sampling.backend_sampling || task.params.n_predict<1 ||
        task.n_tokens()<1 || task.n_tokens()>2046-task.params.n_predict) return false;
    for (int i=0; i<4; ++i) {
        const auto & slot=slots[i];
        if (!slot.llmcpu_prefix_slots || slot.id!=i || slot.is_processing()) return false;
    }
    return true;
}

'''

CONTEXT = r'''// Each document has its own unquantized K/V stream. Never offer this
// profile to the concurrent decode scheduler or the partial-prefix paths.
bool prefix_slots(const llama_context * ctx) {
#if defined(__linux__) && defined(__x86_64__)
    if (!ctx || !option("LLMCPU_PREFIX_SLOTS","4") || !option("LLMCPU_KV_PAGES","1") ||
        !option("LLMCPU_INDEPENDENT","kv") || !option("LLMCPU_BATCH_MIN","2") ||
        !option("LLMCPU_MATRIX_ROWS","0") || std::getenv("LLMCPU_PREFIX_PARTIAL") ||
        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_DENSE") ||
        std::getenv("LLMCPU_PREFIX_BANKS") || std::getenv("LLMCPU_PREFETCH") ||
        std::getenv("LLMCPU_SLOT_POLICY") || std::getenv("LLMCPU_SLOT_DENSE") ||
        std::getenv("LLMCPU_SLOT_GAPS") || std::getenv("LLMCPU_SLOT_OSS") ||
        std::getenv("LLMCPU_KV512") || std::getenv("LLMCPU_FA512") ||
        std::getenv("LLMCPU_GROUPED_KV") || std::getenv("LLMCPU_NO_F32")) return false;
    const auto & m=ctx->get_model();
    const auto & p=ctx->get_cparams();
    const auto & h=m.hparams;
    const bool qwen=m.arch==LLM_ARCH_QWEN3 && h.n_layer()==28 && !h.n_expert &&
                    m.ftype()==LLAMA_FTYPE_MOSTLY_Q8_0 && m.vocab.n_tokens()==151936;
    const bool granite=m.arch==LLM_ARCH_GRANITE_MOE && h.n_layer()==24 && h.n_expert==32 &&
                       m.ftype()==LLAMA_FTYPE_MOSTLY_Q4_K_M && m.vocab.n_tokens()==49155;
    if (!(qwen || granite) || h.n_embd!=1024 || h.n_swa || m.n_gpu_layers() ||
        m.load_mode()!=LLAMA_LOAD_MODE_MMAP || p.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT ||
        p.training || p.embeddings || p.embeddings_nextn || !p.causal_attn ||
        p.kv_unified || p.kv_quantized || p.moe_random_routing || p.n_seq_max!=4 ||
        p.n_ctx_seq!=2048 || p.n_ubatch!=256 || p.n_batch!=8192 ||
        p.n_outputs_max_per_seq!=1 || p.n_threads!=3 || p.n_threads_batch!=3 ||
        !plain_kv(ctx)) return false;
    const uint32_t width=granite ? 64u : 128u;
    for (uint32_t i=0; i<h.n_layer(); ++i) {
        if (h.n_head(i)!=16 || h.n_head_kv(i)!=8 ||
            h.n_embd_head_k(i)!=width || h.n_embd_head_v(i)!=width) return false;
    }
    return true;
#else
    (void)ctx;
    return false;
#endif
}

'''

PROFILE = r'''            // Independent histories share the mapped weights. The server
            // must otherwise satisfy all the one-slot block constraints.
            const bool four_prefixes = params_base.n_parallel == 4 && params_base.cont_batching &&
                params_base.no_extra_bufts && params_base.load_mode == LLAMA_LOAD_MODE_MMAP &&
                slot.n_ctx == 2048 && llmcpu_slots::prefix_slots(ctx_tgt);
            const bool one_prefix = params_base.n_parallel == 1 && !std::getenv("LLMCPU_PREFIX_SLOTS");
'''

CHECK = r'''    # The ordinary scheduler permits wrapping out-of-range IDs and mixing
    # requests. Keep one document active and reject incompatible tasks.
    replace_once(SERVER_TEXT "                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());" [=[
                    if (!slots.empty() && slots.front().llmcpu_prefix_slots &&
                            (task.type != SERVER_TASK_TYPE_COMPLETION || !get_task_lora(task).empty() ||
                             !llmcpu_slots::prefix_request(slots,task))) {
                        send_error(task, "Expected one explicit CPU prefix slot", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());
]=])
'''


def change(text,old,new):
    if text.count(old)!=1:
        raise ValueError("Expected one desktop source anchor "+old)
    return text.replace(old,new)


def native_patch(root):
    names = ["src/desktop/"+k for k in ("prefix_blocks.cmake","slot_context.inc","slots.hpp")]
    before = {k:(root/k).read_text() for k in names}
    cmake,context,header = names
    text = before[cmake]
    text = change(text,"    bool llmcpu_blocks = false;",
                  "    bool llmcpu_blocks = false;\n    bool llmcpu_prefix_slots = false;")
    anchor = '            if (llmcpu_slots::option("LLMCPU_PREFIX_BLOCKS","1")'
    text = change(text,anchor,PROFILE+anchor)
    text = change(text,"params_base.n_parallel == 1 && params_base.n_gpu_layers == 0",
                  "(one_prefix || four_prefixes) && params_base.n_gpu_layers == 0")
    text = change(text,"llama_n_seq_max(ctx_tgt) == 1 &&",
                  "llama_n_seq_max(ctx_tgt) == uint32_t(params_base.n_parallel) &&")
    anchor = "                slot.llmcpu_partial = slot.llmcpu_blocks && mapped && ("
    text = change(text,anchor,"                slot.llmcpu_prefix_slots = four_prefixes && slot.llmcpu_blocks;\n"+anchor)
    anchor = '        if (llmcpu_blocks) res["llmcpu_prefix_block"] = llmcpu_prefix::block;'
    text = change(text,anchor,anchor+'\n        if (llmcpu_prefix_slots) res["llmcpu_prefix_slots"] = 4;')
    anchor = "    # Do not retry a prefix with a smaller batch."
    text = change(text,anchor,CHECK+anchor)
    text = change(text,"slots.size() == 1 && slots.front().llmcpu_blocks",
                  "!slots.empty() && slots.front().llmcpu_blocks")
    ctx = "policy supported(const llama_context * ctx) {"
    hdr = "policy supported(const llama_context * ctx);"
    after = {cmake:text,context:change(before[context],ctx,CONTEXT+ctx),
             header:change(before[header],hdr,HEADER+hdr)}
    result = []
    for name in names:
        result.append(f"diff --git a/{name} b/{name}\n")
        result.extend(unified_diff(before[name].splitlines(True),after[name].splitlines(True),
                                   "a/"+name,"b/"+name))
    return "".join(result).encode()


def once(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old,new)


def runtime(text):
    anchor = "@contextlib.contextmanager\ndef running("
    text = once(text, anchor, '''def prefix_slots_host():
    return (sys.platform == "linux" and hasattr(os, "uname") and
            os.uname().machine.lower() in ("x86_64", "amd64"))


'''+anchor)
    text = once(text, '''    if independent_prefix is not None:
        if independent_prefix == PREFIX_OSS and''', '''    prefix_slots = independent_prefix is not None and independent_slots == 4
    if independent_prefix is not None:
        if prefix_slots and (
                not prefix_slots_host() or independent_prefix not in EIGHT_SLOT_MODELS or
                type(threads) is not int or threads != 3 or ctx != PREFIX_CTX or
                independent_alias is not None or independent_partial or tuned_ops or slot_gaps or
                batch_threads is not None and type(batch_threads) is not int or
                batch_min is not None or expert_rows is not None or matrix_rows is not None or
                expert_strip is not None or bench or profile or park_idle or create or pack_dir or
                (env.get("LLMCPU_AVX512"), env.get("LLMCPU_VNNI")) not in ((None, None), ("0", "0"))):
            raise ValueError("Four prefix slots need plain Granite or Qwen3 0.6B on Linux x86-64, "
                             "2048 positions, three workers and automatic or AVX2 dispatch.")
        if independent_prefix == PREFIX_OSS and''')
    text = once(text, '                independent_slots != 1 or type(ctx) is not int or ctx not in PREFIX_CONTEXTS[independent_prefix] or',
                '''                independent_slots not in (1, 4) or type(ctx) is not int or
                ctx not in PREFIX_CONTEXTS[independent_prefix] or''')
    text = once(text, '            raise ValueError("Prefix blocks need one plain mapped slot and a supported model context.")',
                '''            raise ValueError("Prefix blocks need plain mapped slots and a supported model context.")
        if prefix_slots and model.stat().st_size != fetch_desktop.SINGLE_FILE_BYTES[independent_prefix]:
            raise ValueError(f"Four prefix slots require the bundled {independent_prefix} file.")''')
    return once(text, '''        elif independent_slots > 1:
            env["LLMCPU_SLOT_POLICY"] = "exact"''', '''        elif prefix_slots:
            # The client issues one request at a time. Each slot keeps its
            # own history and the ordinary single-request scheduling policy.
            env.update(LLMCPU_PREFIX_SLOTS="4", LLMCPU_KV_PAGES="1")
        elif independent_slots > 1:
            env["LLMCPU_SLOT_POLICY"] = "exact"''')


VERIFY = '''    if prefix and slots == 4:
        required = {"llmcpu_prefix_slots": slots, "llmcpu_prefix_block": local.PREFIX_BLOCK}
        if (ctx != local.PREFIX_CTX or partial_prefix or slot_gaps or oss_reads or
                model.name not in (local.MODEL_FILES[k] for k in local.EIGHT_SLOT_MODELS) or
                any(type(row["id"]) is not int or
                    {k for k in row if k.startswith("llmcpu_")} != required.keys() or
                    any(type(row[k]) is not int or row[k] != value for k, value in required.items())
                    for row in rows)):
            raise RuntimeError("Missing four independent prefix caches. Rebuild the bundled desktop server.")
        return
    if any("llmcpu_prefix_slots" in row for row in rows):
        raise RuntimeError("Unexpected prefix slot count.")
'''


QUEUE = '''def prefix_slot(previous, touched, ids):
    # Break ties in favor of the most recent hit or the oldest miss.
    hits = [reusable(prior, ids) for prior in previous]
    slot = max(range(len(previous)), key=lambda i: (hits[i], touched[i] if hits[i] else -touched[i]))
    # If only an opening section matches, preserve that branch while
    # another slot has no complete, nonterminal block worth retaining.
    limit = min(len(previous[slot]), len(ids)) - 1
    if not hits[slot] or hits[slot] + local.PREFIX_BLOCK <= limit:
        free = [i for i, prior in enumerate(previous) if len(prior) <= local.PREFIX_BLOCK]
        if free:
            return min(free, key=touched.__getitem__)
    return slot


def prefix_slots_queue(client, items, ctx, raw):
    previous = [[] for _ in range(4)]
    touched = [0] * 4
    # Do not read another line until this reply has been delivered.
    for index, item in enumerate(items, 1):
        ids = prompt_ids(client, item, ctx, raw)
        slot = prefix_slot(previous, touched, ids)
        reply = complete_ids(client, item, slot, ids, previous[slot])
        previous[slot] = ids
        touched[slot] = index
        yield reply


'''


def client(text):
    text = once(text, '    if oss_reads:\n', VERIFY+'    if oss_reads:\n')
    text = once(text, '\ndef prefix_queue(', '\n'+QUEUE+'def prefix_queue(')
    anchor = 'def prefix_options_error(args, mode, window):\n'
    text = once(text, anchor, anchor+'''    if mode is not None and args.slots == 4 and (
            type(args.slots) is not int or not local.prefix_slots_host() or mode != "reuse" or
            args.model not in local.EIGHT_SLOT_MODELS or args.weights != "mapped" or
            type(args.ctx) is not int or args.ctx != local.PREFIX_CTX or
            args.threads is not None and (type(args.threads) is not int or args.threads != 3) or
            window not in (None, 1) or vars(args).get("live")):
        return ("Four prefix slots need --reuse-prefix on granite-moe or qwen3-0.6b on Linux x86-64, "
                "--ctx 2048 --threads 3 --weights mapped. Omit --prefix-window and --live.")
''')
    text = once(text, '    threads, mask = local.cpu_options(model, 3 if partial_prefix or tuned or dense_long else args.threads, args.mask)',
                '''    prefix_slots = prefix_mode is not None and args.slots == 4
    fixed = partial_prefix or tuned or dense_long or prefix_slots
    threads, mask = local.cpu_options(model, 3 if fixed else args.threads, args.mask)''')
    text = once(text, '        elif prefix:\n', '''        elif prefix_slots:
            yield from prefix_slots_queue(client, items, args.ctx, args.raw)
        elif prefix:
''')
    text = once(text, '                   help="CPU requests in flight. Use 8 with --ctx 256 and repacked Granite or Qwen3 0.6B.")',
                '''                   help="CPU requests in flight, or saved prompts with --reuse-prefix. "
                        "Use 8 with --ctx 256 and repacked Granite or Qwen3 0.6B.")''')
    text = once(text, '                       help="Reuse complete 256-token blocks shared with the preceding prompt.")',
                '''                       help="Reuse complete 256-token blocks shared with the preceding prompt. "
                            "On Linux x86-64 add --slots 4 for four prompt histories on granite-moe "
                            "or qwen3-0.6b with --ctx 2048 and three workers. Replies are sequential.")''')
    text = once(text, '                   args.slots != 1 or args.weights != "mapped"):',
                '                   args.slots not in (1, 4) or args.weights != "mapped"):')
    return once(text, '    if args.partial_prefix:\n        args.threads = 3',
                '    if args.partial_prefix or (prefix and args.slots == 4):\n        args.threads = 3')


TESTS = r'''    def test_four_prefix_cli(self):
        with patch.object(local, "prefix_slots_host", return_value=True) as host, \
                patch.object(bp, "run", return_value=[]) as run:
            for alias in local.EIGHT_SLOT_MODELS:
                cmd = ["batch_prompts.py", alias, "--reuse-prefix", "--slots", "4"]
                with patch.object(sys, "argv", cmd):
                    bp.main()
                    args = run.call_args.args[0]
                    self.assertEqual((args.slots, args.ctx, args.weights, args.threads), (4, 2048, "mapped", 3))
                    self.assertEqual(run.call_args.kwargs, dict(prefix_mode="reuse", prefix_window=1))
            run.reset_mock()
            for extra in ("--weights repack", "--ctx 4096", "--ctx 256", "--tuned-ops",
                          "--slot-gaps", "--partial-prefix", "--prefix-window 4", "--threads 2",
                          "--threads 4", "--answer-only"):
                with self.subTest(extra=extra), patch.object(sys, "argv", cmd + extra.split()), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bp.main()
                self.assertEqual(stop.exception.code, 2)
            for alias in ("qwen2.5-1.5b", "qwen3-4b", "gpt-oss-20b"):
                with patch.object(sys, "argv", [cmd[0], alias, *cmd[2:]]), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                    bp.main()
            host.return_value = False
            with patch.object(sys, "argv", cmd), patch.object(sys, "stderr", io.StringIO()), \
                    self.assertRaises(SystemExit):
                bp.main()
            run.assert_not_called()

    def test_prefix_slot_choice(self):
        a = [1]*256 + [2]*257
        b = [1]*256 + [3]*257
        c = [1]*256 + [4]*257
        d = [5]*513
        # Preserve another document sharing only the opening section.
        self.assertEqual(bp.prefix_slot([a, [], [], []], [1, 0, 0, 0], b), 1)
        self.assertEqual(bp.prefix_slot([a, b, [], []], [1, 2, 0, 0], a[:-1]+[99]), 0)
        self.assertEqual(bp.prefix_slot([a, b, [], []], [1, 2, 0, 0], c[:512]), 1)
        self.assertEqual(bp.prefix_slot([a, b, d, [7]*513], [4, 3, 1, 2], c), 0)
        self.assertEqual(bp.prefix_slot([a, b, d, [7]*513], [4, 3, 1, 2], [8]*513), 2)
        self.assertEqual(bp.prefix_slot([a, b, d, [7]*256], [1, 3, 2, 4], [8]*513), 3)

    def test_four_prefix_markers(self):
        model = Path(local.MODEL_FILES["granite-moe"])
        client = Mock()
        for bad in (None, {"llmcpu_slot_policy": "exact"}, {"llmcpu_prefix_slots": 4.0},
                    {"llmcpu_prefix_block": 128}, {"llmcpu_prefix_partial": 16},
                    {"llmcpu_prefix_slots": None}, {"llmcpu_slot_gaps": "rows-v3"},
                    {"llmcpu_prefix_reads": "layer"}, {"llmcpu_prefix_dense": "qwen3-4b"}):
            props, rows = pool(model)
            props["total_slots"] = 4
            rows = [dict(rows[0], id=i, llmcpu_prefix_slots=4) for i in range(4)]
            client.json.side_effect = [props, rows]
            if bad is None:
                bp.verify_pool(client, 4, 2048, model, prefix=True)
            else:
                rows[3].update(bad)
                with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                    bp.verify_pool(client, 4, 2048, model, prefix=True)
        props, rows = pool(model)
        rows[0].update(llmcpu_prefix_slots=4)
        client.json.side_effect = [props, rows]
        with self.assertRaises(RuntimeError):
            bp.verify_pool(client, 1, 2048, model, prefix=True)

    def test_four_prefix_online(self):
        name = "qwen3-0.6b"
        model = Path(local.MODEL_FILES[name])
        args = argparse.Namespace(model=name, slots=4, ctx=2048, weights="mapped", raw=True,
                                  steps=4, threads=None, mask=None)
        docs = [1, 2, 3, 4, 2, 1, 5, 4, 3, 1]
        slots = [0, 1, 2, 3, 1, 0, 2, 3, 1, 0]
        cached = [0, 0, 0, 0, 512, 512, 0, 512, 0, 512]
        prompts = [[k]*512 + [i] for i, k in enumerate(docs)]
        read = []
        def lines():
            for i in range(len(docs)):
                read.append(i)
                yield json.dumps(dict(prompt=f"q{i}", id=i%2))
        with patch.object(local, "prefix_slots_host", return_value=True), \
                patch.object(local, "resolve_model", return_value=model), \
                patch.object(local, "running") as launch, patch.object(bp, "ThreadPoolExecutor") as workers:
            client = launch.return_value.__enter__.return_value
            props, rows = pool(model)
            props["total_slots"] = 4
            replies = [props, [dict(rows[0], id=i, llmcpu_prefix_slots=4) for i in range(4)]]
            for i, ids in enumerate(prompts):
                replies.extend([dict(tokens=ids), dict(answer(len(ids), cached[i]), id_slot=slots[i], content=str(i))])
            client.json.side_effect = replies
            results = bp.run(args, lines(), prefix_mode="reuse")
            for i in range(len(docs)):
                row = next(results)
                self.assertEqual((row["id"], row["response"]), (i%2, str(i)))
                self.assertEqual(read, list(range(i+1)))
                uri, sent = client.json.call_args.args
                self.assertEqual((uri, sent["id_slot"], sent["prompt"]), ("/completion", slots[i], prompts[i]))
                self.assertIs(sent["cache_prompt"], i>=4)
            self.assertIsNone(next(results, None))
            workers.assert_not_called()
            self.assertEqual(launch.call_args.args[2], 3)
            self.assertEqual(launch.call_args.kwargs["independent_prefix"], name)
            self.assertEqual(launch.call_args.kwargs["independent_slots"], 4)

    def test_four_prefix_environment(self):
        name = "granite-moe"
        class Package(type(Path())):
            def stat(self):
                return Mock(st_size=local.fetch_desktop.SINGLE_FILE_BYTES[name])

        opts = dict(model=Package(local.MODEL_FILES[name]), backend="cpu", threads=3, ctx=2048, one_shot=True,
                    independent_slots=4, weights="mapped", independent_prefix=name)
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "prefix_slots_host", return_value=True), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as proc, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, {"LLMCPU_SLOT_POLICY":"exact", "LLMCPU_KV_PAGES":"0",
                                        "LLMCPU_PREFIX_PARTIAL":name, "LLMCPU_PREFIX_SLOTS":"2"}, clear=True):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            proc.return_value.poll.return_value = None
            with local.running(**opts):
                pass
            env = proc.call_args.kwargs["env"]
            cmd = proc.call_args.args[0]
            for key, value in (("PREFIX_BLOCKS", "1"), ("KV_PAGES", "1"), ("PREFIX_SLOTS", "4")):
                self.assertEqual(env["LLMCPU_"+key], value)
            for key in ("SLOT_POLICY", "SLOT_GAPS", "PREFIX_PARTIAL", "PREFETCH"):
                self.assertNotIn("LLMCPU_"+key, env)
            for key, value in (("--parallel", 4), ("-c", 8192), ("--ubatch-size", 256), ("--batch-size", 8192)):
                self.assertEqual(cmd[cmd.index(key)+1], str(value))
            proc.reset_mock()
            for bad in (dict(threads=2), dict(independent_partial=True), dict(ctx=4096), dict(tuned_ops=True),
                        dict(slot_gaps=True), dict(weights="repack"), dict(batch_threads=4), dict(bench=True),
                        dict(independent_prefix="qwen3-4b"), dict(matrix_rows=64)):
                with self.subTest(bad=bad), self.assertRaises(ValueError), local.running(**{**opts, **bad}):
                    pass
            with patch.object(Package, "stat", return_value=Mock(st_size=1)), self.assertRaises(ValueError), \
                    local.running(**opts):
                pass
            proc.assert_not_called()

'''


def tests(text):
    text = once(text, "Offline controls for a single mapped slot with 256-token prompt blocks.",
                "Offline controls for mapped slots with 256-token prompt blocks.")
    text = once(text, '                    bad.append(["granite-moe", flag, option, value])',
                '''                    if not (flag == "--reuse-prefix" and option == "--slots" and value == "4"):
                        bad.append(["granite-moe", flag, option, value])''')
    anchor = "    def test_long_contexts(self):"
    return once(text, anchor, TESTS+anchor)


def client_patch(root):
    parts = []
    for name, edit in (("scripts/batch_prompts.py", client),("scripts/local.py", runtime),
                       ("tests/test_prefix_blocks.py", tests)):
        old = (root/name).read_bytes().decode()
        new = edit(old)
        if new==old or not new.endswith("\n"):
            raise ValueError(name)
        parts.append(f"diff --git a/{name} b/{name}\n")
        parts.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+name,"b/"+name))
    return "".join(parts).encode()


def render(root):
    return client_patch(root)+native_patch(root)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    with args.output.open("xb") as f:
        f.write(render(args.source))
