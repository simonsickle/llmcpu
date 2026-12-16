"""Extend the four-history prefix cache to mapped Qwen2.5 1.5B and Qwen3 4B."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def change(text, old, new):
    if text.count(old)!=1:
        raise ValueError("Expected one desktop source anchor "+old)
    return text.replace(old,new)


def dense_context(text):
    text=change(text, "bool prefix_dense(const llama_context * ctx) {",
                "static bool dense_prefix_layout(const llama_context * ctx, bool four) {")
    text=change(text, '''        p.n_seq_max!=1 || (p.n_ctx_seq!=2048 && p.n_ctx_seq!=4096) ||
        p.n_ubatch!=256 || p.n_batch!=p.n_ctx_seq ||''',
                '''        p.n_seq_max!=(four ? 4u : 1u) || (p.n_ctx_seq!=2048 && p.n_ctx_seq!=4096) ||
        p.n_ubatch!=256 || p.n_batch!=(four ? 8192u : p.n_ctx_seq) ||''')
    anchor="    // The longer queue keeps complete 256-token blocks and equal pools"
    text=change(text,anchor,'''    // Four independent histories use the ordinary three-worker CPU
    // layout. Their complete blocks stay in the original KV streams.
    if (four) {
        if (p.n_ctx_seq!=2048 || p.n_threads!=3 || p.n_threads_batch!=3 ||
            std::getenv("LLMCPU_PREFIX_PARTIAL") || std::getenv("LLMCPU_ORDERED") ||
            std::getenv("LLMCPU_PANEL") || std::getenv("LLMCPU_Q4_GEMV4") ||
            std::getenv("LLMCPU_Q6_GEMV")) return false;
        if ((std::getenv("LLMCPU_AVX512") || std::getenv("LLMCPU_VNNI")) &&
            !(option("LLMCPU_AVX512","0") && option("LLMCPU_VNNI","0"))) return false;
    }

'''+anchor)
    anchor="// Only the tested Qwen3 0.6B model and single-slot attention layout."
    text=change(text,anchor,'''bool prefix_dense(const llama_context * ctx) {
    return !std::getenv("LLMCPU_PREFIX_SLOTS") && dense_prefix_layout(ctx,false);
}

'''+anchor)
    text=change(text,'''        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_DENSE") ||
        std::getenv("LLMCPU_PREFIX_BANKS") || std::getenv("LLMCPU_PREFETCH") ||''',
                '''        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_BANKS") ||
        std::getenv("LLMCPU_PREFETCH") ||''')
    anchor='''    const auto & m=ctx->get_model();
    const auto & p=ctx->get_cparams();
    const auto & h=m.hparams;
    const bool qwen=m.arch==LLM_ARCH_QWEN3 && h.n_layer()==28 && !h.n_expert &&'''
    return change(text,anchor,'''    if (std::getenv("LLMCPU_PREFIX_DENSE")) return dense_prefix_layout(ctx,true);
'''+anchor)


def dense_gate(text):
    return change(text,
        "                        llama_model_n_ctx_train(m) >= slot.n_ctx && llmcpu_slots::prefix_dense(ctx_tgt);",
        """                        llama_model_n_ctx_train(m) >= slot.n_ctx &&
                        (four_prefixes || llmcpu_slots::prefix_dense(ctx_tgt));""")


def native_patch(root):
    result=[]
    for name,transform in (("src/desktop/prefix_blocks.cmake",dense_gate),
                           ("src/desktop/slot_context.inc",dense_context)):
        text=(root/name).read_bytes().decode()
        result.append(f"diff --git a/{name} b/{name}\n")
        result.extend(unified_diff(text.splitlines(True),transform(text).splitlines(True),
                                   "a/"+name,"b/"+name))
    return "".join(result).encode()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def runtime(text):
    text = once(text, "# Complete blocks use one mapped slot, independent of parallel slot support.",
                "# Complete-block prefix histories are independent of parallel request support.")
    anchor = 'EIGHT_SLOT_MODELS = ("granite-moe", "qwen3-0.6b")\n'
    text = once(text, anchor, anchor+'PREFIX_SLOT_MODELS = (*EIGHT_SLOT_MODELS, *PREFIX_DENSE_WORKERS)\n')
    text = once(text, "not prefix_slots_host() or independent_prefix not in EIGHT_SLOT_MODELS or",
                "not prefix_slots_host() or independent_prefix not in PREFIX_SLOT_MODELS or")
    return once(text, "Four prefix slots need plain Granite or Qwen3 0.6B on Linux x86-64, ",
                "Four prefix slots need a supported Granite or Qwen model on Linux x86-64, ")


def client(text):
    text = once(text, '''        required = {"llmcpu_prefix_slots": slots, "llmcpu_prefix_block": local.PREFIX_BLOCK}
        if (ctx != local.PREFIX_CTX or partial_prefix or slot_gaps or oss_reads or
                model.name not in (local.MODEL_FILES[k] for k in local.EIGHT_SLOT_MODELS) or''',
                '''        alias = next((k for k in local.PREFIX_SLOT_MODELS if model.name == local.MODEL_FILES[k]), None)
        required = {"llmcpu_prefix_slots": slots, "llmcpu_prefix_block": local.PREFIX_BLOCK}
        if alias in local.PREFIX_DENSE_WORKERS:
            required["llmcpu_prefix_dense"] = alias
        if (alias is None or ctx != local.PREFIX_CTX or partial_prefix or slot_gaps or oss_reads or extend_rewind or''')
    text = once(text, "any(type(row[k]) is not int or row[k] != value for k, value in required.items())",
                "any(type(row[k]) is not type(value) or row[k] != value for k, value in required.items())")
    text = once(text, 'args.model not in local.EIGHT_SLOT_MODELS or args.weights != "mapped" or',
                'args.model not in local.PREFIX_SLOT_MODELS or args.weights != "mapped" or')
    text = once(text, 'return ("Four prefix slots need --reuse-prefix on granite-moe or qwen3-0.6b on Linux x86-64, "',
                '''return ("Four prefix slots need --reuse-prefix on granite-moe, qwen3-0.6b, "
                "qwen2.5-1.5b or qwen3-4b on Linux x86-64, "''')
    text = once(text, '    dense = args.model if args.slots > 1 and args.model in local.DENSE_SLOT_WORKERS else None',
                '''    # Qwen2.5 also supports concurrent requests. Prefix slots keep
    # histories for a single active request and use the prefix policy.
    dense = (args.model if prefix_mode is None and args.slots > 1 and
             args.model in local.DENSE_SLOT_WORKERS else None)''')
    text = once(text, '''                            "On Linux x86-64 add --slots 4 for four prompt histories on granite-moe "
                            "or qwen3-0.6b with --ctx 2048 and three workers. Replies are sequential.")''',
                '''                            "On Linux x86-64 add --slots 4 for four prompt histories on granite-moe, "
                            "qwen3-0.6b, qwen2.5-1.5b or qwen3-4b. Use --ctx 2048 and three workers. "
                            "Replies are sequential.")''')
    return once(text, '''                   help="Shared workers, up to 16 for parallel Granite and 64 for parallel or 2048-token "
                        "prefix Qwen2.5. Dense Qwen prefix modes at 4096 select three workers.")''',
                '''                   help="Shared workers, up to 16 for parallel Granite and 64 for parallel or single-slot "
                        "2048-token prefix Qwen2.5. Four prefix slots and 4096-token dense Qwen prefix modes "
                        "use three workers.")''')


CLI = r'''    def test_four_prefix_cli(self):
        aliases = ("granite-moe", "qwen3-0.6b", "qwen2.5-1.5b", "qwen3-4b")
        self.assertEqual(set(local.PREFIX_SLOT_MODELS), set(aliases))
        with patch.object(local, "prefix_slots_host", return_value=True) as host, \
                patch.object(bp, "run", return_value=[]) as run:
            for alias in aliases:
                cmd = ["batch_prompts.py", alias, "--reuse-prefix", "--slots", "4"]
                with patch.object(sys, "argv", cmd):
                    bp.main()
                    args = run.call_args.args[0]
                    self.assertEqual((args.slots, args.ctx, args.weights, args.threads), (4, 2048, "mapped", 3))
                    self.assertEqual(run.call_args.kwargs, dict(prefix_mode="reuse", prefix_window=1))
                run.reset_mock()
                for extra in ("--weights repack", "--ctx 4096", "--ctx 256", "--tuned-ops", "--live",
                              "--slot-gaps", "--partial-prefix", "--prefix-window 4", "--threads 2",
                              "--threads 4", "--answer-only", "--extend-rewind"):
                    with self.subTest(alias=alias, extra=extra), patch.object(sys, "argv", cmd + extra.split()), \
                            patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                        bp.main()
                    self.assertEqual(stop.exception.code, 2)
                cmd[2] = "--recompute-prefix"
                with patch.object(sys, "argv", cmd), patch.object(sys, "stderr", io.StringIO()), \
                        self.assertRaises(SystemExit):
                    bp.main()
                cmd[2] = "--reuse-prefix"
                host.return_value = False
                with patch.object(sys, "argv", cmd), patch.object(sys, "stderr", io.StringIO()), \
                        self.assertRaises(SystemExit):
                    bp.main()
                host.return_value = True
                run.assert_not_called()
            for alias in ("qwen2.5-1.5b-q5", "gpt-oss-20b"):
                with patch.object(sys, "argv", [cmd[0], alias, *cmd[2:]]), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                    bp.main()
            run.assert_not_called()

'''


MARKERS = '''    def test_dense_four_prefix_markers(self):
        client = Mock()
        for name in ("qwen2.5-1.5b", "qwen3-4b"):
            model = Path(local.MODEL_FILES[name])
            props, rows = pool(model)
            props["total_slots"] = 4
            valid = [dict(rows[0], id=i, llmcpu_prefix_slots=4, llmcpu_prefix_dense=name) for i in range(4)]
            other = "qwen2.5-1.5b" if name == "qwen3-4b" else "qwen3-4b"
            for i in range(4):
                for change in (None, dict(llmcpu_prefix_dense=other), dict(llmcpu_prefix_dense=True),
                               dict(llmcpu_prefix_slots=4.0), dict(llmcpu_prefix_block=256.0),
                               dict(llmcpu_prefix_partial=32), dict(llmcpu_slot_policy="exact"),
                               dict(llmcpu_prefix_rewind="even-384")):
                    rows = [r.copy() for r in valid]
                    if change is None:
                        del rows[i]["llmcpu_prefix_dense"]
                    else:
                        rows[i].update(change)
                    client.json.side_effect = [props, rows]
                    with self.subTest(name=name, slot=i, change=change), self.assertRaises(RuntimeError):
                        bp.verify_pool(client, 4, 2048, model, prefix=True)
            client.json.side_effect = [props, valid]
            with self.assertRaises(RuntimeError):
                bp.verify_pool(client, 4, 2048, model, prefix=True, extend_rewind=True)

'''


def tests(text):
    old = text[text.index("    def test_four_prefix_cli(self):"):text.index("    def test_prefix_slot_choice(self):")]
    text = once(text, old, CLI)
    text = once(text, '''    def test_four_prefix_online(self):
        name = "qwen3-0.6b"''',
                MARKERS+'''    def test_four_prefix_online(self):
        for name in local.PREFIX_SLOT_MODELS:
            for raw in (True, False):
                with self.subTest(name=name, raw=raw):
                    self._four_prefix_online(name, raw)

    def _four_prefix_online(self, name, raw):''')
    text = once(text, '''        args = argparse.Namespace(model=name, slots=4, ctx=2048, weights="mapped", raw=True,''',
                '''        args = argparse.Namespace(model=name, slots=4, ctx=2048, weights="mapped", raw=raw,''')
    text = once(text, '''            replies = [props, [dict(rows[0], id=i, llmcpu_prefix_slots=4) for i in range(4)]]
            for i, ids in enumerate(prompts):''',
                '''            dense = dict(llmcpu_prefix_dense=name) if name in local.PREFIX_DENSE_WORKERS else {}
            replies = [props, [dict(rows[0], id=i, llmcpu_prefix_slots=4, **dense) for i in range(4)]]
            for i, ids in enumerate(prompts):
                if not raw:
                    replies.append(dict(prompt=f"chat {i}"))''')
    text = once(text, '''            self.assertEqual(launch.call_args.kwargs["independent_slots"], 4)

    def test_four_prefix_environment(self):
        name = "granite-moe"''',
                '''            self.assertEqual(launch.call_args.kwargs["independent_slots"], 4)
            self.assertIsNone(launch.call_args.kwargs["independent_alias"])

    def test_four_prefix_environment(self):
        for name in local.PREFIX_SLOT_MODELS:
            with self.subTest(name=name):
                self._four_prefix_environment(name)

    def _four_prefix_environment(self, name):''')
    text = once(text, '''                                        "LLMCPU_PREFIX_PARTIAL":name, "LLMCPU_PREFIX_SLOTS":"2"}, clear=True):''',
                '''                                        "LLMCPU_SLOT_DENSE":name, "LLMCPU_PREFIX_DENSE":"stale",
                                        "LLMCPU_PREFIX_PARTIAL":name, "LLMCPU_PREFIX_SLOTS":"2"}, clear=True):''')
    text = once(text, '''            for key in ("SLOT_POLICY", "SLOT_GAPS", "PREFIX_PARTIAL", "PREFETCH"):''',
                '''            self.assertEqual(env.get("LLMCPU_PREFIX_DENSE"),
                             name if name in local.PREFIX_DENSE_WORKERS else None)
            for key in ("SLOT_POLICY", "SLOT_DENSE", "SLOT_GAPS", "PREFIX_PARTIAL", "PREFETCH"):''')
    text = once(text, '''                        dict(independent_prefix="qwen3-4b"), dict(matrix_rows=64)):''',
                '''                        dict(independent_prefix="qwen3-4b" if name != "qwen3-4b" else "granite-moe"),
                        dict(independent_alias=name), dict(matrix_rows=64)):''')
    anchor = '''            proc.reset_mock()
            for bad in (dict(threads=2), dict(independent_partial=True), dict(ctx=4096), dict(tuned_ops=True),'''
    text = once(text, anchor, '''            with patch.dict(os.environ, {"LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}), local.running(**opts):
                pass
            fallback = proc.call_args.kwargs["env"]
            self.assertEqual((fallback["LLMCPU_AVX512"], fallback["LLMCPU_VNNI"]), ("0", "0"))
            for key in ("PREFIX_BLOCKS", "KV_PAGES", "PREFIX_SLOTS", "PREFIX_DENSE"):
                self.assertEqual(fallback.get("LLMCPU_"+key), env.get("LLMCPU_"+key))
'''+anchor)
    anchor = '''            with patch.object(Package, "stat", return_value=Mock(st_size=1)), self.assertRaises(ValueError),'''
    return once(text, anchor, '''            with patch.dict(os.environ, {"LLMCPU_AVX512":"0"}), self.assertRaises(ValueError), \\
                    local.running(**opts):
                pass
'''+anchor)


def client_patch(root):
    parts = []
    for name, edit in (("scripts/batch_prompts.py", client), ("scripts/local.py", runtime),
                       ("tests/test_prefix_blocks.py", tests)):
        old = (root/name).read_bytes().decode()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(name)
        parts.append(f"diff --git a/{name} b/{name}\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+name, "b/"+name))
    return "".join(parts).encode()


def render(root):
    return client_patch(root)+native_patch(root)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    delta = render(args.source)
    with args.output.open("xb") as f:
        f.write(delta)
