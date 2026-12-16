"""Extend complete prefix blocks on two mapped dense Qwen models to 4096 positions."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(body, old, new):
    if body.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return body.replace(old, new)


def context(body):
    body = once(body, '''        p.n_seq_max!=1 || p.n_ctx_seq!=2048 || p.n_ubatch!=256 || p.n_batch!=2048 ||
        p.n_outputs_max_per_seq!=1 || !worker_layout(p.n_threads,p.n_threads_batch,false,false) ||''',
                '''        p.n_seq_max!=1 || (p.n_ctx_seq!=2048 && p.n_ctx_seq!=4096) ||
        p.n_ubatch!=256 || p.n_batch!=p.n_ctx_seq ||
        p.n_outputs_max_per_seq!=1 || !worker_layout(p.n_threads,p.n_threads_batch,false,false) ||''')
    marker = '''        !dense_qwen(ctx,"LLMCPU_PREFIX_DENSE")) return false;'''
    return once(body, marker, marker + '''

    // The longer queue keeps complete 256-token blocks and equal pools
    // of three workers. The partial-block experiment stays at 2048.
    if (p.n_ctx_seq==4096 && (p.n_threads!=3 || std::getenv("LLMCPU_PREFIX_PARTIAL"))) return false;''')


def server(body):
    return once(body, '''                    slot.llmcpu_blocks = plain && mapped && slot.n_ctx == 2048 && !llama_model_n_swa(m) &&
                        llama_model_n_ctx_train(m) >= 2048 && llmcpu_slots::prefix_dense(ctx_tgt);''',
                '''                    slot.llmcpu_blocks = plain && mapped && (slot.n_ctx == 2048 || slot.n_ctx == 4096) &&
                        llama_n_ctx_seq(ctx_tgt) == uint32_t(slot.n_ctx) && !llama_model_n_swa(m) &&
                        llama_model_n_ctx_train(m) >= slot.n_ctx && llmcpu_slots::prefix_dense(ctx_tgt);''')


def local(body):
    body = once(body, 'PREFIX_CTX = 2048\n', 'PREFIX_CTX = 2048\nPREFIX_DENSE_LONG = 4096\n')
    body = once(body, '**{name: (PREFIX_CTX,) for name in PREFIX_DENSE_WORKERS}',
                '**{name: (PREFIX_CTX, PREFIX_DENSE_LONG) for name in PREFIX_DENSE_WORKERS}')
    marker = '''                raise ValueError(f"Use 1–{limit} workers for prefix blocks on {independent_prefix}.")'''
    return once(body, marker, marker + '''
            if ctx == PREFIX_DENSE_LONG and threads != 3:
                raise ValueError(f"Use three workers for 4096-token prefix blocks on {independent_prefix}.")''')


def batch(body):
    marker = '''        return f"Use 1–{limit} workers for prefix blocks on {model}."'''
    body = once(body, marker, marker + '''
    if mode and args.ctx == local.PREFIX_DENSE_LONG and args.threads not in (None, 3):
        return f"Use --threads 3 with --ctx 4096 for prefix blocks on {model}."''')
    body = once(body, '''    threads, mask = local.cpu_options(model, 3 if partial_prefix or tuned else args.threads, args.mask)''',
                '''    dense_long = (prefix_mode is not None and args.model in local.PREFIX_DENSE_WORKERS and
                  args.ctx == local.PREFIX_DENSE_LONG)
    threads, mask = local.cpu_options(model, 3 if partial_prefix or tuned or dense_long else args.threads, args.mask)''')
    body = once(body, '''        'Qwen2.5 1.5B and Qwen3 4B use 2048 tokens for prefix modes. ''' + "'",
                '''        'Qwen2.5 1.5B and Qwen3 4B also support 4096 positions with three workers and complete blocks. ''' + "'")
    body = once(body, '''                   help="Shared workers, up to 16 for parallel Granite and 64 for parallel or prefix Qwen2.5")''',
                '''                   help="Shared workers, up to 16 for parallel Granite and 64 for parallel or 2048-token "
                        "prefix Qwen2.5. Dense Qwen prefix modes at 4096 select three workers.")''')
    return once(body, '''        p.error("Use --slots 1 --weights mapped with a prefix context of 2048 or 4096 for granite-moe "
                "or 2048, 4096 or 8192 for qwen3-0.6b. Other prefix models require 2048.")''',
                '''        contexts = ", ".join(str(n) for n in local.PREFIX_CONTEXTS[args.model])
        p.error(f"Use --slots 1 --weights mapped with --ctx chosen from {contexts} for {args.model}.")''')


CASES = r'''    def test_dense_long_queue(self):
        with patch.object(local, "resolve_model") as resolve, patch.object(local, "running") as launch, \
                patch.object(local, "cpu_options", return_value=(3, "0x15")) as cpu, \
                patch.object(bp, "verify_pool") as verify, patch.object(bp, "prefix_queue", return_value=[]) as queue:
            launch.return_value.__enter__.return_value.evidence = []
            for name in ("qwen2.5-1.5b", "qwen3-4b"):
                model = resolve.return_value = Path(local.MODEL_FILES[name])
                for mode in ("reuse", "recompute"):
                    for flags in ([], ["--threads", "3"]) + ((["--tuned-ops"],) if name == "qwen3-4b" else ()):
                        argv = ["batch_prompts.py", name, "--"+mode+"-prefix", "--ctx", "4096", "--mask", "0x15", *flags]
                        with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                                patch.object(sys, "stdin", io.StringIO('{"prompt":"hello"}\n')), \
                                patch.object(sys, "stderr", io.StringIO()):
                            bp.main()
                        self.assertEqual(cpu.call_args.args, (model, 3, "0x15"))
                        self.assertEqual(launch.call_args.args, (model, "cpu", 3, 4096))
                        opts = launch.call_args.kwargs
                        self.assertEqual((opts["weights"], opts["independent_slots"], opts["independent_prefix"]),
                                         ("mapped", 1, name))
                        self.assertIs(opts["tuned_ops"], "--tuned-ops" in flags)
                        self.assertEqual(verify.call_args.args[1:], (1, 4096, model))
                        self.assertEqual(queue.call_args.args[4:6], (mode == "reuse", 1))
                        self.assertFalse(queue.call_args.kwargs["partial_prefix"])

    def test_dense_long_rejections(self):
        with patch.object(local, "resolve_model") as resolve:
            for name in ("qwen2.5-1.5b", "qwen3-4b"):
                bad = [["--threads", "2"], ["--threads", "4"], ["--partial-prefix"], ["--prefix-window", "4"],
                       ["--weights", "repack"], ["--slots", "2"]]
                if name == "qwen2.5-1.5b":
                    bad.append(["--tuned-ops"])
                for flags in bad:
                    argv = ["batch_prompts.py", name, "--reuse-prefix", "--ctx", "4096", *flags]
                    with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                            patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                        bp.main()
                    self.assertEqual(stop.exception.code, 2)
                args = dict(model=name, slots=1, ctx=4096, weights="mapped")
                for threads in (True, 3.0, 4):
                    with self.assertRaises(ValueError):
                        list(bp.run(argparse.Namespace(**args, threads=threads), [], prefix_mode="recompute"))
            resolve.assert_not_called()

    def test_dense_long_worker_limits(self):
        for name in ("qwen2.5-1.5b", "qwen3-4b"):
            model = Path(local.MODEL_FILES[name])
            args = argparse.Namespace(model=name, ctx=2048, slots=1, weights="mapped", steps=4,
                                      threads=None, mask=None, raw=True)
            with patch.object(local, "resolve_model", return_value=model), \
                    patch.object(local, "cpu_options", return_value=(2, None)) as cpu, \
                    patch.object(local, "running") as launch, patch.object(bp, "verify_pool"), \
                    patch.object(bp, "prefix_queue", return_value=[]):
                list(bp.run(args, ['{"prompt":"Hello"}'], prefix_mode="reuse"))
                cpu.assert_called_once_with(model, None, None)
                self.assertEqual(launch.call_args.args, (model, "cpu", 2, 2048))
            base = dict(model=model, backend="cpu", threads=3, ctx=4096, weights="mapped",
                        independent_prefix=name, independent_slots=1, one_shot=True)
            with patch.object(local.subprocess, "Popen") as process:
                for bad in (dict(threads=2), dict(threads=4), dict(batch_threads=2),
                            dict(threads=3.0), dict(independent_partial=True), dict(ctx=4096.0)):
                    with self.subTest(name=name, bad=bad), self.assertRaises(ValueError), local.running(**(base | bad)):
                        pass
                process.assert_not_called()

    def test_dense_long_slot(self):
        for name in ("qwen2.5-1.5b", "qwen3-4b"):
            model = Path(local.MODEL_FILES[name])
            client = Mock()
            for extra in ({}, {"n_ctx": 2048}, {"llmcpu_prefix_partial": 32}, {"llmcpu_prefix_dense": None}):
                props, slots = pool(model)
                props["default_generation_settings"]["n_ctx"] = 4096
                slots[0].update(n_ctx=4096, llmcpu_prefix_dense=name)
                slots[0].update(extra)
                client.json.side_effect = [props, slots]
                if extra:
                    with self.assertRaises(RuntimeError):
                        bp.verify_pool(client, 1, 4096, model, prefix=True)
                else:
                    bp.verify_pool(client, 1, 4096, model, prefix=True)

'''


def tests(body):
    body = once(body, '(["--slots", "2"], ["--ctx", "4096"], ["--ctx", "8192"],',
                '(["--slots", "2"], ["--ctx", "4096", "--threads", "1"], ["--ctx", "8192"],')
    body = once(body, '["qwen3-4b", "--reuse-prefix", "--ctx", "4096"]]',
                '["qwen3-4b", "--reuse-prefix", "--ctx", "8192"]]')
    body = once(body, 'for bad in (dict(ctx=4096), dict(ctx=8192),',
                'for bad in (dict(ctx=4096, threads=1), dict(ctx=8192),')
    marker = "    def test_dense_queue(self):"
    return once(body, marker, CASES + marker)


def render(source):
    edits = {
        "src/desktop/slot_context.inc": context,
        "src/desktop/prefix_blocks.cmake": server,
        "scripts/local.py": local,
        "scripts/batch_prompts.py": batch,
        "tests/test_prefix_blocks.py": tests,
    }
    parts = []
    for path, edit in sorted(edits.items()):
        old = (source / path).read_bytes().decode()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    patch = render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
