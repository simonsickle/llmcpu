"""Enable demand reads on one mapped GPT-OSS prefix queue on Linux."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def native(text):
    text = once(text, "    bool llmcpu_oss = false;", """    bool llmcpu_oss = false;
    bool llmcpu_oss_reads = false;""")
    line = '            if (llmcpu_slots::option("LLMCPU_PREFIX_BLOCKS","1") &&'
    text = once(text, line, '''            // Only the selected-expert policy may add read hints to a prefix slot.
            // The original mapped tensors and both attention caches stay in place.
#ifdef __linux__
            const bool layer_reads = llmcpu_slots::option("LLMCPU_PREFETCH","gguf") &&
                llmcpu_slots::option("LLMCPU_PREFIX_OSS","gpt-oss-20b") &&
                llmcpu_slots::option("LLMCPU_RAW_DEMAND","1") &&
                llmcpu_slots::option("LLMCPU_RAW_META","0") && llmcpu_slots::option("LLMCPU_RAW_NEXT","0") &&
                !std::getenv("LLMCPU_PREFIX_DENSE") && !std::getenv("LLMCPU_PREFIX_PARTIAL") &&
                !std::getenv("LLMCPU_PACK_CREATE") && !std::getenv("LLMCPU_PACK_SOURCE") &&
                ctx_tgt && llama_n_threads(ctx_tgt) == 3 && llama_n_threads_batch(ctx_tgt) == 3;
#else
            constexpr bool layer_reads = false;
#endif
''' + line)
    text = once(text, 'llmcpu_slots::option("LLMCPU_DEMAND","1") && !std::getenv("LLMCPU_PREFETCH") &&',
                'llmcpu_slots::option("LLMCPU_DEMAND","1") && (!std::getenv("LLMCPU_PREFETCH") || layer_reads) &&')
    line = "                    slot.llmcpu_blocks = slot.llmcpu_oss;"
    text = once(text, line, line + """
                    slot.llmcpu_oss_reads = slot.llmcpu_oss && layer_reads;""")
    line = '        if (llmcpu_oss) res["llmcpu_prefix_oss"] = "gpt-oss-20b";'
    return once(text, line, line + '''
        if (llmcpu_oss_reads) res["llmcpu_prefix_reads"] = "layer";''')


def launcher(text):
    text = once(text, 'TUNED_PREFIX_MODELS = ("qwen3-0.6b", "qwen3-4b")',
                'TUNED_PREFIX_MODELS = ("qwen3-0.6b", "qwen3-4b", PREFIX_OSS)')
    text = once(text, '''    if tuned_ops and independent_slots is not None and (
            independent_prefix not in TUNED_PREFIX_MODELS or independent_partial or
            type(threads) is not int or threads != 3):
        raise ValueError("Tuned queues need a complete Qwen3 prefix and three CPU workers.")''',
                '''    if independent_slots is not None and (type(tuned_ops) is not bool or tuned_ops and (
            independent_prefix not in TUNED_PREFIX_MODELS or independent_partial or
            type(threads) is not int or threads != 3)):
        raise ValueError("Tuned queues need complete Qwen3 or GPT-OSS prefix blocks and three CPU workers.")
    if tuned_ops and independent_prefix == PREFIX_OSS and (
            sys.platform != "linux" or batch_threads is not None and type(batch_threads) is not int or
            batch_min is not None or expert_rows is not None or matrix_rows is not None or expert_strip is not None):
        raise ValueError("GPT-OSS --tuned-ops queues require Linux and the default CPU scheduling options.")''')
    line = '    if tuned_ops and model.name == MODEL_FILES[PREFIX_OSS]:'
    text = once(text, line, line + '''
        # Prefix validation requires a mapped slot. Keep the same mmap,
        # original matrix layout and no warmup, adding only the reader.
        if independent_prefix == PREFIX_OSS:
            weights = "stream-gguf"''')
    text = once(text, 'def expert_read_status(evidence):', 'def expert_read_status(evidence, *, graphs=None):')
    return once(text, '''    full = (r"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes [1-9][0-9]* "
            r"hint_bytes [0-9]+ fallback 0")
    if not all(re.fullmatch(full, line) for line in records):
        return "Expert reads reported partial coverage or fallback."''',
                '''    full = (r"llmcpu raw GGUF demand routes (23|24) projections (69|72) selected_bytes ([1-9][0-9]{0,10}) "
            r"hint_bytes ([0-9]{1,11}) fallback 0")
    partial = "Expert reads reported partial coverage or fallback."
    if graphs is not None and (
            len(graphs) != len(records) or "llmcpu enabled GGUF expert streaming" not in evidence or
            any(s.startswith(("llmcpu route metadata", "llmcpu next ", "using device CUDA")) for s in evidence)):
        return partial
    for i, line in enumerate(records):
        match = re.fullmatch(full, line)
        if not match:
            return partial
        routes, projections, selected, hinted = map(int, match.groups())
        # GPT-OSS crops the last layer to just the rows predicting tokens
        # before running its experts. Earlier prompt chunks have no such row.
        expected = 24 if graphs is None else 23 + int(graphs[i][1])
        if routes != expected or projections != 3 * expected:
            return partial
        if graphs is not None:
            width, output = graphs[i]
            expert = 2880 * 2880 // 32 * 17 * 3
            maximum = 23 * min(32, 4 * width) + 4 * int(output)
            if (selected % expert or hinted > selected or
                    not 4 * routes <= selected // expert <= maximum):
                return partial''')


def batch(text):
    start = 'def verify_pool(client, slots, ctx, model, *, prefix=False, partial_prefix=False'
    text = once(text, start, start + ', oss_reads=False')
    line = '    policy = "pool8" if slots == 8 else "exact"'
    text = once(text, line, '''    if oss_reads:
        if (not prefix or slots != 1 or ctx != local.PREFIX_CTX or
                model.name != local.MODEL_FILES[local.PREFIX_OSS] or rows[0].get("llmcpu_prefix_reads") != "layer"):
            raise RuntimeError("Missing GPT-OSS layer reads. Rebuild the bundled server or omit --tuned-ops.")
    elif any("llmcpu_prefix_reads" in s for s in rows):
        raise RuntimeError("Unexpected GPT-OSS layer reads.")
''' + line)
    text = once(text, 'def complete_ids(client, item, slot, ids, previous=None, *, credit=reusable, ring_total=None, final=None):',
                '''def complete_ids(client, item, slot, ids, previous=None, *, credit=reusable, ring_total=None, final=None,
                 read_graphs=None):''')
    line = '    if final is not None:\n        text, status = final.extract(result)'
    text = once(text, line, '''    if read_graphs is not None:
        # A cached block needs no graph. The first sampled ID comes from
        # the terminal prompt graph and the last ID never enters the cache.
        block = local.PREFIX_BLOCK
        remaining = t["prompt_n"]
        while remaining:
            width = min(block, remaining)
            remaining -= width
            read_graphs.append((width, remaining == 0))
        read_graphs.extend([(1, True)] * (n - 1))
''' + line)
    text = once(text, 'def oss_prefix_queue(client, items, ctx, raw, reuse, *, answer_only=False):',
                'def oss_prefix_queue(client, items, ctx, raw, reuse, *, answer_only=False, read_graphs=None):')
    text = once(text, 'result = complete_ids(client, item, 0, ids, previous, ring_total=total, **options)',
                'result = complete_ids(client, item, 0, ids, previous, ring_total=total, read_graphs=read_graphs, **options)')
    text = once(text, '''            args.slots != 1 or args.ctx not in local.PREFIX_CONTEXTS[model] or''',
                '''            type(args.slots) is not int or args.slots != 1 or type(args.ctx) is not int or
            args.ctx not in local.PREFIX_CONTEXTS[model] or''')
    text = once(text, '''        return ("--tuned-ops needs qwen3-0.6b or qwen3-4b with --reuse-prefix or --recompute-prefix, "
                "one mapped slot and three workers. Omit --partial-prefix and --prefix-window.")''',
                '''        return ("--tuned-ops needs qwen3-0.6b, qwen3-4b or gpt-oss-20b with --reuse-prefix or "
                "--recompute-prefix, one mapped slot and three workers. Omit --partial-prefix and --prefix-window.")
    if tuned and model == local.PREFIX_OSS and sys.platform != "linux":
        return "GPT-OSS --tuned-ops queues require Linux."''')
    line = "    prefix = prefix_mode is not None"
    text = once(text, line, line + '''
    read_graphs = [] if tuned and args.model == local.PREFIX_OSS else None''')
    start = '        verify_pool(client, args.slots, args.ctx, model, prefix=prefix, partial_prefix=partial_prefix'
    text = once(text, start, start + ',\n                    oss_reads=read_graphs is not None')
    text = once(text, '                                        answer_only=answer_only)',
                '                                        answer_only=answer_only, read_graphs=read_graphs)')
    text = once(text, '''    if tuned:
        # The launcher collects first-use markers when the server closes.''',
                '''    # The launcher collects actual operator markers when the server closes.
    if read_graphs is not None:
        print(f"{args.model} {local.expert_read_status(client.evidence, graphs=read_graphs)}", file=sys.stderr)
    elif tuned:''')
    return once(text, '''                   help="Request AVX-512 prompt and decode attention for Qwen3 prefix modes with three workers. "
                        "Use complete blocks in input order. Reports actual use on stderr.")''',
                '''                   help="Request AVX-512 attention on Qwen3 or selected expert reads on GPT-OSS 20B (Linux). "
                        "Uses complete prefix blocks in input order with three workers. Reports actual use on stderr.")''')


def previous_tests(text):
    return once(text, '["gpt-oss-20b", "--recompute-prefix"], ["qwen3-4b",',
                '["gpt-oss-20b", "--recompute-prefix", "--threads", "4"], ["qwen3-4b",')


CASES = r'''    def test_tuned_commands(self):
        with patch.object(sys, "platform", "linux"), patch.object(local, "resolve_model", return_value=MODEL), \
                patch.object(local, "cpu_options", return_value=(3, "0x15")) as cpu, patch.object(local, "running") as launch:
            for mode in ("reuse", "recompute"):
                inputs = '{"prompt":"a"}\n{"prompt":"b"}\n'
                argv = ["batch_prompts.py", ALIAS, "--"+mode+"-prefix", "--raw", "--steps", "4",
                        "--tuned-ops", "--mask", "0x15"]
                if mode == "recompute":
                    argv += ["--threads", "3", "--weights", "mapped"]
                # The first reply has one sampled ID and no singleton decode.
                # Only reuse can skip two complete blocks from the second row.
                cached = 512 if mode == "reuse" else 0
                trace = ["llmcpu enabled GGUF expert streaming", CHUNK, CHUNK, ROUTE]
                trace += [CHUNK] * (2 - cached//256) + [ROUTE] * 4
                client = Mock(evidence=trace)
                launch.return_value.__enter__.return_value = client
                replies = pool(MODEL, ALIAS)
                replies[1][0]["llmcpu_prefix_reads"] = "layer"
                replies.extend([dict(tokens=[1]*513), reply(513, 1, 0),
                                dict(tokens=[1]*514), reply(514, 4, cached)])
                client.json.side_effect = replies
                with self.subTest(mode=mode), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stdin", io.StringIO(inputs)), patch.object(sys, "stdout", io.StringIO()) as out, \
                        patch.object(sys, "stderr", io.StringIO()) as err:
                    bp.main()
                self.assertEqual(cpu.call_args.args, (MODEL, 3, "0x15"))
                self.assertEqual(launch.call_args.args, (MODEL, "cpu", 3, 2048))
                self.assertIs(launch.call_args.kwargs["tuned_ops"], True)
                self.assertEqual(launch.call_args.kwargs["independent_prefix"], ALIAS)
                self.assertEqual([json.loads(row) for row in out.getvalue().splitlines()],
                                 [dict(id=1, response="ok", stop="eos", prompt_tokens=513, generated_tokens=1),
                                  dict(id=2, response="ok", stop="limit", prompt_tokens=514, generated_tokens=4)])
                self.assertEqual(err.getvalue(), ALIAS+" Expert reads used the current layer's selected projections.\n")

    def test_layer_read_coverage(self):
        enabled = "llmcpu enabled GGUF expert streaming"
        multi = ROUTE.replace("1269043200", "2538086400").replace("hint_bytes 0", "hint_bytes 256")
        def status(lines):
            return local.expert_read_status(lines, graphs=[(256, True), (1, True)])
        self.assertEqual(status([enabled, multi, ROUTE]), "Expert reads used the current layer's selected projections.")
        self.assertIn("No current-layer", status([enabled]))
        for missing in ([multi, ROUTE], [enabled, ROUTE], [enabled, ROUTE, multi], [enabled, multi, ROUTE, ROUTE],
                        [enabled, multi, ROUTE, "llmcpu route metadata 1"]):
            self.assertIn("fallback", status(missing))
        for wrong in (ROUTE.replace("1269043200", "1269043201"), ROUTE.replace("1269043200", "13219200"),
                      ROUTE.replace("hint_bytes 0", "hint_bytes 1269043201"), ROUTE.replace("routes 24", "routes 23"),
                      ROUTE.replace("fallback 0", "fallback 1"), ROUTE + " extra"):
            self.assertIn("fallback", status([enabled, multi, wrong]))

    def test_layer_read_full_chunks(self):
        enabled = "llmcpu enabled GGUF expert streaming"
        def check(a, b):
            return local.expert_read_status([enabled, a, b], graphs=[(256, False), (256, True)])
        self.assertIn("selected projections", check(CHUNK, ROUTE))
        expert = 13219200
        last = ROUTE.replace("1269043200", str(740 * expert))
        self.assertIn("selected projections", check(CHUNK, last))
        for a,b in ((ROUTE,ROUTE), (CHUNK,CHUNK), (ROUTE,CHUNK),
                    (CHUNK.replace("projections 69","projections 72"),ROUTE),
                    (CHUNK.replace(str(736 * expert),str(737 * expert)),ROUTE),
                    (CHUNK,last.replace(str(740 * expert),str(741 * expert)))):
            self.assertIn("fallback", check(a,b))

    def test_layer_read_slots(self):
        client = Mock()
        for requested, marker in ((True, None), (True, True), (True, "guess"), (False, "layer")):
            result = pool(MODEL, ALIAS)
            if marker is not None:
                result[1][0]["llmcpu_prefix_reads"] = marker
            client.json.side_effect = result
            with self.assertRaisesRegex(RuntimeError, "GPT-OSS layer reads"):
                bp.verify_pool(client, 1, 2048, MODEL, prefix=True, oss_reads=requested)

    def test_tuned_limits(self):
        with patch.object(local, "resolve_model") as resolve, patch.object(local.subprocess, "Popen") as process:
            for platform, bad in (("win32", [[]]), ("linux", [["--threads", "2"], ["--threads", "4"],
                                      ["--prefix-window", "8"], ["--partial-prefix"], ["--ctx", "4096"],
                                      ["--weights", "repack"], ["--slots", "2"]])):
                with patch.object(sys, "platform", platform):
                    for flags in bad:
                        argv = ["batch_prompts.py", ALIAS, "--reuse-prefix", "--tuned-ops", *flags]
                        with patch.object(sys, "argv", argv), patch.object(sys, "stderr", io.StringIO()), \
                                self.subTest(argv=argv, platform=platform), self.assertRaises(SystemExit) as error:
                            bp.main()
                        self.assertEqual(error.exception.code, 2)
                    opts = dict(model=MODEL, backend="cpu", threads=3, ctx=2048, weights="mapped",
                                independent_slots=1, independent_prefix=ALIAS, one_shot=True, tuned_ops=True)
                    invalid = [dict(threads=2), dict(threads=3.0), dict(batch_threads=3.0), dict(independent_slots=2),
                               dict(independent_partial=True), dict(tuned_ops=1), dict(weights="stream-gguf"),
                               dict(pack_dir=Path("pack")), dict(matrix_rows=16), dict(batch_min=3)]
                    for extra in invalid if platform == "linux" else [{}]:
                        with self.subTest(extra=extra), self.assertRaises(ValueError), local.running(**(opts | extra)):
                            pass
            resolve.assert_not_called()
            process.assert_not_called()

    def test_tuned_environment(self):
        inherited = dict(LLMCPU_RAW_DEMAND="0", LLMCPU_RAW_META="1", LLMCPU_RAW_NEXT="issue", LLMCPU_PREFETCH="all",
                         LLMCPU_AVX512="0", LLMCPU_VNNI="0", LLMCPU_PACK_DIR="pack", LLAMA_ARG_SWA_FULL="1")
        with patch.object(sys, "platform", "linux"), patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), patch.dict(os.environ, inherited), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for tuned in (False, True):
                with local.running(MODEL, "cpu", 3, 2048, weights="mapped", one_shot=True, tuned_ops=tuned,
                                   independent_slots=1, independent_prefix=ALIAS) as client:
                    self.assertEqual(client.weights, "stream-gguf" if tuned else "mapped")
                cmd, env = process.call_args.args[0], process.call_args.kwargs["env"]
                for flag, value in (("-t", "3"), ("-tb", "3"), ("--load-mode", "mmap"), ("--parallel", "1"),
                                    ("--batch-size", "2048"), ("--ubatch-size", "256")):
                    self.assertEqual(cmd[cmd.index(flag)+1], value)
                self.assertIn("--no-repack", cmd)
                self.assertIn("--no-warmup", cmd)
                self.assertNotIn("LLMCPU_PACK_DIR", env)
                self.assertNotIn("LLAMA_ARG_SWA_FULL", env)
                self.assertEqual((env["LLMCPU_AVX512"], env["LLMCPU_VNNI"]), ("0", "0"))
                self.assertEqual((env["LLMCPU_PREFIX_OSS"], env["LLMCPU_INDEPENDENT"]), (ALIAS, "kv"))
                self.assertEqual((env["LLMCPU_DEMAND"], env.get("LLMCPU_PREFETCH")), ("1", "gguf" if tuned else None))
                profile = {key: value for key, value in env.items() if key.startswith("LLMCPU_RAW_")}
                self.assertEqual(profile, local.operator_profile(MODEL.name) if tuned else {})

'''


def tests(text):
    line = 'MODEL = Path(local.MODEL_FILES[ALIAS])'
    text = once(text, line, line + '''
ROUTE = "llmcpu raw GGUF demand routes 24 projections 72 selected_bytes 1269043200 hint_bytes 0 fallback 0"
CHUNK = f"llmcpu raw GGUF demand routes 23 projections 69 selected_bytes {736 * 13219200} hint_bytes 0 fallback 0"''')
    line = "    def test_launcher(self):"
    return once(text, line, CASES + line)


def render(source):
    edits = {
        "src/desktop/prefix_blocks.cmake": native,
        "scripts/local.py": launcher,
        "scripts/batch_prompts.py": batch,
        "tests/test_prefix_blocks.py": previous_tests,
        "tests/test_prefix_oss.py": tests,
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
