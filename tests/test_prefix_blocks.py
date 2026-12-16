"""Offline controls for mapped slots with 256-token prompt blocks."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_prompts as bp
import local


def answer(size, cached, steps=4):
    return dict(id_slot=0, index=0, stop=True, stop_type="eos", truncated=False, content="answer",
                timings=dict(prompt_n=size-cached, predicted_n=2, cache_n=cached), tokens_predicted=2,
                generation_settings=dict(temperature=0, n_predict=steps, ignore_eos=False, backend_sampling=False))


def pool(model):
    return [dict(model_path=str(model), total_slots=1, default_generation_settings=dict(n_ctx=2048)),
            [dict(id=0, is_processing=False, speculative=False, n_ctx=2048, llmcpu_prefix_block=256)]]


class PrefixBlocks(unittest.TestCase):
    def test_cli(self):
        with patch.object(bp, "run", return_value=[]) as run:
            for alias in ("granite-moe", "qwen3-0.6b", "qwen2.5-1.5b", "qwen3-4b"):
                modes = ["reuse", "recompute"]
                if alias not in local.PREFIX_DENSE_WORKERS or alias in local.DENSE_SLOT_WORKERS:
                    modes.append(None)
                for mode in modes:
                    defaults = (4, 512, "repack") if mode is None else (1, 2048, "mapped")
                    flags = [] if mode is None else [f"--{mode}-prefix"]
                    full = ["--slots","1","--ctx","2048","--weights","mapped"]
                    for explicit in (([], full) if mode else ([],)):
                        with patch.object(sys, "argv", ["batch_prompts.py", alias, *flags, *explicit]):
                            bp.main()
                        args = run.call_args.args[0]
                        self.assertEqual((args.slots, args.ctx, args.weights), defaults)
                        self.assertEqual(run.call_args.kwargs["prefix_mode"], mode)
            run.reset_mock()
            bad = [["granite-moe", "--ctx", "2048"],
                   ["granite-moe", "--reuse-prefix", "--recompute-prefix"]]
            if "qwen3-4b" not in local.DENSE_SLOT_WORKERS:
                bad.append(["qwen3-4b"])
            for flag in ("--reuse-prefix", "--recompute-prefix"):
                for name, limit in local.PREFIX_DENSE_WORKERS.items():
                    for extra in (["--slots", "2"], ["--ctx", "4096", "--threads", "1"], ["--ctx", "8192"],
                                  ["--threads", str(limit+1)], ["--weights", "repack"],
                                  ["--prefix-window", "3"], ["--answer-only"]):
                        bad.append([name, flag, *extra])
                    if flag == "--recompute-prefix":
                        bad.append([name, flag, "--partial-prefix"])
                bad.append(["qwen2.5-1.5b-q5", flag])
                for option, value in (("--slots","2"), ("--slots","4"), ("--weights","repack"),
                                      ("--ctx","256"), ("--ctx","512")):
                    if not (flag == "--reuse-prefix" and option == "--slots" and value == "4"):
                        bad.append(["granite-moe", flag, option, value])
            for options in bad:
                with self.subTest(options=options), patch.object(sys, "argv", ["batch_prompts.py", *options]), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bp.main()
                self.assertEqual(stop.exception.code, 2)
            run.assert_not_called()

    def test_four_prefix_cli(self):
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

    def test_dense_four_prefix_markers(self):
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

    def test_four_prefix_online(self):
        for name in local.PREFIX_SLOT_MODELS:
            for raw in (True, False):
                with self.subTest(name=name, raw=raw):
                    self._four_prefix_online(name, raw)

    def _four_prefix_online(self, name, raw):
        model = Path(local.MODEL_FILES[name])
        args = argparse.Namespace(model=name, slots=4, ctx=2048, weights="mapped", raw=raw,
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
            dense = dict(llmcpu_prefix_dense=name) if name in local.PREFIX_DENSE_WORKERS else {}
            replies = [props, [dict(rows[0], id=i, llmcpu_prefix_slots=4, **dense) for i in range(4)]]
            for i, ids in enumerate(prompts):
                if not raw:
                    replies.append(dict(prompt=f"chat {i}"))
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
            self.assertIsNone(launch.call_args.kwargs["independent_alias"])

    def test_four_prefix_environment(self):
        for name in local.PREFIX_SLOT_MODELS:
            with self.subTest(name=name):
                self._four_prefix_environment(name)

    def _four_prefix_environment(self, name):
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
                                        "LLMCPU_SLOT_DENSE":name, "LLMCPU_PREFIX_DENSE":"stale",
                                        "LLMCPU_PREFIX_PARTIAL":name, "LLMCPU_PREFIX_SLOTS":"2"}, clear=True):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            proc.return_value.poll.return_value = None
            with local.running(**opts):
                pass
            env = proc.call_args.kwargs["env"]
            cmd = proc.call_args.args[0]
            for key, value in (("PREFIX_BLOCKS", "1"), ("KV_PAGES", "1"), ("PREFIX_SLOTS", "4")):
                self.assertEqual(env["LLMCPU_"+key], value)
            self.assertEqual(env.get("LLMCPU_PREFIX_DENSE"),
                             name if name in local.PREFIX_DENSE_WORKERS else None)
            for key in ("SLOT_POLICY", "SLOT_DENSE", "SLOT_GAPS", "PREFIX_PARTIAL", "PREFETCH"):
                self.assertNotIn("LLMCPU_"+key, env)
            for key, value in (("--parallel", 4), ("-c", 8192), ("--ubatch-size", 256), ("--batch-size", 8192)):
                self.assertEqual(cmd[cmd.index(key)+1], str(value))
            with patch.dict(os.environ, {"LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}), local.running(**opts):
                pass
            fallback = proc.call_args.kwargs["env"]
            self.assertEqual((fallback["LLMCPU_AVX512"], fallback["LLMCPU_VNNI"]), ("0", "0"))
            for key in ("PREFIX_BLOCKS", "KV_PAGES", "PREFIX_SLOTS", "PREFIX_DENSE"):
                self.assertEqual(fallback.get("LLMCPU_"+key), env.get("LLMCPU_"+key))
            proc.reset_mock()
            for bad in (dict(threads=2), dict(independent_partial=True), dict(ctx=4096), dict(tuned_ops=True),
                        dict(slot_gaps=True), dict(weights="repack"), dict(batch_threads=4), dict(bench=True),
                        dict(independent_prefix="qwen3-4b" if name != "qwen3-4b" else "granite-moe"),
                        dict(independent_alias=name), dict(matrix_rows=64)):
                with self.subTest(bad=bad), self.assertRaises(ValueError), local.running(**{**opts, **bad}):
                    pass
            with patch.dict(os.environ, {"LLMCPU_AVX512":"0"}), self.assertRaises(ValueError), \
                    local.running(**opts):
                pass
            with patch.object(Package, "stat", return_value=Mock(st_size=1)), self.assertRaises(ValueError), \
                    local.running(**opts):
                pass
            proc.assert_not_called()

    def test_long_contexts(self):
        with patch.object(bp, "run", return_value=[]) as run:
            for name in ("granite-moe", "qwen3-0.6b"):
                for n in (4096, 8192, 16384):
                    for mode in (None, "reuse", "recompute"):
                        flags = [] if mode is None else [f"--{mode}-prefix"]
                        if mode == "reuse":
                            flags += ["--prefix-window", "8"]
                        argv = ["batch_prompts.py", name, *flags, "--ctx", str(n)]
                        run.reset_mock()
                        with self.subTest(argv=argv), patch.object(sys, "argv", argv):
                            if mode and (n == 4096 or (name == "qwen3-0.6b" and n == 8192)):
                                bp.main()
                                args = run.call_args.args[0]
                                self.assertEqual((args.ctx, args.slots, args.weights), (n, 1, "mapped"))
                            else:
                                with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                                    bp.main()
                                self.assertEqual(stop.exception.code, 2)
                                run.assert_not_called()

    def test_prompt_budget(self):
        item = bp.Request(1, 1, "example", 8)
        client = Mock()
        for ctx in (2048, 4096, 8192):
            client.json.return_value = dict(tokens=[1] * (ctx - 10))
            self.assertEqual(len(bp.prompt_ids(client, item, ctx, True)), ctx - 10)
            client.json.return_value = dict(tokens=[1] * (ctx - 9))
            with self.assertRaisesRegex(ValueError, "spare positions"):
                bp.prompt_ids(client, item, ctx, True)

    def test_boundaries(self):
        ids = list(range(1000))
        for n, expected in ((0,0), (1,0), (255,0), (256,0), (257,256), (511,256), (512,256),
                            (513,512), (768,512), (769,768)):
            self.assertEqual(bp.reusable(ids[:n], ids), expected)
            self.assertEqual(bp.reusable(ids, ids[:n]), expected)
            self.assertEqual(bp.reusable(ids[:n], ids[:n]), expected)
        for common, expected in ((255,0), (256,256), (511,256), (512,512)):
            self.assertEqual(bp.reusable(ids, ids[:common] + [999]), expected)

    def test_json_queue(self):
        # The third prompt misses. The fourth matches the second prompt but
        # must still miss because only the preceding prompt is eligible.
        prompts = [[1]*512, [1]*513, [2]*530, [1]*513, [1]*768, [1]*769, [1]*769]
        expected = [0, 256, 0, 0, 512, 512, 768]
        name = "qwen3-0.6b"
        model = Path(local.MODEL_FILES[name])
        lines = [json.dumps(dict(id=str(i), prompt=f"task {i}", steps=4+i)) for i in range(len(prompts))]
        with patch.object(local, "resolve_model", return_value=model), patch.object(local, "running") as launch, \
                patch.object(local, "cpu_options", return_value=(3, None)), patch.object(bp, "ThreadPoolExecutor") as pool_cls:
            for raw in (False, True):
                for mode in ("reuse", "recompute"):
                    args = argparse.Namespace(model=name, slots=1, ctx=2048, weights="mapped", raw=raw,
                                              steps=16, threads=3, mask=None)
                    client = Mock(think=False)
                    launch.return_value.__enter__.return_value = client
                    replies = pool(model)
                    for i, ids in enumerate(prompts):
                        if not raw:
                            replies.append(dict(prompt=f"chat {i}"))
                        replies.extend([dict(tokens=ids), answer(len(ids), expected[i] if mode=="reuse" else 0, 4+i)])
                    client.json.side_effect = replies
                    output = list(bp.run(args, lines, prefix_mode=mode))
                    self.assertEqual(launch.call_args.kwargs["independent_prefix"], name)
                    self.assertEqual(launch.call_args.kwargs["independent_slots"], 1)
                    self.assertTrue(launch.call_args.kwargs["one_shot"])
                    self.assertEqual(output, [dict(id=str(i), response="answer", stop="eos",
                                                   prompt_tokens=len(ids), generated_tokens=2)
                                              for i, ids in enumerate(prompts)])
                    tokens = [c.args[1] for c in client.json.call_args_list if c.args[0] == "/tokenize"]
                    calls = [c.args[1] for c in client.json.call_args_list if c.args[0] == "/completion"]
                    self.assertEqual([c["prompt"] for c in calls], prompts)
                    for i, (t, c) in enumerate(zip(tokens, calls, strict=True)):
                        self.assertEqual(t["content"], f"task {i}" if raw else f"chat {i}")
                        self.assertEqual(c["id_slot"], 0)
                        self.assertIs(c["cache_prompt"], mode=="reuse" and i>0)
                        self.assertFalse(c["ignore_eos"])
            pool_cls.assert_not_called()

    def test_require_server_support(self):
        model = Path(local.MODEL_FILES["granite-moe"])
        for marker in (None, 0, 128, 256.0, "256"):
            props, rows = pool(model)
            if marker is None:
                del rows[0]["llmcpu_prefix_block"]
            else:
                rows[0]["llmcpu_prefix_block"] = marker
            client = Mock()
            client.json.side_effect = [props, rows]
            with self.subTest(marker=marker), self.assertRaisesRegex(RuntimeError, "prefix blocks"):
                bp.verify_pool(client, 1, 2048, model, prefix=True)

    def test_dense_marker(self):
        self.assertEqual(local.PREFIX_DENSE_WORKERS, {"qwen2.5-1.5b": 64, "qwen3-4b": 256})
        for alias in ("granite-moe", "qwen3-0.6b", *local.PREFIX_DENSE_WORKERS):
            model = Path(local.MODEL_FILES[alias])
            expected = alias if alias in local.PREFIX_DENSE_WORKERS else None
            for marker in (None, "qwen2.5-1.5b", "qwen3-4b", "unknown", True):
                props, rows = pool(model)
                if marker is not None:
                    rows[0]["llmcpu_prefix_dense"] = marker
                client = Mock()
                client.json.side_effect = [props, rows]
                with self.subTest(alias=alias, marker=marker):
                    if marker == expected:
                        bp.verify_pool(client, 1, 2048, model, prefix=True)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "dense prefix"):
                            bp.verify_pool(client, 1, 2048, model, prefix=True)

    def test_dense_long_queue(self):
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

    def test_dense_window_cli(self):
        with patch.object(bp, "run", return_value=[]) as run:
            for name in ("qwen2.5-1.5b", "qwen3-4b"):
                for ctx in (2048, 4096):
                    for window in (4, 64):
                        argv = ["batch_prompts.py", name, "--reuse-prefix", "--prefix-window", str(window),
                                "--ctx", str(ctx)]
                        with self.subTest(argv=argv), patch.object(sys, "argv", argv):
                            bp.main()
                            args = run.call_args.args[0]
                            self.assertEqual((args.model, args.slots, args.ctx, args.weights), (name, 1, ctx, "mapped"))
                            self.assertEqual(run.call_args.kwargs, dict(prefix_mode="reuse", prefix_window=window))

    def test_dense_window_rejections(self):
        with patch.object(local, "resolve_model") as resolve:
            for name in ("qwen2.5-1.5b", "qwen3-4b"):
                for flags in ([], ["--recompute-prefix"], ["--reuse-prefix", "--tuned-ops"],
                              ["--reuse-prefix", "--partial-prefix"], ["--reuse-prefix", "--slots", "2"],
                              ["--reuse-prefix", "--weights", "repack"], ["--reuse-prefix", "--ctx", "8192"],
                              ["--reuse-prefix", "--ctx", "4096", "--threads", "2"]):
                    argv = ["batch_prompts.py", name, "--prefix-window", "8", *flags]
                    with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                            patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                        bp.main()
                    self.assertEqual(stop.exception.code, 2)
                args = dict(model=name, slots=1, weights="mapped", ctx=2048, threads=3)
                for change in (dict(slots=2), dict(ctx=8192), dict(weights="repack"), dict(partial_prefix=True),
                               dict(tuned_ops=True), dict(ctx=4096, threads=4)):
                    with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                        list(bp.run(argparse.Namespace(**(args | change)), [], prefix_mode="reuse", prefix_window=8))
            resolve.assert_not_called()

    def test_dense_window_delivery(self):
        # The full window ends with the first document of the next
        # window. At EOF the last question can move up to join its group.
        docs = [1, 2, 1, 3, 2, 2, 1, 3, 1]
        lines = [json.dumps(dict(id=i%2, prompt=str(i))) for i in range(len(docs))]
        for name in ("qwen2.5-1.5b", "qwen3-4b"):
            for ctx in (2048, 4096):
                model = Path(local.MODEL_FILES[name])
                props, slots = pool(model)
                props["default_generation_settings"]["n_ctx"] = ctx
                slots[0].update(n_ctx=ctx, llmcpu_prefix_dense=name)
                shared = ctx - 256
                order, credits = [], []

                def request(route, payload=None):
                    if route == "/props":
                        return props
                    if route == "/slots":
                        return slots
                    if route == "/tokenize":
                        i = int(payload["content"])
                        return dict(tokens=[docs[i]]*shared + [10+i])
                    self.assertEqual(route, "/completion")
                    self.assertEqual(payload["id_slot"], 0)
                    self.assertIs(payload["cache_prompt"], bool(order))
                    i = payload["prompt"][-1] - 10
                    credits.append(shared if order and docs[order[-1]] == docs[i] else 0)
                    order.append(i)
                    return answer(shared+1, credits[-1]) | dict(content=str(i))

                args = argparse.Namespace(model=name, slots=1, weights="mapped", ctx=ctx, threads=3,
                                          mask=None, steps=4, raw=True)
                with self.subTest(name=name, ctx=ctx), patch.object(local, "resolve_model", return_value=model), \
                        patch.object(local, "cpu_options", return_value=(3, None)), patch.object(local, "running") as run:
                    run.return_value.__enter__.return_value.json.side_effect = request
                    replies = list(bp.run(args, lines, prefix_mode="reuse", prefix_window=5))
                    self.assertEqual(order, [0, 2, 3, 1, 4, 5, 6, 8, 7])
                    self.assertEqual(credits, [0, shared, 0, 0, shared, shared, 0, shared, 0])
                    self.assertEqual([(r["id"], r["response"]) for r in replies],
                                     [(i%2, str(i)) for i in range(len(docs))])

    def test_dense_long_rejections(self):
        with patch.object(local, "resolve_model") as resolve:
            for name in ("qwen2.5-1.5b", "qwen3-4b"):
                bad = [["--threads", "2"], ["--threads", "4"], ["--partial-prefix"], ["--prefix-window", "65"],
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

    def test_dense_queue(self):
        for name in local.PREFIX_DENSE_WORKERS:
            model = Path(local.MODEL_FILES[name])
            args = argparse.Namespace(model=name, slots=1, ctx=2048, steps=8, weights="mapped",
                                      threads=3, mask=None, raw=True)
            with patch.object(local, "resolve_model", return_value=model), \
                    patch.object(local, "cpu_options", return_value=(3, None)), \
                    patch.object(local, "running") as launch, patch.object(bp, "verify_pool"), \
                    patch.object(bp, "prefix_queue", return_value=[]) as queue:
                self.assertEqual(list(bp.run(args, [], prefix_mode="reuse", prefix_window=4)), [])
                launch.assert_not_called()
                for mode in ("reuse", "recompute"):
                    list(bp.run(args, ['{"prompt":"Hello"}'], prefix_mode=mode))
                    self.assertIsNone(launch.call_args.kwargs["independent_alias"])
                    self.assertEqual(launch.call_args.kwargs["independent_prefix"], name)
                    self.assertFalse(launch.call_args.kwargs["independent_partial"])
                    self.assertEqual(queue.call_args.args[4:6], (mode == "reuse", 1))

    def test_reject_unverified_reuse(self):
        item = bp.Request(5, "a", "question", 4)
        client = Mock()
        for n, cached, processed in ((513,0,769), (513,256,513), (513,513,256), (513,512,258),
                                     (513,512.0,257), (513,512,257.0), (512,512,257), (256,256,513),
                                     (0,256,513), (0,None,769)):
            result = answer(769, 0)
            result["timings"]["prompt_n"] = processed
            if cached is None:
                del result["timings"]["cache_n"]
            else:
                result["timings"]["cache_n"] = cached
            client.json.return_value = result
            with self.subTest(n=n, cache=cached), self.assertRaisesRegex(RuntimeError, "line 5"):
                bp.complete_ids(client, item, 0, [1]*769, [1]*n)

    def test_isolated_launcher(self):
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, LLMCPU_PREFIX_BLOCKS="1", LLMCPU_SLOT_POLICY="exact", LLMCPU_TEST_IDS="1",
                           LLMCPU_SLOT_DENSE="qwen3-4b", LLMCPU_GROUPED_KV="1", LLAMA_ARG_CACHE_PROMPT="1",
                           LLMCPU_PREFIX_DENSE="unknown", LLMCPU_PREFIX_OSS="gpt-oss-20b",
                           GGML_SCHED_COPIES="4", LLMCPU_AVX512="256"):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for name in ("granite-moe", "qwen3-0.6b", *local.PREFIX_DENSE_WORKERS):
                model = Path(local.MODEL_FILES[name])
                contexts = local.PREFIX_CONTEXTS[name]
                for policy, ctx, ubatch in [(name, n, 256) for n in contexts] + [(None, 512, 512)]:
                    os.environ["LLMCPU_PREFIX_BLOCKS"] = "0" if policy else "1"
                    with local.running(model, "cpu", 3, ctx, weights="mapped", one_shot=True,
                                       independent_slots=1, independent_prefix=policy):
                        pass
                    cmd = process.call_args.args[0]
                    env = process.call_args.kwargs["env"]
                    for key, value in (("-c",ctx), ("--parallel",1), ("--batch-size",ctx), ("--ubatch-size",ubatch),
                                       ("-t",3), ("-tb",3), ("-ngl",0), ("--cache-ram",0), ("--ctx-checkpoints",0)):
                        self.assertEqual(cmd.count(key), 1)
                        self.assertEqual(cmd[cmd.index(key)+1], str(value))
                    for flag in ("--no-cache-prompt", "--no-repack", "--no-kv-unified", "--slots", "--no-context-shift"):
                        self.assertIn(flag, cmd)
                    self.assertEqual(env.get("LLMCPU_PREFIX_BLOCKS"), "1" if policy else None)
                    expected = name if policy in local.PREFIX_DENSE_WORKERS else None
                    self.assertEqual(env.get("LLMCPU_PREFIX_DENSE"), expected)
                    self.assertNotIn("LLMCPU_PREFIX_OSS", env)
                    if expected:
                        self.assertEqual(env["LLMCPU_INDEPENDENT"], "kv")
                    self.assertEqual(env["LLMCPU_AVX512"], "256")
                    for k in ("LLMCPU_TEST_IDS", "LLMCPU_SLOT_DENSE", "LLMCPU_SLOT_POLICY", "LLMCPU_GROUPED_KV",
                              "LLAMA_ARG_CACHE_PROMPT", "GGML_SCHED_COPIES"):
                        self.assertNotIn(k, env)

    def test_tuned_prefix_cli(self):
        reply = dict(id=1, response="hello", stop="eos", prompt_tokens=64, generated_tokens=2)
        with patch.object(local, "resolve_model") as resolve, patch.object(local, "running") as launch, \
                patch.object(local, "tuned_host", return_value=False), patch.object(bp, "verify_pool"), \
                patch.object(bp, "prefix_queue", return_value=[reply]) as queue:
            for name in ("qwen3-0.6b", "qwen3-4b"):
                model = resolve.return_value = Path(local.MODEL_FILES[name])
                for flag in ("--reuse-prefix", "--recompute-prefix"):
                    trace = ["llmcpu tiled attention AVX-512"] if flag == "--reuse-prefix" else []
                    launch.return_value.__enter__.return_value.evidence = trace
                    argv = ["batch_prompts.py", name, flag, "--tuned-ops", "--mask", "0x15"]
                    with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                            patch.object(sys, "stdin", io.StringIO('{"prompt":"hello"}\n')), \
                            patch.object(sys, "stdout", io.StringIO()) as out, \
                            patch.object(sys, "stderr", io.StringIO()) as err:
                        bp.main()
                    self.assertEqual(launch.call_args.args, (model, "cpu", 3, 2048))
                    opts = launch.call_args.kwargs
                    self.assertIs(opts["tuned_ops"], True)
                    self.assertEqual((opts["mask"], opts["weights"], opts["independent_prefix"]), ("0x15", "mapped", name))
                    self.assertEqual(queue.call_args.args[4:6], (flag == "--reuse-prefix", 1))
                    self.assertEqual(out.getvalue(), json.dumps(reply)+"\n")
                    self.assertEqual(err.getvalue().splitlines(), [
                        name+" "+local.prompt_attention_status(trace),
                        name+" "+local.paired_attention_status(trace, four_queries=name=="qwen3-4b")])

    def test_tuned_prefix_rejections(self):
        small = "qwen3-0.6b"
        invalid = [[small], ["granite-moe", "--reuse-prefix"], ["qwen2.5-1.5b", "--reuse-prefix"],
                   ["gpt-oss-20b", "--recompute-prefix", "--threads", "4"], ["qwen3-4b", "--reuse-prefix", "--ctx", "8192"]]
        for extra in (["--threads", "2"], ["--threads", "4"], ["--slots", "2"], ["--weights", "repack"],
                      ["--partial-prefix"], ["--prefix-window", "4"]):
            invalid.append([small, "--reuse-prefix", *extra])
        with patch.object(local, "resolve_model") as resolve:
            for options in invalid:
                argv = ["batch_prompts.py", *options, "--tuned-ops"]
                with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bp.main()
                self.assertEqual(stop.exception.code, 2)
            args = argparse.Namespace(model=small, slots=1, ctx=2048, weights="mapped", threads=3, tuned_ops=True)
            for changes in (dict(threads=True), dict(threads=3.0), dict(tuned_ops=1), dict(partial_prefix=True)):
                with self.assertRaisesRegex(ValueError, "tuned-ops"):
                    list(bp.run(argparse.Namespace(**(vars(args) | changes)), [], prefix_mode="reuse"))
            with self.assertRaisesRegex(ValueError, "tuned-ops"):
                list(bp.run(args, [], prefix_mode="reuse", prefix_window=4))
            resolve.assert_not_called()

    def test_tuned_prefix_environment(self):
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, LLMCPU_GROUPED_KV="1", LLMCPU_KV512_LONG="1", LLMCPU_FA512="0",
                           LLMCPU_FA512_MAX="1", LLMCPU_FA512_SOFTMAX="1", LLMCPU_FA512_SCORES="1",
                           LLMCPU_TEST_SLOT_LOGITS="1", LLMCPU_AVX512="0", LLMCPU_VNNI="0"):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for name in ("qwen3-0.6b", "qwen3-4b"):
                model = Path(local.MODEL_FILES[name])
                for ctx in local.PREFIX_CONTEXTS[name]:
                    for tuned in (False, True):
                        with local.running(model, "cpu", 3, ctx, weights="mapped", one_shot=True, tuned_ops=tuned,
                                           independent_slots=1, independent_prefix=name):
                            pass
                        cmd = process.call_args.args[0]
                        env = process.call_args.kwargs["env"]
                        features = {k:v for k,v in env.items() if k.startswith(("LLMCPU_KV512", "LLMCPU_FA512",
                                                                                "LLMCPU_GROUPED_KV"))}
                        self.assertEqual(features, local.operator_profile(model.name) if tuned else {})
                        self.assertEqual((env["LLMCPU_AVX512"], env["LLMCPU_VNNI"]), ("0", "0"))
                        self.assertNotIn("LLMCPU_TEST_SLOT_LOGITS", env)
                        self.assertEqual((env["LLMCPU_PREFIX_BLOCKS"], env["LLMCPU_INDEPENDENT"]), ("1", "kv"))
                        self.assertEqual(cmd[cmd.index("--ubatch-size")+1], "256")
                        self.assertEqual(cmd[cmd.index("--batch-size")+1], str(ctx))

    def test_tuned_prefix_launcher_guards(self):
        alias = "qwen3-0.6b"
        base = dict(model=Path(local.MODEL_FILES[alias]), backend="cpu", threads=3, ctx=2048, weights="mapped",
                    independent_prefix=alias, independent_slots=1, one_shot=True, tuned_ops=True)
        for bad in (dict(threads=2), dict(threads=3.0), dict(independent_partial=True),
                    dict(ctx=512, independent_prefix=None), dict(independent_slots=2),
                    dict(independent_prefix="qwen2.5-1.5b", model=Path(local.MODEL_FILES["qwen2.5-1.5b"]))):
            with self.subTest(bad=bad), self.assertRaises(ValueError), local.running(**(base | bad)):
                pass

    def test_dense_partial_credit(self):
        # These include a short common tail, unequal total lengths, and a
        # differing ID within the next group. Both directions must agree.
        for a, b, common, expected in (
                (63, 63, 62, 0), (95, 96, 95, 0), (96, 96, 31, 0), (96, 96, 32, 32),
                (256, 256, 256, 192), (256, 257, 256, 0), (257, 257, 257, 256),
                (352, 512, 320, 288), (513, 512, 511, 256), (741, 742, 671, 640),
                (741, 742, 672, 672), (741, 742, 730, 672), (768, 768, 768, 704),
                (770, 769, 730, 512), (2048, 2048, 2048, 1984)):
            left = [1]*a
            right = [1]*common + [2]*(b-common)
            with self.subTest(a=a, b=b, common=common):
                self.assertEqual(bp.dense_partial_reusable(left, right), expected)
                self.assertEqual(bp.dense_partial_reusable(right, left), expected)

    def test_dense_partial_queue(self):
        client = Mock()
        items = [bp.Request(i, i, "question", 4) for i in (1, 2)]
        prompts = [[1]*741, [1]*730+[2]*12]
        for cached in (512, 640, 672, 688, 704):
            client.json.side_effect = [answer(741, 0), answer(742, cached)]
            with patch.object(bp, "prompt_ids", side_effect=prompts):
                rows = bp.prefix_queue(client, items, 2048, True, True, partial_prefix=True, dense_partial=True)
                self.assertEqual(next(rows)["id"], 1)
                if cached == 672:
                    self.assertEqual(next(rows)["id"], 2)
                else:
                    with self.assertRaisesRegex(RuntimeError, "line 2"):
                        next(rows)

    def test_dense_partial_marker(self):
        client = Mock()
        for alias in local.PREFIX_DENSE_WORKERS:
            model = Path(local.MODEL_FILES[alias])
            for tile in (None, 16, 32, 32.0, "32"):
                props, slots = pool(model)
                slots[0]["llmcpu_prefix_dense"] = alias
                if tile is not None:
                    slots[0]["llmcpu_prefix_partial"] = tile
                client.json.side_effect = [props, slots]
                if type(tile) is int and tile == 32:
                    bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)
                else:
                    with self.assertRaises(RuntimeError):
                        bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)
            props, slots = pool(model)
            slots[0]["llmcpu_prefix_partial"] = 32
            client.json.side_effect = [props, slots]
            with self.assertRaisesRegex(RuntimeError, "dense prefix"):
                bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)

    def test_dense_partial_command(self):
        for alias in local.PREFIX_DENSE_WORKERS:
            argv = ["batch_prompts.py", alias, "--reuse-prefix", "--partial-prefix"]
            with patch.object(sys, "argv", argv), patch.object(sys, "stdin", io.StringIO('{"prompt":"Hello"}\n')), \
                    patch.object(local, "resolve_model", return_value=Path(local.MODEL_FILES[alias])), \
                    patch.object(local, "running") as launch, patch.object(bp, "verify_pool") as verify, \
                    patch.object(bp, "prefix_queue", return_value=[]) as queue:
                bp.main()
                self.assertEqual(launch.call_args.args[2:], (3, 2048))
                options = launch.call_args.kwargs
                self.assertEqual((options["independent_slots"], options["weights"]), (1, "mapped"))
                self.assertEqual(options["independent_prefix"], alias)
                self.assertIs(options["independent_partial"], True)
                self.assertIs(options["tuned_ops"], False)
                self.assertIs(verify.call_args.kwargs["partial_prefix"], True)
                self.assertEqual(queue.call_args.args[4:6], (True, 1))
                self.assertEqual(queue.call_args.kwargs, {"partial_prefix": True, "dense_partial": True})
            for extra in (["--threads", "4"], ["--slots", "2"], ["--ctx", "4096"],
                          ["--weights", "repack"], ["--prefix-window", "8"], ["--tuned-ops"]):
                with self.subTest(alias=alias, extra=extra), patch.object(sys, "argv", argv+extra), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bp.main()
                self.assertEqual(stop.exception.code, 2)

    def test_dense_partial_launch(self):
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, {"LLMCPU_PREFIX_PARTIAL":"other", "LLMCPU_KV512":"1",
                                        "LLMCPU_FA512":"1", "LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}, clear=True):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for alias in local.PREFIX_DENSE_WORKERS:
                model = Mock()
                model.name = local.MODEL_FILES[alias]
                model.stat.return_value.st_size = local.fetch_desktop.SINGLE_FILE_BYTES[alias]
                options = dict(model=model, backend="cpu", threads=3, ctx=2048, weights="mapped", one_shot=True,
                               independent_slots=1, independent_prefix=alias, independent_partial=True)
                with local.running(**options):
                    pass
                env = process.call_args.kwargs["env"]
                self.assertEqual((env["LLMCPU_PREFIX_DENSE"], env["LLMCPU_PREFIX_PARTIAL"]), (alias, alias))
                self.assertEqual((env["LLMCPU_MATRIX_ROWS"], env["LLMCPU_BATCH_MIN"]), ("0", "2"))
                self.assertEqual((env["LLMCPU_AVX512"], env["LLMCPU_VNNI"]), ("0", "0"))
                self.assertNotIn("LLMCPU_FA512", env)
                self.assertNotIn("LLMCPU_KV512", env)
                process.reset_mock()
                for bad in (dict(tuned_ops=True), dict(threads=2), dict(batch_min=3), dict(matrix_rows=16)):
                    with self.assertRaises(ValueError), local.running(**(options | bad)):
                        pass
                with patch.dict(os.environ, {"LLMCPU_VNNI":"1"}), self.assertRaises(ValueError), local.running(**options):
                    pass
                model.stat.return_value.st_size -= 1
                with self.assertRaises(ValueError), local.running(**options):
                    pass
                process.assert_not_called()


    def test_bad_launch(self):
        options = dict(model=Path(local.MODEL_FILES["granite-moe"]), backend="cpu", threads=3, ctx=2048,
                       weights="mapped", independent_slots=1, one_shot=True, independent_prefix="granite-moe")
        invalid = [dict(model=Path("other.gguf")), dict(independent_prefix="qwen3-0.6b"),
                   dict(independent_slots=None), dict(independent_slots=2), dict(ctx=512), dict(weights="repack"),
                   dict(ctx=8192), dict(ctx=4096.0), dict(ctx=2049), dict(ctx=2304), dict(ctx=16384),
                   dict(ubatch_size=256), dict(one_shot=False), dict(backend="stock"), dict(draft="schema"),
                   dict(grammar_scan=True), dict(screen_vocab=True), dict(fast_prefill=True), dict(tuned_ops=True),
                   dict(prefix_dir=Path(".")), dict(server="other"), dict(extra=("--cache-prompt",))]
        for name, limit in local.PREFIX_DENSE_WORKERS.items():
            base = dict(model=Path(local.MODEL_FILES[name]), independent_prefix=name)
            for bad in (dict(ctx=4096, threads=1), dict(ctx=8192), dict(batch_threads=2), dict(threads=limit+1),
                        dict(threads=True), dict(threads=0), dict(independent_partial=True, threads=2),
                        dict(independent_alias=name), dict(model=Path(local.MODEL_FILES["qwen2.5-1.5b-q5"]))):
                invalid.append({**base, **bad})
        with patch.object(local.subprocess, "Popen") as process:
            for bad in invalid:
                with self.subTest(bad=bad), self.assertRaises(ValueError), local.running(**{**options, **bad}):
                    pass
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
