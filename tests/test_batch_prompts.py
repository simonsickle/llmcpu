"""Offline independent-slot launch, ownership and JSON Lines checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Event, Lock
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_prompts as bp


def answer(slot, stop="limit", n=4):
    return dict(id_slot=slot, index=0, stop=True, stop_type=stop, truncated=False, content="東京",
                timings=dict(prompt_n=3, predicted_n=n, cache_n=0), tokens_predicted=n,
                generation_settings=dict(temperature=0, n_predict=4, ignore_eos=False, backend_sampling=False))


class Prompts(unittest.TestCase):
    def test_parse(self):
        data = '\n{"id":"A","prompt":"qué","steps":2}\n{"prompt":"ok"}\n'
        self.assertEqual(list(bp.requests(io.StringIO(data), 6, 256)),
                         [bp.Request(2, "A", "qué", 2), bp.Request(3, 3, "ok", 6)])
        for bad in ("[]", "{", "1", '{}', '{"prompt":" "}', '{"prompt":7}',
                    '{"prompt":"a","steps":true}', '{"prompt":"a","id":false}',
                    '{"prompt":"a","steps":0}', '{"prompt":"a","steps":254}', '{"prompt":"a","slot":1}'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Line 2"):
                list(bp.requests([" ", bad], 6, 256))

    def test_completion(self):
        item = bp.Request(3, "task", "A", 4)
        client = Mock(think=False)
        for reason, count in (("limit",4), ("eos",2)):
            client.json.reset_mock()
            client.json.side_effect = [{"prompt":"chat"}, {"tokens":[1, 2, 3]}, answer(1, reason, count)]
            data = bp.complete(client, item, 1, 256, False)
            self.assertEqual(data, dict(id="task", response="東京", prompt_tokens=3, generated_tokens=count, stop=reason))
            self.assertEqual([c.args[0] for c in client.json.call_args_list],
                             ["/apply-template", "/tokenize", "/completion"])
            self.assertEqual(client.json.call_args_list[0].args[1]["messages"], [{"role":"user", "content":"A"}])
            params = client.json.call_args_list[-1].args[1]
            self.assertEqual(params["id_slot"], 1)
            self.assertEqual(params["prompt"], [1, 2, 3])
            self.assertEqual(params["temperature"], 0)
            self.assertFalse(params["cache_prompt"] or params["ignore_eos"])
        for change in (dict(id_slot=3), dict(truncated=True), dict(stop=False), dict(index=1), dict(stop_type="none"),
                       dict(tokens_predicted=2), dict(timings=dict(prompt_n=3, predicted_n=4, cache_n=1))):
            client.json.side_effect = [{"tokens":[1, 2, 3]}, {**answer(1), **change}]
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "line 3"):
                bp.complete(client, item, 1, 256, True)
        client.json.side_effect = [{"tokens":[8]*251}]
        with self.assertRaisesRegex(ValueError, "251 prompt tokens"):
            bp.complete(client, item, 1, 256, True)

    def test_slot_reuse_and_order(self):
        # The first input waits for a third request to start in the other
        # slot. A fixed group barrier or output in completion order fails.
        event = Event()
        lock = Lock()
        active = set()
        def worker(client, item, slot, ctx, raw):
            with lock:
                self.assertNotIn(slot, active)
                active.add(slot)
            try:
                if item == 0:
                    self.assertTrue(event.wait(5))
                if item == 2:
                    self.assertEqual(slot, 1)
                    event.set()
                return item
            finally:
                with lock:
                    active.remove(slot)
        with patch.object(bp, "complete", worker):
            self.assertEqual(list(bp.process(None, range(27), 2, 256, False)), list(range(27)))
        self.assertFalse(active)

    def test_verify_before_input(self):
        client = Mock()
        props = dict(model_path="a.gguf", total_slots=2, default_generation_settings=dict(n_ctx=256))
        rows = [dict(id=i, is_processing=False, speculative=False, n_ctx=256, llmcpu_slot_policy="exact")
                for i in range(2)]
        client.json.side_effect = [props, rows]
        bp.verify_pool(client, 2, 256, Path("a.gguf"))
        for change in (dict(id=1), dict(speculative=True), dict(is_processing=True), dict(n_ctx=512),
                       dict(llmcpu_slot_policy=None), dict(llmcpu_slot_policy="serial")):
            client.json.side_effect = [props, [{**rows[0], **change}, rows[1]]]
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                bp.verify_pool(client, 2, 256, Path("a.gguf"))

        client.json.side_effect = [props, rows]
        with self.assertRaises(RuntimeError):
            bp.verify_pool(client, 2, 256, Path("other.gguf"))

    def test_granite_pool_limit(self):
        args = Mock(model="granite-moe", threads=17, slots=2, steps=8, ctx=256, mask=None)
        with patch.object(bp.local, "resolve_model", return_value=Path("a.gguf")), \
                patch.object(bp.local, "cpu_options", return_value=(17, None)), \
                patch.object(bp.local, "running") as launch:
            with self.assertRaisesRegex(ValueError, "16 or fewer"):
                list(bp.run(args, ['{"prompt":"OK"}']))
            launch.assert_not_called()

    def test_dense_alias(self):
        model = Path(bp.local.MODEL_FILES["qwen2.5-1.5b"])
        with patch.object(bp.local, "resolve_model", return_value=model), \
                patch.object(bp.local, "cpu_options", return_value=(3, None)), \
                patch.object(bp.local, "running") as launch, patch.object(bp, "verify_pool"), \
                patch.object(bp, "process", return_value=[]):
            for name, slots, alias in (("qwen2.5-1.5b", 2, "qwen2.5-1.5b"),
                                      ("qwen2.5-1.5b", 1, None), (str(model), 2, None),
                                      ("granite-moe", 4, None), ("qwen3-0.6b", 2, None)):
                args = Mock(model=name, slots=slots, steps=4, ctx=256, weights="repack")
                list(bp.run(args, ['{"prompt":"OK"}']))
                self.assertEqual(launch.call_args.kwargs["independent_alias"], alias)

    def test_two_slot_cli(self):
        rows = "llmcpu independent rows 3"
        wide = "llmcpu Q4_K two split AVX-512 VNNI"
        narrow = "llmcpu Q4_K raw rows AVX2"
        absent = "Two-input Q4_K was not observed."
        cases = (([rows, wide], "Two-input Q4_K ran on AVX-512 VNNI."),
                 ([rows, narrow], "Two-input Q4_K ran on AVX2."),
                 (["llmcpu Q4_K raw rows AVX-VNNI", rows], "Two-input Q4_K ran on AVX-VNNI."),
                 ([], absent), ([wide], absent), ([rows], absent), ([rows, "note " + wide], absent),
                 ([rows, wide + " extra"], absent), ([rows, narrow, wide], absent))
        self.check_q4_cli(2, cases)

    def test_four_slot_cli(self):
        rows = "llmcpu independent rows 3"
        two = "llmcpu Q4_K two split AVX-512 VNNI"
        four = "llmcpu Q4_K four split AVX-512 VNNI"
        narrow = "llmcpu Q4_K raw rows AVX2"
        wide = "Grouped Q4_K ran on AVX-512 VNNI."
        absent = "Grouped Q4_K was not observed."
        cases = (([rows, four], wide), ([rows, two], wide), ([two, rows, four], wide),
                 ([rows, narrow], "Grouped Q4_K ran on AVX2."),
                 (["llmcpu Q4_K raw rows AVX-VNNI", rows], "Grouped Q4_K ran on AVX-VNNI."),
                 ([], absent), ([four], absent), ([rows], absent), ([rows, "note " + four], absent),
                 ([rows, four, narrow], absent), ([rows, four, four], absent),
                 ([rows, two, four + " extra"], absent))
        self.check_q4_cli(4, cases)

    def check_q4_cli(self, slots, cases):
        alias = "qwen2.5-1.5b"
        model = Path(bp.local.MODEL_FILES[alias])
        flags = ["batch_prompts.py", alias, "--slots", str(slots), "--ctx", "256",
                 "--weights", "mapped", "--mask", "0x15"]
        with patch.object(bp.local, "resolve_model", return_value=model), \
                patch.object(bp.local, "running") as launch, patch.object(bp, "verify_pool"), \
                patch.object(bp, "process", return_value=[dict(id=1), dict(id=2)]):
            for i, (trace, status) in enumerate(cases):
                argv = flags + ["--tuned-ops"] + (["--threads", "3"] if i else [])
                launch.return_value.__enter__.return_value.evidence = trace
                with self.subTest(trace=trace), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stdin", io.StringIO('{"prompt":"hello"}\n' * 2)), \
                        patch.object(sys, "stdout", io.StringIO()) as out, \
                        patch.object(sys, "stderr", io.StringIO()) as err:
                    bp.main()
                self.assertEqual(launch.call_args.args, (model, "cpu", 3, 256))
                opts = launch.call_args.kwargs
                self.assertEqual((opts["independent_alias"], opts["independent_slots"], opts["independent_prefix"]),
                                 (alias, slots, None))
                self.assertEqual((opts["mask"], opts["weights"]), ("0x15", "mapped"))
                self.assertIs(opts["tuned_ops"], True)
                self.assertEqual(out.getvalue(), '{"id": 1}\n{"id": 2}\n')
                self.assertEqual(err.getvalue(), f"{alias} {status}\n")

    def test_four_slot_live_and_defaults(self):
        alias = "qwen2.5-1.5b"
        model = Path(bp.local.MODEL_FILES[alias])
        argv = ["batch_prompts.py", alias, "--ctx", "256", "--weights", "mapped", "--tuned-ops", "--live"]
        with patch.object(sys, "platform", "linux"), patch.object(sys, "argv", argv), \
                patch.object(bp.local, "resolve_model", return_value=model), \
                patch.object(bp.local, "running") as launch, patch.object(bp, "verify_pool"), \
                patch.object(bp.select, "poll", create=True), \
                patch.object(bp, "live_rows", return_value=iter([bp.Request(1, "x", "Hi", 1)])), \
                patch.object(bp, "process_live", return_value=[]) as live, \
                patch.object(sys, "stderr", io.StringIO()) as err:
            launch.return_value.__enter__.return_value.evidence = []
            bp.main()
        self.assertEqual(launch.call_args.args, (model, "cpu", 3, 256))
        self.assertEqual(launch.call_args.kwargs["independent_slots"], 4)
        self.assertEqual(live.call_args.args[2:4], (4, 256))
        self.assertEqual(err.getvalue(), f"{alias} Grouped Q4_K was not observed.\n")

    def test_q4_queue_rejections(self):
        for slots in (2, 4):
            self.check_q4_rejections(slots)

    def check_q4_rejections(self, slots):
        opts = dict(model="qwen2.5-1.5b", slots=slots, ctx=256, threads=3, weights="mapped", tuned_ops=True)
        with patch.object(bp.local, "resolve_model") as resolve:
            for changes in (dict(slots=1), dict(slots=8), dict(slots=float(slots)), dict(ctx=512), dict(ctx=256.0),
                            dict(weights="repack"), dict(threads=2), dict(threads=3.0), dict(tuned_ops=1),
                            dict(model="qwen3-0.6b"), dict(partial_prefix=True), dict(slot_gaps=True)):
                args = bp.argparse.Namespace(**(opts | changes))
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    list(bp.run(args, []))
            for mode, window in (("reuse", 1), ("recompute", 1), (None, 4)):
                with self.assertRaises(ValueError):
                    list(bp.run(bp.argparse.Namespace(**opts), [], prefix_mode=mode, prefix_window=window))
            resolve.assert_not_called()

    def test_two_slot_operators(self):
        self.check_q4_operators(2)

    def test_four_slot_operators(self):
        self.check_q4_operators(4)

    def check_q4_operators(self, slots):
        local = bp.local
        alias = "qwen2.5-1.5b"
        opts = dict(model=Path(local.MODEL_FILES[alias]), backend="cpu", weights="mapped", threads=3, ctx=256,
                    independent_alias=alias, independent_slots=slots, one_shot=True)
        expected = dict(LLMCPU_Q4_TWO="split", LLMCPU_Q4_RAW_BATCH="1")
        if slots == 4:
            expected["LLMCPU_Q4_FOUR"] = "1"
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as launch, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            launch.return_value.poll.return_value = None
            for changes in (dict(independent_alias=None), dict(independent_slots=float(slots)), dict(ctx=512),
                            dict(weights="repack"), dict(threads=4), dict(batch_threads=3.0),
                            dict(matrix_rows=16), dict(batch_min=8), dict(one_shot=False), dict(bench=True),
                            dict(park_idle=True), dict(tuned_decode=True), dict(independent_partial=True)):
                with self.subTest(changes=changes), self.assertRaises(ValueError), \
                        local.running(**(opts | changes), tuned_ops=True):
                    pass
            launch.assert_not_called()
            for features in ({}, dict(LLMCPU_AVX512="256"), dict(LLMCPU_AVX512="0", LLMCPU_VNNI="0")):
                # TemporaryFile caches its directory for the whole test process.
                scratch = {k: os.environ[k] for k in ("TMPDIR", "TEMP", "TMP") if k in os.environ}
                with patch.dict(os.environ, scratch, clear=True, LLMCPU_Q4_RAW_BATCH="0", LLMCPU_Q4_TWO="t0_2",
                                LLMCPU_Q4_FOUR="1", LLMCPU_Q4_GEMV4="1", LLMCPU_TEST_SLOT_LOGITS="1",
                                **features):
                    for tuned in (False, True, False):
                        with local.running(**opts, tuned_ops=tuned) as client:
                            self.assertEqual(client.operators, expected if tuned else None)
                        cmd = launch.call_args.args[0]
                        env = launch.call_args.kwargs["env"]
                        self.assertEqual(env["LLMCPU_SLOT_DENSE"], alias)
                        self.assertEqual(env["LLMCPU_SLOT_POLICY"], "exact")
                        self.assertNotIn("LLMCPU_TEST_SLOT_LOGITS", env)
                        self.assertNotIn("LLMCPU_Q4_GEMV4", env)
                        if slots == 2 or not tuned:
                            self.assertNotIn("LLMCPU_Q4_FOUR", env)
                        self.assertEqual({k: env[k] for k in features}, features)
                        controls = {k: v for k, v in env.items() if k.startswith("LLMCPU_")}
                        if tuned:
                            self.assertEqual(cmd, plain_command)
                            self.assertEqual(controls, plain_controls | expected)
                        else:
                            self.assertTrue(expected.keys().isdisjoint(controls))
                            plain_command, plain_controls = cmd, controls
                    self.assertEqual(os.environ["LLMCPU_Q4_TWO"], "t0_2")

    def test_isolated_settings(self):
        local = bp.local
        model = Path("granite.gguf")
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.weight_cache, "options", side_effect=lambda m, b, w, *a, **kw: (w, [])), \
                patch.object(local.socket, "socket") as sock, \
                patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, LLMCPU_SLOT_POLICY="serial", LLMCPU_GREEDY="0", LLMCPU_TEST_IDS="1",
                           LLMCPU_TEST_SLOT_LOGITS="1", LLMCPU_AVX512="256", LLAMA_ARG_N_PARALLEL="7",
                           LLMCPU_SLOT_DENSE="qwen3-4b", LLMCPU_GROUPED_KV="1", LLMCPU_QWEN_GRAMMAR="q15"):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for slots in (1, 2, 4):
                with local.running(model, "cpu", 3, 512, weights="mapped", one_shot=True, independent_slots=slots):
                    pass
                cmd = process.call_args.args[0]
                env = process.call_args.kwargs["env"]
                for flag, value in (("--parallel",slots), ("-t",3), ("-tb",3), ("-c",slots*512),
                                    ("--ubatch-size",512), ("--batch-size",slots*512), ("-ngl",0),
                                    ("--cache-ram",0), ("--ctx-checkpoints",0)):
                    self.assertEqual(cmd.count(flag),1)
                    self.assertEqual(cmd[cmd.index(flag)+1],str(value))
                for arg in ("--cont-batching","--no-kv-unified","--no-cache-prompt","--slots","--no-context-shift"):
                    self.assertIn(arg,cmd)
                self.assertEqual(env.get("LLMCPU_SLOT_POLICY"), "exact" if slots > 1 else None)
                self.assertEqual(env["LLMCPU_GREEDY"],"1")
                self.assertEqual(env["LLMCPU_AVX512"],"256")
                for key in ("LLMCPU_TEST_IDS","LLMCPU_TEST_SLOT_LOGITS","LLAMA_ARG_N_PARALLEL","LLMCPU_SLOT_DENSE"):
                    self.assertNotIn(key,env)
            alias = "qwen2.5-1.5b"
            qwen = Path(local.MODEL_FILES[alias])
            options = dict(model=qwen, backend="cpu", threads=64, ctx=256, weights="repack",
                           independent_alias=alias, one_shot=True, independent_slots=4)
            for slots, chosen, layout in ((4, alias, "repack"), (2, alias, "mapped"), (2, None, "repack")):
                with local.running(**dict(options, independent_slots=slots, independent_alias=chosen, weights=layout)):
                    pass
                env = process.call_args.kwargs["env"]
                self.assertEqual(env.get("LLMCPU_SLOT_DENSE"), chosen)
                self.assertEqual(env["LLMCPU_SLOT_POLICY"], "exact")
                self.assertEqual(env["LLMCPU_AVX512"], "256")
                for key in ("LLMCPU_GROUPED_KV", "LLMCPU_QWEN_GRAMMAR", "LLMCPU_STABLE", "LLMCPU_ORDERED"):
                    self.assertNotIn(key, env)
            process.reset_mock()
            for bad in (dict(threads=65), dict(threads=0), dict(independent_slots=None), dict(independent_slots=1),
                        dict(model=Path(local.MODEL_FILES["qwen2.5-1.5b-q5"])), dict(grammar_scan=True),
                        dict(independent_alias=str(qwen)), dict(weights="auto"),
                        dict(independent_alias="qwen3-4b", model=Path(local.MODEL_FILES["qwen3-4b"]))):
                with self.subTest(bad=bad), self.assertRaises(ValueError), local.running(**{**options, **bad}):
                    pass
            process.assert_not_called()
            for extra in (dict(draft="schema"),dict(batch_threads=4),dict(think=True),dict(ubatch_size=16)):
                with self.assertRaisesRegex(ValueError, "Independent"), \
                        local.running(model,"cpu",3,256,weights="mapped",one_shot=True,independent_slots=2,**extra):
                    pass

    def test_live_cli(self):
        name = "granite-moe"
        with patch.object(bp, "run", return_value=[]) as run:
            for platform, flags in (("win32", []), ("linux", ["tasks.jsonl"]),
                                    ("linux", ["--slots", "1"]), ("linux", ["--reuse-prefix"]),
                                    ("linux", ["--recompute-prefix"]), ("linux", ["--prefix-window", "4"])):
                with self.subTest(platform=platform, flags=flags), patch.object(sys, "platform", platform), \
                        patch.object(sys, "argv", ["batch_prompts.py", name, "--live", *flags]), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bp.main()
                self.assertEqual(stop.exception.code, 2)
            run.assert_not_called()
            with patch.object(sys, "platform", "linux"), \
                    patch.object(sys, "argv", ["batch_prompts.py", name, "--live"]):
                bp.main()
            args, source = run.call_args.args
            self.assertTrue(args.live)
            self.assertEqual((source, args.input, args.slots), (sys.stdin, "-", 4))


@unittest.skipUnless(sys.platform == "linux", "Linux pipe input")
class LivePipe(unittest.TestCase):
    @contextmanager
    def session(self, slots=4, worker=None):
        args = bp.argparse.Namespace(model="granite-moe", input="-", threads=3, slots=slots, steps=4,
                                     ctx=256, mask=None, weights="repack", raw=True, live=True)
        rows = Queue()
        r, w = os.pipe()
        with os.fdopen(r, "rb", buffering=0) as source, \
                patch.object(bp.local, "resolve_model", return_value=Path("model.gguf")), \
                patch.object(bp.local, "cpu_options", return_value=(3, None)), \
                patch.object(bp.local, "running"), patch.object(bp, "verify_pool"), \
                patch.object(bp, "complete", worker or (lambda client, item, *a: item)), \
                ThreadPoolExecutor(max_workers=1) as driver:
            def consume():
                for row in bp.run(args, source):
                    rows.put(row)

            done = driver.submit(consume)
            # On failure, close input before joining the test driver.
            with os.fdopen(w, "wb", buffering=0) as output:
                yield output, rows, done
            done.result(timeout=5)

    def test_open_bursts_partial_bytes_and_eof(self):
        for slots in (2, 4, 8):
            with self.subTest(slots=slots), self.session(slots) as (pipe, rows, done):
                city = "東京".encode("utf-8")
                pipe.write(b'\n{"prompt":"a"}\n \r\n{"prompt":"' + city[:1])
                self.assertEqual(rows.get(timeout=5), bp.Request(2, 2, "a", 4))
                pipe.write(city[1:] + b'","steps":1}\r\n')
                self.assertEqual(rows.get(timeout=5), bp.Request(4, 4, "東京", 1))
                for size in (1, 3, 2, 4, 8):
                    pipe.write(b'{"prompt":"b"}\n' * size)
                    self.assertEqual([rows.get(timeout=5).prompt for _ in range(size)], ["b"] * size)
                self.assertFalse(done.done())
                pipe.write(b'{"id":"last","prompt":"z"}')
            self.assertEqual(rows.get(timeout=5), bp.Request(23, "last", "z", 4))
            self.assertTrue(rows.empty())

    def test_refill_and_bounded_order(self):
        release, fourth = Event(), Event()

        def work(client, item, slot, ctx, raw):
            if item.line == 1:
                self.assertEqual(slot, 0)
                self.assertTrue(release.wait(5))
            elif item.line <= 4:
                self.assertEqual(slot, 1)
                if item.line == 4:
                    fourth.set()
            else:
                self.assertTrue(release.is_set())
            return item.line

        with self.session(2, work) as (pipe, rows, done):
            pipe.write(b'{"prompt":"Q"}\n' * 12)
            try:
                self.assertTrue(fourth.wait(5))
                self.assertTrue(rows.empty())
            finally:
                release.set()
            self.assertEqual([rows.get(timeout=5) for _ in range(12)], list(range(1, 13)))
            self.assertFalse(done.done())

    def test_error_with_open_input(self):
        def fail(client, item, slot, ctx, raw):
            raise RuntimeError("completion failed")

        with self.assertRaisesRegex(RuntimeError, "completion failed"), \
                self.session(worker=fail) as (pipe, rows, done):
            pipe.write(b'{"prompt":"A"}\n{"prompt":')
            done.result(timeout=5)

        with self.assertRaisesRegex(ValueError, "Line 4"), self.session() as (pipe, rows, done):
            pipe.write(b' \n{"prompt":"Q"}\n')
            self.assertEqual(rows.get(timeout=5).line, 2)
            pipe.write(b'\n{\n')
            done.result(timeout=5)

    def test_empty_and_invalid_inputs(self):
        with self.session() as (pipe, rows, done):
            pipe.write(b'\n \n')
        self.assertTrue(rows.empty())
        with self.assertRaises(UnicodeDecodeError), self.session() as (pipe, rows, done):
            pipe.write(b'{"prompt":"\xff"}\n')
            done.result(timeout=5)
        args = bp.argparse.Namespace(model="granite-moe", input="-", slots=4, threads=3, weights="repack",
                                     steps=4, ctx=256, live=True)
        with open(__file__, "rb") as f, self.assertRaisesRegex(ValueError, "pipe"):
            list(bp.run(args, f))


if __name__ == "__main__":
    unittest.main()
