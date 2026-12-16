"""Offline controls for GPT-OSS prompt blocks in the original attention ring."""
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
from oss_answer import MARKERS, ROLE

ALIAS = "gpt-oss-20b"
MODEL = Path(local.MODEL_FILES[ALIAS])
ROUTE = "llmcpu raw GGUF demand routes 24 projections 72 selected_bytes 1269043200 hint_bytes 0 fallback 0"
CHUNK = f"llmcpu raw GGUF demand routes 23 projections 69 selected_bytes {736 * 13219200} hint_bytes 0 fallback 0"


def pool(model, marker):
    return [dict(model_path=str(model), total_slots=1, default_generation_settings=dict(n_ctx=2048)),
            [dict(id=0, is_processing=False, speculative=False, n_ctx=2048,
                  llmcpu_prefix_block=256, llmcpu_prefix_oss=marker)]]


def reply(size, n, cached):
    return dict(id_slot=0, index=0, stop=True, truncated=False, content="ok", tokens_predicted=n,
                stop_type="limit" if n == 4 else "eos",
                timings=dict(prompt_n=size-cached, predicted_n=n, cache_n=cached),
                generation_settings=dict(temperature=0, n_predict=4, ignore_eos=False, backend_sampling=False))


class PrefixRing(unittest.TestCase):
    def test_cli(self):
        base = ["batch_prompts.py", ALIAS]
        with patch.object(bp, "run", return_value=[]) as run:
            for mode in ("reuse", "recompute"):
                with patch.object(sys, "argv", [*base, f"--{mode}-prefix", "--threads", "16"]):
                    bp.main()
                args = run.call_args.args[0]
                self.assertEqual((args.slots, args.ctx, args.weights), (1, 2048, "mapped"))
                self.assertEqual(run.call_args.kwargs["prefix_mode"], mode)
            run.reset_mock()
            for flags in ([], ["--slots", "1"], ["--reuse-prefix", "--threads", "17"],
                          ["--recompute-prefix", "--slots", "2"], ["--reuse-prefix", "--weights", "repack"],
                          ["--reuse-prefix", "--prefix-window", "4"], ["--reuse-prefix", "--ctx", "512"]):
                with patch.object(sys, "argv", base + flags), patch.object(sys, "stderr", io.StringIO()), \
                        self.subTest(flags=flags), self.assertRaises(SystemExit) as error:
                    bp.main()
                self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_chat_eos_and_rewind_boundaries(self):
        # Prompt size, actual sampled count, credit from the immediately prior row.
        # Repeated prompts end 255, 256 and 257 committed tokens past each cut.
        rows = [(510,2,0), (510,3,256), (510,4,256), (257,1,0),
                (1022,2,256), (1022,3,768), (1022,4,768), (769,1,0),
                (769,1,768), (513,1,0), (512,1,0), (257,1,256), (257,2,256)]
        lines = [json.dumps(dict(id=i, prompt=f"task {i}")) for i in range(len(rows))]
        with patch.object(local, "resolve_model", return_value=MODEL), \
                patch.object(local, "cpu_options", return_value=(3, None)), patch.object(local, "running") as launch:
            for raw in (True, False):
                for mode in ("reuse", "recompute"):
                    args = argparse.Namespace(model=ALIAS, slots=1, ctx=2048, weights="mapped", raw=raw,
                                              steps=4, threads=3, mask=None)
                    client = Mock(think=False)
                    launch.return_value.__enter__.return_value = client
                    answers = pool(MODEL, ALIAS)
                    if not raw:
                        markers = [dict(id=i, piece=s) for i, s in enumerate(MARKERS, 100)]
                        tail = ("<|start|>", "assistant", "<|channel|>", "analysis", "<|message|>", "<|end|>",
                                "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", " ")
                        codes = (102, 3, 103, 4, 104, 105, 102, 3, 103, 5, 104, 6)
                        parts = [dict(id=i, piece=p) for i, p in zip(codes, tail, strict=True)]
                        answers.extend([dict(tokens=markers), dict(tokens=parts)])
                    for i, (size, n, hit) in enumerate(rows):
                        ids = [1]*size
                        result = reply(size, n, hit if mode == "reuse" else 0)
                        if not raw:
                            answers.append(dict(prompt=f"chat {i}"+ROLE))
                            # Preserve the first block even for 257-ID prompts.
                            ids[255:257] = [102, 3]
                            ids[-2:] = [102, 3]
                            # The short answers cannot complete a final frame.
                            result["tokens"] = [1]*(n-1) + [100]
                        answers.extend([dict(tokens=ids), result])
                    client.json.side_effect = answers
                    output = list(bp.run(args, lines, prefix_mode=mode))
                    self.assertEqual(launch.call_args.kwargs["independent_prefix"], ALIAS)
                    self.assertEqual([r["generated_tokens"] for r in output], [r[1] for r in rows])
                    self.assertEqual([r["id"] for r in output], list(range(len(rows))))
                    if not raw:
                        self.assertTrue(all(r["response"] is None for r in output))
                    tokens = [c.args[1] for c in client.json.call_args_list
                              if c.args[0] == "/tokenize" and c.args[1]["add_special"]]
                    calls = [c.args[1] for c in client.json.call_args_list if c.args[0] == "/completion"]
                    for i, (t, c) in enumerate(zip(tokens, calls, strict=True)):
                        self.assertEqual(t["content"], f"task {i}" if raw else f"chat {i}"+ROLE)
                        self.assertIs(c["cache_prompt"], mode == "reuse" and i > 0)
                        self.assertFalse(c["ignore_eos"])

    def test_fail_closed(self):
        client = Mock()
        for model, marker in ((MODEL, None), (MODEL, True), (MODEL, "gpt-oss-120b"),
                              (Path(local.MODEL_FILES["granite-moe"]), ALIAS)):
            client.json.side_effect = pool(model, marker)
            with self.assertRaisesRegex(RuntimeError, "GPT-OSS"):
                bp.verify_pool(client, 1, 2048, model, prefix=True)
        for total, cached, n in ((512,0,1), (513,256,1), (512,256,1.0), (512,256,True)):
            client.json.side_effect = [reply(300, n, cached)]
            with self.assertRaisesRegex(RuntimeError, "line 2"):
                bp.complete_ids(client, bp.Request(2, "a", "text", 4), 0, [1]*300, [1]*510, ring_total=total)

    def test_tuned_commands(self):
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

    def test_extended_rewind(self):
        for cut in range(256, 1792, 256):
            for tail, predicted in ((255, 2), (255, 3), (256, 129), (256, 130), (257, 1)):
                for extend in (False, True):
                    previous = [1]*(cut + tail)
                    total = len(previous) + predicted - 1
                    expected = cut if total <= cut+256 or (
                        extend and cut % 512 == 0 and total <= cut+384 and tail <= 256) else 0
                    item = bp.Request(2, 2, "text", 4)
                    client = Mock()
                    for wrong in (False, True):
                        cached = (0 if expected else cut) if wrong else expected
                        client.json.return_value = reply(cut+1, 1, cached)
                        def send():
                            return bp.complete_ids(client, item, 0, [1]*(cut+1), previous,
                                                   ring_total=total, extend_rewind=extend)
                        if wrong:
                            with self.assertRaisesRegex(RuntimeError, "line 2"):
                                send()
                        else:
                            self.assertEqual(send()["id"], 2)

    def test_extended_rewind_markers(self):
        client = Mock()
        for marker in (None, True, 384, "384", "even-384", "even-385"):
            for extend in (False, True):
                answers = pool(MODEL, ALIAS)
                answers[1][0]["llmcpu_prefix_rewind"] = marker
                client.json.side_effect = answers
                if extend and marker == "even-384":
                    bp.verify_pool(client, 1, 2048, MODEL, prefix=True, extend_rewind=True)
                else:
                    with self.assertRaisesRegex(RuntimeError, "rewind"):
                        bp.verify_pool(client, 1, 2048, MODEL, prefix=True, extend_rewind=extend)
        client.json.side_effect = pool(MODEL, ALIAS)
        with self.assertRaisesRegex(RuntimeError, "rewind"):
            bp.verify_pool(client, 1, 2048, MODEL, prefix=True, extend_rewind=True)

    def test_extended_rewind_command(self):
        base = ["batch_prompts.py", ALIAS, "--extend-rewind"]
        with patch.object(local, "resolve_model", return_value=MODEL), \
                patch.object(local, "cpu_options", return_value=(3, None)), patch.object(local, "running") as launch:
            for name, mode in ((ALIAS, "--recompute-prefix"), ("granite-moe", "--reuse-prefix")):
                with patch.object(sys, "argv", [base[0], name, base[2], mode]), \
                        patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                    bp.main()
            launch.assert_not_called()
            client = Mock()
            launch.return_value.__enter__.return_value = client
            answers = pool(MODEL, ALIAS)
            answers[1][0]["llmcpu_prefix_rewind"] = "even-384"
            # 257 committed positions after 512, then a repeat and an
            # odd boundary. Returning to 512 from 769 requires a reset.
            rows = [(767,3,0), (513,1,512), (769,1,512), (769,1,768), (513,1,0)]
            for size, n, hit in rows:
                answers.extend([dict(tokens=[1]*size), reply(size, n, hit)])
            client.json.side_effect = answers
            with patch.object(sys, "argv", [*base, "--reuse-prefix", "--raw", "--steps", "4"]), \
                    patch.object(sys, "stdin", io.StringIO('{"prompt":"test"}\n'*len(rows))), \
                    patch.object(sys, "stdout", io.StringIO()) as out:
                bp.main()
            self.assertIs(launch.call_args.kwargs["extend_rewind"], True)
            self.assertEqual([json.loads(row)["generated_tokens"] for row in out.getvalue().splitlines()],
                             [n for _, n, _ in rows])

    def test_launcher(self):
        options = dict(model=MODEL, backend="cpu", threads=3, ctx=2048, weights="mapped",
                       independent_slots=1, one_shot=True, independent_prefix=ALIAS)
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, LLMCPU_PREFIX_OSS="wrong", LLAMA_ARG_SWA_FULL="1", LLMCPU_SLOT_OSS="1",
                           LLMCPU_PREFIX_REWIND="384"):
            for bad in (dict(extend_rewind=1), dict(extend_rewind=True, independent_prefix=None),
                        dict(extend_rewind=True, independent_prefix="granite-moe", model=Path(local.MODEL_FILES["granite-moe"])),
                        dict(threads=17), dict(threads=True), dict(model=Path("other.gguf")),
                        dict(extra=("--swa-full",)), dict(batch_threads=4), dict(weights="repack")):
                with self.assertRaises(ValueError), local.running(**{**options, **bad}):
                    pass
            process.assert_not_called()
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            with local.running(**options, extend_rewind=True):
                pass
            self.assertEqual(process.call_args.kwargs["env"]["LLMCPU_PREFIX_REWIND"], "384")
            for alias in (ALIAS, "granite-moe"):
                with local.running(**{**options, "model": Path(local.MODEL_FILES[alias]), "independent_prefix": alias}):
                    pass
                cmd, env = process.call_args.args[0], process.call_args.kwargs["env"]
                self.assertNotIn("--swa-full", cmd)
                self.assertNotIn("LLAMA_ARG_SWA_FULL", env)
                self.assertNotIn("LLMCPU_PREFIX_REWIND", env)
                self.assertNotIn("LLMCPU_SLOT_OSS", env)
                self.assertEqual(env.get("LLMCPU_PREFIX_OSS"), ALIAS if alias == ALIAS else None)
                self.assertEqual(env["LLMCPU_PREFIX_BLOCKS"], "1")
                if alias == ALIAS:
                    self.assertEqual(env["LLMCPU_INDEPENDENT"], "kv")
                for flag, value in (("-c","2048"), ("--batch-size","2048"), ("--ubatch-size","256")):
                    self.assertEqual(cmd[cmd.index(flag)+1], value)


if __name__ == "__main__":
    unittest.main()
