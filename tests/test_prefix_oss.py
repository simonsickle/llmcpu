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

    def test_launcher(self):
        options = dict(model=MODEL, backend="cpu", threads=3, ctx=2048, weights="mapped",
                       independent_slots=1, one_shot=True, independent_prefix=ALIAS)
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, LLMCPU_PREFIX_OSS="wrong", LLAMA_ARG_SWA_FULL="1", LLMCPU_SLOT_OSS="1"):
            for bad in (dict(threads=17), dict(threads=True), dict(model=Path("other.gguf")),
                        dict(extra=("--swa-full",)), dict(batch_threads=4), dict(weights="repack")):
                with self.assertRaises(ValueError), local.running(**{**options, **bad}):
                    pass
            process.assert_not_called()
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for alias in (ALIAS, "granite-moe"):
                with local.running(**{**options, "model": Path(local.MODEL_FILES[alias]), "independent_prefix": alias}):
                    pass
                cmd, env = process.call_args.args[0], process.call_args.kwargs["env"]
                self.assertNotIn("--swa-full", cmd)
                self.assertNotIn("LLAMA_ARG_SWA_FULL", env)
                self.assertNotIn("LLMCPU_SLOT_OSS", env)
                self.assertEqual(env.get("LLMCPU_PREFIX_OSS"), ALIAS if alias == ALIAS else None)
                self.assertEqual(env["LLMCPU_PREFIX_BLOCKS"], "1")
                if alias == ALIAS:
                    self.assertEqual(env["LLMCPU_INDEPENDENT"], "kv")
                for flag, value in (("-c","2048"), ("--batch-size","2048"), ("--ubatch-size","256")):
                    self.assertEqual(cmd[cmd.index(flag)+1], value)


if __name__ == "__main__":
    unittest.main()
