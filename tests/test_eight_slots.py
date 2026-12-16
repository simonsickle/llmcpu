"""Model-free controls for eight short independent CPU requests."""
import io
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_prompts as bp
import local

ALIASES = ("granite-moe", "qwen3-0.6b")


class EightSlots(unittest.TestCase):
    def test_cli(self):
        with patch.object(bp, "run", return_value=[]) as run:
            for alias in ALIASES:
                for flags, slots, ctx in (([], 4, 512), (["--slots","8","--ctx","256"], 8, 256),
                                          (["--slots","1","--ctx","256"], 1, 256)):
                    with patch.object(sys, "argv", ["batch_prompts.py", alias, *flags]):
                        bp.main()
                    args = run.call_args.args[0]
                    self.assertEqual((args.slots, args.ctx, args.weights), (slots, ctx, "repack"))
                    self.assertIsNone(run.call_args.kwargs["prefix_mode"])
            run.reset_mock()
            for alias, flags in [(name, ["--ctx","256"]) for name in
                                 ("qwen2.5-1.5b", "qwen3-4b", "gpt-oss-20b")] + [
                    ("granite-moe", extra) for extra in ([], ["--ctx","512"], ["--ctx","256","--weights","mapped"],
                     ["--ctx","256","--reuse-prefix"], ["--ctx","256","--recompute-prefix"],
                     ["--ctx","256","--extended"], ["--ctx","256","--prefix-window","4"])]:
                with patch.object(sys, "argv", ["batch_prompts.py", alias, "--slots", "8", *flags]), \
                        patch.object(sys, "stderr", io.StringIO()), self.subTest(alias=alias, flags=flags), \
                        self.assertRaises(SystemExit) as error:
                    bp.main()
                self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_launch(self):
        opts = dict(backend="cpu", threads=3, ctx=256, weights="repack", one_shot=True, independent_slots=8)
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as process, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, LLMCPU_SLOT_DENSE="qwen3-4b", LLMCPU_SLOT_POLICY="cap4",
                           LLMCPU_GROUPED_KV="1", LLMCPU_PREFIX_BLOCKS="1", LLMCPU_AVX512="0", LLMCPU_VNNI="0"):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            process.return_value.poll.return_value = None
            for alias in ALIASES:
                model = Path(local.MODEL_FILES[alias])
                with local.running(model, **opts):
                    pass
                cmd, env = process.call_args.args[0], process.call_args.kwargs["env"]
                self.assertEqual(env["LLMCPU_SLOT_POLICY"], "pool8")
                self.assertEqual((env["LLMCPU_AVX512"], env["LLMCPU_VNNI"]), ("0", "0"))
                for key in ("LLMCPU_SLOT_DENSE", "LLMCPU_GROUPED_KV", "LLMCPU_PREFIX_BLOCKS", "LLMCPU_DEMAND"):
                    self.assertNotIn(key, env)
                for key, value in (("--parallel",8), ("--threads-http",8), ("-c",2048), ("--batch-size",2048),
                                   ("--ubatch-size",256), ("-t",3), ("-tb",3), ("-ngl",0), ("--cache-ram",0)):
                    self.assertEqual(cmd[cmd.index(key)+1], str(value))
                self.assertNotIn("--no-repack", cmd)
                for flag in ("--slots", "--no-kv-unified", "--cont-batching", "--no-cache-prompt", "--no-context-shift"):
                    self.assertIn(flag, cmd)
            process.reset_mock()
            invalid = [dict(weights="mapped"), dict(model=Path("other.gguf")), dict(independent_slots=7),
                       dict(ctx=512), dict(ctx=256.0), dict(backend="stock"), dict(batch_threads=4),
                       dict(threads=17), dict(threads=True), dict(threads=0), dict(extra=("--cache-prompt",)),
                       dict(independent_alias="qwen2.5-1.5b"), dict(independent_prefix="granite-moe"),
                       dict(model=Path(local.MODEL_FILES["qwen2.5-1.5b"])), dict(grammar_rows=True)]
            for bad in invalid:
                args = {**opts, "model": Path(local.MODEL_FILES["granite-moe"]), **bad}
                with self.subTest(bad=bad), self.assertRaises(ValueError), local.running(**args):
                    pass
            process.assert_not_called()

    def test_require_pool8(self):
        model = Path(local.MODEL_FILES["qwen3-0.6b"])
        props = dict(model_path=str(model), total_slots=8, default_generation_settings=dict(n_ctx=256))
        rows = [dict(id=i, n_ctx=256, is_processing=False, speculative=False, llmcpu_slot_policy="pool8")
                for i in range(8)]
        client = Mock()
        client.json.side_effect = [props, rows]
        bp.verify_pool(client, 8, 256, model)
        for bad in [dict(llmcpu_slot_policy=s) for s in (None, "serial", "exact", "extended", "cap4")] + [
                dict(id=0), dict(n_ctx=512), dict(speculative=True), dict(is_processing=True)]:
            client.json.side_effect = [props, [*rows[:-1], {**rows[-1], **bad}]]
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                bp.verify_pool(client, 8, 256, model)

    def test_refill_in_order(self):
        # Seven workers remain busy until the eighth finishes early and
        # handles a replacement. Output must still follow request order.
        release = threading.Event()
        first = threading.Barrier(8)
        items = [bp.Request(i+1, i, "a", 4) for i in range(9)]

        def serve(client, item, slot, ctx, raw):
            if item.key < 8:
                self.assertEqual(slot, item.key)
                first.wait(timeout=5)
            if item.key < 7:
                self.assertTrue(release.wait(timeout=5))
            elif item.key == 8:
                self.assertEqual(slot, 7)
                release.set()
            return item.key

        with patch.object(bp, "complete", side_effect=serve):
            self.assertEqual(list(bp.process(None, items, 8, 256, True)), list(range(9)))


if __name__ == "__main__":
    unittest.main()
