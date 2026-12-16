"""Offline checks for mapped Qwen3 0.6B partial prefix reuse."""
import io
import itertools
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_prompts as bp
import local


def path(ids):
    """Independent prefix tree with full-block and terminal branches."""
    blocks = (len(ids) - 1) // 256 if ids else 0
    result = [(256, "full", ids[256*i:256*i+256]) for i in range(blocks)]
    tail = ids[256*blocks:]
    reserve = 16 if len(tail) < 64 else 64
    for i in range(0, len(tail)-reserve-15, 16):
        result.append((16, reserve, tail[i:i+16]))
    return result


def score(a, b):
    n = 0
    for x, y in zip(path(a), path(b)):
        if x != y:
            break
        n += x[0]
    return n


def response(n, cache, content="ok"):
    return dict(id_slot=0, index=0, stop=True, stop_type="eos", truncated=False, content=content,
                timings=dict(prompt_n=n-cache, predicted_n=2, cache_n=cache), tokens_predicted=2,
                generation_settings=dict(temperature=0, n_predict=4, ignore_eos=False, backend_sampling=False))


class PartialPrefix(unittest.TestCase):
    def test_boundaries(self):
        ids = list(range(2048))
        for x, y, expected in ((0, 32, 0), (31, 63, 0), (32, 32, 16), (47, 48, 16),
                               (48, 63, 32), (63, 64, 0), (63, 96, 0), (64, 96, 0),
                               (79, 96, 0), (80, 96, 16), (96, 96, 32), (225, 224, 160),
                               (255, 256, 176), (256, 256, 192), (256, 257, 0), (257, 257, 256),
                               (319, 352, 256), (416, 421, 352), (512, 513, 256), (2045, 2045, 1968)):
            first, second = ids[:x], ids[:y]
            self.assertEqual(score(first, second), expected)
            self.assertEqual(bp.partial_reusable(first, second), expected)
            self.assertEqual(bp.partial_reusable(second, first), expected)
        for base in (0, 256, 1024, 1792):
            for common in (0, 15, 16, 17, 31, 32, 33, 63, 64, 65, 159, 160, 161, 223):
                row = ids[:base+224]
                other = row.copy()
                other[base+common] = 99_999
                self.assertEqual(bp.partial_reusable(row, other), base + min(160, common // 16 * 16))

    def test_order(self):
        for lengths in ((63, 96, 63, 80, 32, 112, 48, 96),
                        (257, 319, 336, 319, 512, 512, 336, 257),
                        (63, 224, 63, 512, 224, 512, 63, 63)):
            rows = [[1]*n for n in lengths]
            hits = [[score(a, b) for b in rows] for a in rows]
            def total(order):
                return sum(hits[i][j] for i, j in itertools.pairwise(order))
            order = bp.prefix_order(rows, bp.partial_reusable)
            self.assertEqual((order[0], order[-1]), (0, 7))
            self.assertEqual(sorted(order), list(range(8)))
            best = max(total((0, *middle, 7)) for middle in itertools.permutations(range(1, 7)))
            self.assertEqual(total(order), best)
        short, wide = [1]*63, [1]*96
        rows = [short, wide, short, wide]
        self.assertEqual(bp.prefix_order(rows), [0, 1, 2, 3])
        self.assertEqual(bp.prefix_order(rows, bp.partial_reusable), [0, 2, 1, 3])
        self.assertEqual(bp.prefix_order([short]*64, bp.partial_reusable), list(range(64)))

    def test_partial_eof(self):
        # A and B share a prefix. C is unrelated. At EOF the last B can
        # join its group, saving a reload of the common prefix.
        fixed = [0, 3, 6, 2, 5, 1, 4, 7]
        tail = [0, 3, 6, 1, 4, 7, 2, 5]
        for shared, inner, rest in ((256, 768, 1), (16, 16, 31)):
            docs = [1, 2, 3, 1, 2, 3, 1, 2]
            rows = [[int(doc == 3)] * shared + [doc] * inner + [100+i] * rest
                    for i, doc in enumerate(docs)]
            for width, expected in ((8, fixed), (9, tail), (64, tail)):
                calls, reads = [], []
                def items():
                    for i in range(len(rows)):
                        reads.append(i)
                        yield bp.Request(i+1, i, str(i), 4)
                    if width == len(rows):
                        self.assertEqual(calls, fixed)
                def reply(route, data):
                    if route == "/tokenize":
                        return dict(tokens=rows[int(data["content"])])
                    self.assertEqual(route, "/completion")
                    current = data["prompt"]
                    previous = rows[calls[-1]] if calls else []
                    calls.append(current[-1]-100)
                    return response(len(current), score(previous, current), str(calls[-1]))
                client = Mock()
                client.json.side_effect = reply
                queue = bp.prefix_queue(client, items(), 2048, True, True, width, partial_prefix=True)
                self.assertEqual(next(queue)["id"], 0)
                self.assertEqual(reads, [0])
                self.assertEqual(next(queue)["id"], 1)
                self.assertEqual(calls, expected[:expected.index(1)+1])
                self.assertEqual([out["id"] for out in queue], list(range(2, 8)))
                self.assertEqual(calls, expected)
            def hits(order):
                return sum(score(rows[i], rows[j]) for i, j in itertools.pairwise(order))
            self.assertEqual(hits(tail) - hits(fixed), shared)

    def test_partial_tail_order(self):
        # Enumerate small mixed attention regimes and block boundaries.
        examples = [[1]*63, [1]*64, [1]*112, [2]*112, [1]*256, [1]*257, [1]*319]
        plans = [(0, *rest) for rest in itertools.permutations(range(1, 4))]
        def before(p):
            return set(p[:p.index(1)])
        for rows in itertools.product(examples, repeat=4):
            order = bp.prefix_tail_order(rows, bp.partial_reusable)
            fixed = bp.prefix_order(rows, bp.partial_reusable)
            def hits(p):
                return sum(score(rows[i], rows[j]) for i, j in itertools.pairwise(p))
            self.assertLessEqual(before(order), before(fixed))
            self.assertEqual(hits(order), max(hits(p) for p in plans if before(p) <= before(fixed)))
            blocks = bp.prefix_tail_order(rows)
            self.assertGreaterEqual(hits(order), sum(bp.reusable(rows[i], rows[j])
                                    for i, j in itertools.pairwise(blocks)))

    def test_queue(self):
        rows = [[1]*(n-1)+[100+i] for i, n in enumerate((63, 96, 63, 96, 96, 63, 96, 63, 63))]
        reads, calls, cache = [], [], []
        def items():
            for i in range(len(rows)):
                reads.append(i)
                yield bp.Request(i+1, i, str(i), 4)
        def reply(route, request):
            if route == "/tokenize":
                return dict(tokens=rows[int(request["content"])])
            self.assertEqual(route, "/completion")
            current = request["prompt"]
            previous = rows[calls[-1]] if calls else []
            self.assertIs(request["cache_prompt"], bool(previous))
            amount = score(previous, current)
            cache.append(amount)
            calls.append(current[-1]-100)
            return response(len(current), amount, str(calls[-1]))
        client = Mock()
        client.json.side_effect = reply
        queue = bp.prefix_queue(client, items(), 2048, True, True, 4, partial_prefix=True)
        self.assertEqual(next(queue)["id"], 0)
        self.assertEqual(reads, [0])
        self.assertEqual([next(queue)["id"] for _ in range(3)], [1, 2, 3])
        self.assertEqual(reads, [0, 1, 2, 3])
        self.assertEqual([x["response"] for x in queue], ["4", "5", "6", "7", "8"])
        self.assertEqual(calls, [0, 2, 1, 3, 4, 6, 5, 7, 8])
        self.assertEqual(cache, [0, 32, 0, 32, 32, 32, 0, 32, 32])

    def test_cli(self):
        flags = ["batch_prompts.py", "qwen3-0.6b", "--reuse-prefix", "--partial-prefix"]
        with patch.object(bp, "run", return_value=[]) as run:
            with patch.object(sys, "argv", [*flags, "--prefix-window", "16"]):
                bp.main()
            args = run.call_args.args[0]
            self.assertEqual((args.threads, args.weights, args.ctx, args.slots), (3, "mapped", 2048, 1))
            self.assertTrue(args.partial_prefix)
            self.assertEqual(run.call_args.kwargs["prefix_window"], 16)
            run.reset_mock()
            invalid = [flags[:2]+flags[3:], [*flags[:2], "--recompute-prefix", flags[-1]]]
            invalid.extend([flags[0], alias, *flags[2:]] for alias in ("granite-moe", "qwen2.5-1.5b-q5"))
            invalid.extend([*flags, k, v] for k, v in (("--threads", "4"), ("--weights", "repack"),
                           ("--ctx", "512"), ("--slots", "2"), ("--prefix-window", "65")))
            for command in invalid:
                with patch.object(sys, "argv", command), patch.object(sys, "stderr", io.StringIO()), \
                        self.assertRaises(SystemExit) as err:
                    bp.main()
                self.assertEqual(err.exception.code, 2)
            run.assert_not_called()
        with self.assertRaises(ValueError):
            list(bp.run(args, ["  "], prefix_mode="reuse"))
        with self.assertRaises(ValueError):
            list(bp.run(args, [], prefix_mode="recompute"))
        args.partial_prefix = False
        self.assertEqual(list(bp.run(args, [], prefix_mode="reuse")), [])

    def test_markers_and_counts(self):
        item = bp.Request(1, "id", "text", 4)
        client = Mock()
        model = Path(local.MODEL_FILES["qwen3-0.6b"])
        for tile in (None, 0, 32, 16.0, "16"):
            info = dict(model_path=str(model), total_slots=1, default_generation_settings=dict(n_ctx=2048))
            slot = dict(id=0, n_ctx=2048, is_processing=False, speculative=False, llmcpu_prefix_block=256)
            if tile is not None:
                slot["llmcpu_prefix_partial"] = tile
            client.json.side_effect = [info, [slot]]
            with self.assertRaises(RuntimeError):
                bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)
        slot["llmcpu_prefix_partial"] = 16
        client.json.side_effect = [info, [slot], info, [slot]]
        bp.verify_pool(client, 1, 2048, model, prefix=True, partial_prefix=True)
        with self.assertRaises(RuntimeError):
            bp.verify_pool(client, 1, 2048, model, prefix=True)
        client.reset_mock(side_effect=True)
        with self.assertRaises(ValueError):
            bp.complete_ids(client, item, 0, [], [], credit=bp.partial_reusable)
        client.json.assert_not_called()
        for cache, n in ((0, 225), (144, 81), (176, 49), (225, 0), (160, 0), (160, 66), (160.0, 65)):
            answer = response(225, cache)
            answer["timings"]["prompt_n"] = n
            client.json.return_value = answer
            with self.assertRaises(RuntimeError):
                bp.complete_ids(client, item, 0, [1]*225, [1]*225, credit=bp.partial_reusable)

    def test_launch(self):
        alias = "qwen3-0.6b"
        model = Mock()
        model.name = local.MODEL_FILES[alias]
        model.stat.return_value.st_size = 639446688
        options = dict(model=model, backend="cpu", threads=3, ctx=2048, weights="mapped",
                       independent_slots=1, one_shot=True, independent_prefix=alias, independent_partial=True)
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as proc, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')), \
                patch.dict(os.environ, {"LLMCPU_PREFIX_PARTIAL":"other", "LLMCPU_SLOT_POLICY":"exact"}, clear=True):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            proc.return_value.poll.return_value = None
            for enabled in (True, False):
                with local.running(**dict(options, independent_partial=enabled)):
                    pass
                env = proc.call_args.kwargs["env"]
                self.assertEqual(env.get("LLMCPU_PREFIX_PARTIAL"), alias if enabled else None)
                self.assertEqual(env["LLMCPU_PREFIX_BLOCKS"], "1")
                self.assertEqual(env["LLMCPU_INDEPENDENT"], "kv")
                self.assertNotIn("LLMCPU_SLOT_POLICY", env)
            proc.reset_mock()
            for change in (dict(threads=1), dict(batch_threads=4), dict(independent_partial=1),
                           dict(independent_prefix="granite-moe"), dict(independent_prefix=None),
                           dict(weights="repack"), dict(independent_slots=2), dict(ctx=512), dict(matrix_rows=16)):
                with self.assertRaises(ValueError), local.running(**dict(options, **change)):
                    pass
            model.stat.return_value.st_size -= 1
            with self.assertRaises(ValueError), local.running(**options):
                pass
            proc.assert_not_called()


if __name__ == "__main__":
    unittest.main()
