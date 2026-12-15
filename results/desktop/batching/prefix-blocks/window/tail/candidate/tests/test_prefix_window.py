"""Bounded prompt scheduling, block reuse and visible JSONL order."""
import io
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_prompts as bp


class PrefixWindow(unittest.TestCase):
    def test_optimal_with_fixed_endpoints(self):
        # Check against all permutations of the interior, independent of
        # the pairwise rule. Include a partial block and repeated prompts.
        keys = ((), (1,), (1, 2), (1, 3), (4, 2))
        def score(rows, order):
            hits = 0
            for a, b in itertools.pairwise(order):
                for x, y in zip(rows[a], rows[b]):
                    if x != y:
                        break
                    hits += 1
            return hits
        with patch.object(bp.local, "PREFIX_BLOCK", 3):
            orders = [(0, *middle, 4) for middle in itertools.permutations(range(1, 4))]
            for rows in itertools.product(keys, repeat=5):
                prompts = [[x for k in row for x in (k, k, k)] + [9] for row in rows]
                order = bp.prefix_order(prompts)
                best = max(score(rows, seq) for seq in orders)
                self.assertIn(tuple(order), orders)
                self.assertEqual(score(rows, order), best)
                if score(rows, orders[0]) == best:
                    self.assertEqual(tuple(order), orders[0])

    def test_no_change(self):
        for n in (0, 1, 2, 3, 4, 8, 63, 64):
            self.assertEqual(bp.prefix_order([[3]*2045]*n), list(range(n)))
            self.assertEqual(bp.prefix_order([[i]*1000 for i in range(n)]), list(range(n)))

    def test_bounded_emission_and_cache(self):
        # Two interleaved documents, two full windows and a partial one.
        # Full windows keep both endpoints. Only the last partial window
        # may finish on a different row once the input has ended.
        groups = [1,2,1,2, 2,3,2,3, 3,1,3]
        tokens = [[key]*512 + [i] for i, key in enumerate(groups)]
        items = [bp.Request(i+1, "duplicate", str(i), 2) for i in range(len(groups))]
        reads, calls = [], []
        def inputs():
            for i, item in enumerate(items):
                reads.append(i)
                yield item
        def complete(client, item, slot, ids, previous):
            i = item.line - 1
            self.assertEqual(ids, tokens[i])
            self.assertEqual(previous, tokens[calls[-1]] if calls else [])
            self.assertEqual(slot, 0)
            calls.append(i)
            return i
        with patch.object(bp, "prompt_ids", side_effect=lambda c, item, *a: tokens[item.line-1]), \
             patch.object(bp, "complete_ids", side_effect=complete):
            result = bp.prefix_queue(None, inputs(), 2048, True, True, window=4)
            self.assertEqual(next(result), 0)
            self.assertEqual(reads, [0])
            self.assertEqual([next(result) for _ in range(3)], [1,2,3])
            self.assertEqual(reads, [0,1,2,3])
            self.assertEqual(next(result), 4)
            self.assertEqual(reads[-1], 4)
            self.assertEqual(list(result), list(range(5,11)))
        self.assertEqual(calls, [0,2,1,3, 4,6,5,7, 8,10,9])

    def test_cli(self):
        base = ["batch_prompts.py", "granite-moe"]
        with patch.object(bp, "run", return_value=[]) as run:
            for n in (4, 16, 64):
                with patch.object(sys, "argv", [*base, "--reuse-prefix", "--prefix-window", str(n)]):
                    bp.main()
                self.assertEqual(run.call_args.kwargs["prefix_window"], n)
            run.reset_mock()
            bad = [["--prefix-window", "4"], ["--recompute-prefix", "--prefix-window", "4"]]
            bad += [["--reuse-prefix", "--prefix-window", str(n)] for n in (-1, 0, 1, 2, 3, 65)]
            for args in bad:
                with patch.object(sys, "argv", base + args), patch.object(sys, "stderr", io.StringIO()), \
                        self.assertRaises(SystemExit) as error:
                    bp.main()
                self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
        for mode, n in ((None, 8), ("recompute", 8), ("reuse", 65), ("reuse", False), ("reuse", 3)):
            with self.assertRaises(ValueError):
                list(bp.run(None, [], prefix_mode=mode, prefix_window=n))


if __name__ == "__main__":
    unittest.main()
