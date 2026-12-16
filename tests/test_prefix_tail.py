"""Exact cache credit and delivery order after a partial prefix window."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_prompts as bp


def ids(row):
    return [k for k in row for _ in range(256)] + [99]


def objective(rows, order):
    # Count common block keys independently of the token comparison.
    hits = completed = 0
    delivery = [0] * len(rows)
    for rank, i in enumerate(order):
        if rank:
            for x, y in zip(rows[i], rows[order[rank-1]]):
                if x != y:
                    break
                hits += 1
        delivery[i] = rank + 1
    for i, value in enumerate(delivery):
        completed = delivery[i] = max(completed, value)
    return -hits, delivery, list(order)


def protected_optimum(rows, plans):
    # A row is always needed before answer one only if every globally
    # optimal fixed-endpoint plan requires it. Compute the intersection
    # from permutations, with no planner calls or prefix shortcuts.
    fixed = [order for order in plans if order[-1] == len(rows)-1]
    best = min(objective(rows, order)[0] for order in fixed)
    allowed = set.intersection(*(set(order[:order.index(1)]) for order in fixed
                                 if objective(rows, order)[0] == best))
    return min(objective(rows, order) for order in plans if set(order[:order.index(1)]) <= allowed)


class PrefixTail(unittest.TestCase):
    def test_exhaustive(self):
        # The comparator prioritizes hit count, then the first differing
        # output's delivery rank, then the original input ordinals.
        keys = [(), (1,), (1, 2), (1, 3), (4, 2)]
        encoded = {k: ids(k) for k in keys}
        plans = [(0, *rest) for rest in itertools.permutations(range(1, 4))]
        for rows in itertools.product(keys, repeat=4):
            optimum = protected_optimum(rows, plans)
            got = bp.prefix_tail_order([encoded[k] for k in rows])
            self.assertEqual(objective(rows, got), optimum)

    def test_nested_and_repeated(self):
        for rows in (((1, 2), (), (1,), (1, 3), (), (1, 2)),
                     ((1, 2), (3,), (1, 2, 3), (3, 2), (1,), (1, 2, 3), (3, 1)),
                     ((1,), (1, 2), (1, 3), (1, 2), (1, 3), (1,))):
            plans = [(0, *middle) for middle in itertools.permutations(range(1, len(rows)))]
            got = bp.prefix_tail_order(list(map(ids, rows)))
            self.assertEqual(objective(rows, got), protected_optimum(rows, plans))
            old = bp.prefix_order(list(map(ids, rows)))
            self.assertLessEqual(set(got[:got.index(1)]), set(old[:old.index(1)]))
            self.assertLessEqual(objective(rows, got), objective(rows, old))

    def test_boundaries(self):
        for n in (0, 1, 2, 3, 4, 8, 63, 64):
            for prompts in ([[1]*2045]*n, [[i]*1030 for i in range(n)]):
                self.assertEqual(bp.prefix_tail_order(prompts), list(range(n)))
        for n in (255, 256, 257, 511, 512, 513):
            # The last prompt token is always outside the reusable prefix.
            prompts = [[1]*n, [2]*n, [1]*(n+1)]
            self.assertEqual(bp.prefix_tail_order(prompts), [0,1,2])
            self.assertEqual(bp.reusable(prompts[0], prompts[2]), ((n-1)//256)*256)

    def test_earlier_output_tradeoff(self):
        rows = [(1,), (2,), (1,)]
        self.assertEqual(bp.prefix_order(list(map(ids, rows))), [0,1,2])
        # The unconstrained plan [0,2,1] would delay row one.
        self.assertEqual(bp.prefix_tail_order(list(map(ids, rows))), [0,1,2])
        rows = [(1,2), (1,3), (4,), (1,2), (1,3), (4,), (1,2), (1,3)]
        prompts = list(map(ids, rows))
        self.assertEqual(bp.prefix_order(prompts), [0,3,6,2,5,1,4,7])
        self.assertEqual(bp.prefix_tail_order(prompts), [0,3,6,1,4,7,2,5])

    def test_no_peek_and_ordered_delivery(self):
        sizes = (8, 9, 16, 4)
        groups = [1,2,3,1,2,3,1,2]
        for width in sizes:
            count = len(groups)
            reads = eof = emitted = 0
            calls = []
            prompts = [[k]*512+[i] for i,k in enumerate(groups)]
            class Inputs:
                def __iter__(self):
                    return self
                def __next__(self):
                    nonlocal reads, eof
                    if reads == count:
                        if eof or (count % width == 0 and emitted != count):
                            raise AssertionError("Unnecessary read at EOF")
                        eof += 1
                        raise StopIteration
                    if reads >= (emitted//width+1)*width or (reads % width == 1 and emitted <= reads-1):
                        raise AssertionError("Read before immediate output or past a full window")
                    reads += 1
                    return bp.Request(reads, "duplicate", str(reads-1), 1)
            def complete(client, item, slot, tokens, previous):
                i = item.line-1
                self.assertEqual(previous, prompts[calls[-1]] if calls else [])
                self.assertEqual(tokens, prompts[i])
                calls.append(i)
                return i
            old_prompt, old_complete = bp.prompt_ids, bp.complete_ids
            try:
                bp.prompt_ids = lambda client,item,*rest: prompts[item.line-1]
                bp.complete_ids = complete
                answers = bp.prefix_queue(None, Inputs(), 2048, True, True, width)
                for ordinal, result in enumerate(answers):
                    self.assertEqual(ordinal, result)
                    if ordinal % width == 0:
                        self.assertEqual(reads, ordinal+1)
                    emitted += 1
            finally:
                bp.prompt_ids, bp.complete_ids = old_prompt, old_complete
            self.assertEqual((reads, emitted, eof), (count, count, 1))
            if width in (9,16):
                self.assertEqual(calls, [0,3,6,1,4,7,2,5])
            else:
                chunks = [prompts[i:i+width] for i in range(0,count,width)]
                fixed = [i*width+j for i,chunk in enumerate(chunks) for j in bp.prefix_order(chunk)]
                self.assertEqual(calls, fixed)


if __name__ == "__main__":
    unittest.main()
