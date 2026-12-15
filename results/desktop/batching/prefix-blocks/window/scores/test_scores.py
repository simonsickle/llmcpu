"""Synthetic trace and exhaustive small-window checks. No HTTP, GGUF or native calls."""
from contextlib import contextmanager
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
import os
import unittest

import run
import proof as p


def enumerate_best(prompts):
    """Independent brute-force control. No call to the planner or prefix theorem."""
    def edge(left, right):
        shared = 0
        for a,b in zip(left[:-1], right[:-1]):
            if a != b:
                break
            shared += 1
        return shared // 256 * 256
    cost = [[edge(a,b) for b in prompts] for a in prompts]
    return max(sum(cost[i][j] for i,j in p.pairwise([0, *middle, len(prompts)-1]))
               for middle in permutations(range(1,len(prompts)-1)))


def inputs():
    return [[i%3]*256 + [100+i, 99] for i in range(8)]


def sample():
    meta = p.metadata("qwen3-0.6b", p.SERVER, p.CLIENT)
    doc = dict(meta=meta, runs={})
    prompts = inputs()
    for arm in p.ARMS:
        order = [0,3,6,2,5,1,4,7] if arm == "window" else list(range(8))
        rows, trace = [], []
        for rank,i in enumerate(order):
            n = len(prompts[i])
            reuse = int(bool(rank) and i%3 == order[rank-1]%3)*256
            if rank and arm != "fresh":
                trace.append(f"llmcpu prefix blocks {reuse} 258 258 {reuse}")
            tokens = list(range(i*8, i*8+8))
            hashes = [f"{x:064x}" for x in tokens]
            text = f"answer {i}"
            rows.append(dict(name=p.documents()[i][0], original=i, ids=prompts[i].copy(), tokens=tokens,
                             text=text, text_sha256=p.checksum(text.encode()), scores=hashes,
                             prompt_n=n-reuse, cache_n=reuse))
            for j in range(8):
                trace.extend([f"llmcpu slots view 0 1 0 {257+j} 0 1 0" if j else
                              f"llmcpu slots view 0 {258-reuse} 0 {reuse} 1 1 {258-reuse}",
                              f"llmcpu slots scores 0 {257+j} {int(j==0)} 151936 {hashes[j]}",
                              f"llmcpu delivered {tokens[j]}"])
        markers = ["llmcpu Q8_0 16-token prompt AVX-512 VNNI", "llmcpu Q8_0 GEMV AVX-512 VNNI",
                   "llmcpu greedy AVX2"]
        doc["runs"][arm] = dict(order=order, rows=rows, trace=trace, events=markers)
    return doc


class TestProof(unittest.TestCase):
    def test_formula(self):
        cases = [inputs(),
                 [[3]*n for n in (255, 256, 257, 511, 512, 513, 514)],
                 [[i]*256+[3] for i in (0, 1, 0, 1, 0)],
                 [[1]*512+[i] for i in (0, 1, 2, 3, 0)],
                 [[1]*256 + [i]*256 + [1] for i in (2, 3, 4, 2, 3, 2)]]
        for ids in cases:
            bound = p.bounds(ids, list(range(len(ids))))
            self.assertEqual(bound["maximum"], enumerate_best(ids))
        self.assertEqual(p.bounds(cases[2], [0,2,1,3,4])["maximum"], 512)

    def test_ownership(self):
        record = sample()
        metrics = p.validate(record)
        self.assertEqual(metrics["optimum"], 1280)
        self.assertEqual(metrics["fp32_per_arm"], 9723904)
        for change in ("trace", "owner", "credit", "token", "prompt", "hash", "text", "cpu", "end"):
            doc = deepcopy(record)
            arm = doc["runs"]["window"]
            row = arm["rows"][1]
            if change == "trace":
                arm["trace"][2] = "llmcpu delivered 12"
            if change == "owner":
                row["original"] = 5
            if change == "credit":
                row.update(prompt_n=258, cache_n=0)
            if change == "token":
                row["tokens"][-1] += 1
            if change == "prompt":
                row["ids"][-1] += 1
            if change == "hash":
                row["scores"][-1] = "e"*64
            if change == "text":
                row.update(text="x", text_sha256=p.checksum(b"x"))
            if change == "cpu":
                arm["events"].pop()
            if change == "end":
                arm["order"].reverse()
            with self.assertRaises(ValueError, msg=change):
                p.validate(doc)

    def test_suboptimal_order(self):
        doc = sample()
        doc["runs"]["window"] = deepcopy(doc["runs"]["blocks"])
        with self.assertRaisesRegex(ValueError, "upper bound"):
            p.validate(doc)


@unittest.skipUnless("WINDOW_TEST_REPO" in os.environ, "Set WINDOW_TEST_REPO to check the client")
class TestClient(unittest.TestCase):
    def test_actual_request_code(self):
        driver, batch, local, _ = run.load_driver(Path(os.environ["WINDOW_TEST_REPO"]).resolve())
        clock = iter(range(10000))
        driver.perf_counter = lambda:next(clock)
        docs = p.documents()
        ids = {text:seq for (_,text),seq in zip(docs, inputs())}
        golden = sample()
        args = SimpleNamespace(binary=Path("server"), steps=8, alias="qwen3-0.6b", scores=True)
        for arm in p.ARMS:
            expected = golden["runs"][arm]
            all_rows = iter(expected["rows"])

            class Client:
                binary, weights, checkpoints_disabled, ubatch_size = args.binary, "mapped", True, 256
                evidence = expected["events"] + expected["trace"]

                def json(self, path, data=None):
                    if path == "/props":
                        return dict(model_path="model", total_slots=1, default_generation_settings=dict(n_ctx=2048))
                    if path == "/slots":
                        return [dict(id=0, n_ctx=2048, is_processing=False, speculative=False,
                                     llmcpu_prefix_block=256 if arm != "fresh" else None)]
                    if path == "/tokenize":
                        return dict(tokens=ids[data["content"]])
                    raise AssertionError(path)

            @contextmanager
            def running(*a, **kw):
                yield Client()

            def events(client, path, payload):
                row = next(all_rows)
                self.assertEqual(path, "/completion")
                self.assertEqual(payload["prompt"], row["ids"])
                self.assertEqual(payload["cache_prompt"], arm != "fresh" and row["original"] != 0)
                for j,token in enumerate(row["tokens"]):
                    yield next(clock), dict(index=0, id_slot=0, stop=j==7, tokens=[token], truncated=False,
                        content=row["text"] if j==0 else "", stop_type="limit",
                        timings=dict(cache_n=row["cache_n"], prompt_n=row["prompt_n"], predicted_n=8,
                                     prompt_ms=1, predicted_ms=1),
                        generation_settings=dict(n_predict=8,temperature=0,ignore_eos=True,backend_sampling=False))

            api = SimpleNamespace(events=events, running=running, runtime=None)
            driver.local = api
            result = run.launch(args, arm, Path("model"), driver, batch, api)
            self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
