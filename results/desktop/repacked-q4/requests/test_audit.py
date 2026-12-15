"""Synthetic offline controls. No sockets, files, models or child processes."""
import json
import unittest

import audit as a
import publish


def example(kind="paired", rounds=4, model="qwen2.5-1.5b"):
    cfg = a.settings(model, kind, rounds)
    files = dict(server_sha256="1"*64, server_bytes=1000, scripts={p:"2"*64 for p in a.SCRIPTS})
    trials = []
    for i, arm, cases in a.plan(kind, rounds):
        kernels = a.COMMON | (a.MAPPED if kind == "mapped-guard" else a.PACKED)
        if arm == "dual" and kind != "mapped-guard":
            kernels.add(a.WIDE)
        requests = []
        for j, case in enumerate(cases):
            n, steps = a.CASES[case]
            ids = list(range(n, n+steps))
            interval = 20 if arm == "prior" else 10
            ms = interval*(steps-1)
            gaps = [interval]*(steps-1)
            gaps[:2] = [0, 2*interval]   # coalesced tokens
            requests.append(dict(case=case, prompt_ids=list(range(n)), prompt_sha256="3"*64,
                                 stream_ids=ids, text_sha256="4"*64, delivered_sha256=a.digest(ids),
                                 cache_n=0, prompt_n=n, predicted_n=steps, draft_n=0, draft_n_accepted=0,
                                 prompt_ms=40, predicted_ms=ms, predicted_tps=1000/interval, gaps_ms=gaps,
                                 start_ms=200+j*2000, ttft_ms=50, wall_ms=ms+55))
        trials.append(dict(round=i, arm=arm, kernels=sorted(kernels), setup_ms=190, requests=requests))
    return dict(settings=cfg, binaries=files, trials=trials, summary=a.summary(trials) if kind=="paired" else {})


class TestAudit(unittest.TestCase):
    def test_publication(self):
        paired = [example(model=m) for m in a.MODELS]
        guards = [example("mapped-guard", 1, model=m) for m in a.MODELS]
        text = publish.render(*publish.check(paired + guards))
        self.assertIn("2,560 delivered token IDs", text)
        self.assertIn("64 uncached requests", text)
        self.assertIn("requests-qwen3-4b.json", text)
        self.assertIn("mapped-qwen2.5-1.5b.json", text)
        with self.assertRaises(ValueError):
            publish.check(paired[:1])
        with self.assertRaises(ValueError):
            publish.check(paired + paired)
        guards[0]["binaries"]["server_sha256"] = "f"*64
        with self.assertRaises(ValueError):
            publish.check(paired + guards)

    def test_pairing(self):
        for count in (4, 8):
            report = example(rounds=count)
            a.verify(json.loads(json.dumps(report)), "1"*64)
            s = report["summary"]
            self.assertEqual(s[a.A]["predicted_ms"]["paired"], 2)
            self.assertEqual(s[a.COLD]["launch_ttft_ms"]["prior"], 250)
            self.assertEqual(s[a.B]["itl_max_ms"]["dual"], 20)
            self.assertEqual(s[a.A]["itl_p95_ms"]["prior"], 20)
            self.assertEqual(s[a.C]["after_first_ms"]["prior"], 625)
            self.assertEqual(s[a.C]["wall_ms"]["wins"], count)
            order = [0 if row["arm"] == "prior" else 1 for row in report["trials"]]
            self.assertEqual(order, [0,1,1,0,1,0,0,1]*(count//4))

    def test_mapped(self):
        report = example("mapped-guard", 1, "qwen3-4b")
        a.verify(report)
        report["trials"][1]["kernels"] = sorted(a.MAPPED | a.COMMON | {a.WIDE})
        with self.assertRaises(ValueError):
            a.verify(report)

    def test_mapped_fifteen(self):
        raw = {"llmcpu Q4_K raw GEMV AVX-512 VNNI", "llmcpu Q4_K_raw AVX-VNNI"}
        tiled = "llmcpu Q4_K tiled AVX-512 VNNI 128x256 fma tail 2"
        rows = "llmcpu Q4_K rows AVX-512 VNNI"
        for arm in a.ARMS:
            a.check_products(sorted(a.COMMON | raw | {tiled}), True, arm)
            for wrong in (raw, raw | {rows}, raw | {tiled, a.WIDE}, raw | {tiled, a.BASE}, {tiled}):
                with self.subTest(arm=arm, markers=wrong), self.assertRaises(ValueError):
                    a.check_products(sorted(a.COMMON | wrong), True, arm)
            for wrong in (rows, tiled, *raw):
                packed = a.COMMON | a.PACKED | ({a.WIDE} if arm == "dual" else set())
                with self.subTest(arm=arm, marker=wrong), self.assertRaises(ValueError):
                    a.check_products(sorted(packed | {wrong}), False, arm)

    def test_reject_corruption(self):
        def rejects(mutator):
            data = example("smoke", 1)
            mutator(data)
            with self.assertRaises(ValueError):
                a.verify(data)
        rejects(lambda d:d["trials"].pop())
        rejects(lambda d:d["trials"].reverse())
        rejects(lambda d:d["trials"][0]["requests"].reverse())
        rejects(lambda d:d["trials"][1]["kernels"].remove(a.WIDE))
        rejects(lambda d:d["trials"][0]["kernels"].remove(a.BASE))
        rejects(lambda d:d["trials"][0]["kernels"].append(a.BASE))
        rejects(lambda d:d["trials"][0]["kernels"].remove("llmcpu greedy AVX2"))
        rejects(lambda d:d["settings"].update(gguf_sha256="6"*64))
        rejects(lambda d:d["settings"].update(rounds=4))
        rejects(lambda d:d["binaries"].update(server_sha256="bad"))
        for field, value in (("cache_n",1), ("draft_n",1), ("draft_n_accepted",1), ("prompt_n",128),
                             ("predicted_n",64), ("predicted_tps",99), ("delivered_sha256","0"*64),
                             ("gaps_ms",[-2]*31), ("ttft_ms",float("nan")), ("wall_ms",120),
                             ("start_ms",10), ("prompt_sha256","0"*64), ("text_sha256","0"*64)):
            with self.subTest(field=field):
                rejects(lambda d:d["trials"][1]["requests"][0].update({field:value}))

    def test_common_prefix(self):
        report = example("smoke", 1)
        for launch in report["trials"]:
            longer = next(s for s in launch["requests"] if s["case"] == a.B)
            longer["stream_ids"][0] += 1
            longer["delivered_sha256"] = a.digest(longer["stream_ids"])
        with self.assertRaises(ValueError):
            a.verify(report)

    def test_summary_and_pin(self):
        data = example()
        with self.assertRaises(ValueError):
            a.verify(data, "3"*64)
        data["summary"][a.COLD]["launch_wall_ms"]["wins"] = 100
        with self.assertRaises(ValueError):
            a.verify(data)
        with self.assertRaises(ValueError):
            a.unique([("elapsed", 1), ("elapsed", 2)])


if __name__ == "__main__":
    unittest.main()
