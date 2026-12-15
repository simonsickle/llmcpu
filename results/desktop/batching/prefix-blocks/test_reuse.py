"""Small offline examples. No models, HTTP, subprocesses or output files."""
from hashlib import sha256
import json
import unittest

import audit
import report


def fixture(edges=False, timed=False, ref=None):
    """Independent arithmetic for synthetic token streams and controls."""
    model = "qwen3-0.6b"
    m = dict(model=model, model_sha256=audit.MODELS[model][1], server_sha256=audit.SERVER,
             workers=[0, 2, 4], weights="mapped", ubatch=256, context=2048, steps=3,
             scenario="edges" if edges else "directory", documents_sha256=audit.QUESTIONS, avx2=False)
    prompts = ([(f"edge-{i}", list(range(n))) for i, n in enumerate(audit.SIZES)] if edges else
               [(name, [3]*266 + [i+10, 1]) for i, name in enumerate(audit.NAMES)])

    def launch(arm):
        rows, trace = [], []
        products = ["llmcpu Q8_0 16-token prompt AVX-512 VNNI", "llmcpu Q8_0 GEMV AVX-512 VNNI",
                    "llmcpu greedy AVX2"]
        for i, (name, ids) in enumerate(prompts):
            n = len(ids)
            cached = 0
            if i and arm != "fresh":
                p = len(prompts[i-1][1])
                # The first two generated tokens deliberately extend the edge
                # prompt into the following one. They must never form a block.
                common = min(p+2, n) if edges else 266
                if arm == "blocks":
                    cached = 256 * (min(p-1, n-1, common)//256)
                    trace.append(f"llmcpu prefix blocks {common} {p} {n} {cached}")
                else:
                    cached = min(n-1, common)
            wall = .5 if cached else 1.
            r = dict(name=name, ids=list(ids), tokens=[n, n+1, n+2], text_sha256=f"{n:064x}",
                     prompt_n=n-cached, cache_n=cached, ttft_s=wall-.2,
                     predicted_ms=190., prompt_ms=wall*1000-210., wall_s=wall)
            if not timed:
                r["scores"] = [f"{n*10+j+int(arm=='automatic' and i>0):064x}" for j in range(3)]
            rows.append(r)
        return dict(events=products, rows=rows, setup_s=.25, wall_s=sum(r["wall_s"] for r in rows), trace=trace)
    orders = ("FB", "BF", "BF", "FB") if timed else ("FBC",)
    arms = dict(F="fresh", B="blocks", C="automatic")
    return dict(meta=m, scores=not timed, rounds=[{arms[a]: launch(arms[a]) for a in seq} for seq in orders],
                proof_sha256=ref)


def dump(d):
    return json.dumps(d, separators=(",", ":")).encode()


def paired():
    score = fixture()
    raw = dump(score)
    return score, fixture(timed=True, ref=sha256(raw).hexdigest())


class Test(unittest.TestCase):
    def test_boundaries(self):
        d = fixture(True)
        audit.verify(d)
        g = d["rounds"][0]
        self.assertEqual([r["cache_n"] for r in g["blocks"]["rows"]],
                         [0, 0, 0, 256, 256, 256, 256, 512, 512, 768, 512, 512, 256, 256])
        self.assertEqual(g["automatic"]["rows"][11]["cache_n"], 770)
        self.assertEqual(g["blocks"]["trace"][10], "llmcpu prefix blocks 770 768 771 512")
        for i, wrong in ((2, 256), (6, 512), (10, 768), (11, 768)):
            bad = fixture(True)
            block = bad["rounds"][0]["blocks"]
            r = block["rows"][i]
            r.update(cache_n=wrong, prompt_n=len(r["ids"])-wrong)
            block["trace"][i-1] = block["trace"][i-1].rsplit(" ", 1)[0] + f" {wrong}"
            with self.assertRaises(ValueError):
                audit.verify(bad)

    def test_shorter_and_generated(self):
        prior = {"ids": [7]*510, "tokens": [8, 9, 10]}
        ids = [7]*510 + [8, 9, 10, 11]
        self.assertEqual(audit.reuse(prior, ids, "automatic"), (512, None))
        self.assertEqual(audit.reuse(prior, ids, "blocks"), (256, "llmcpu prefix blocks 512 510 514 256"))
        self.assertEqual(audit.reuse(prior, [7]*256, "blocks")[0], 0)
        self.assertEqual(audit.reuse(prior, [7]*257, "blocks")[0], 256)
        self.assertEqual(audit.reuse(prior, [7]*255+[8]*110, "blocks")[0], 0)
        self.assertEqual(audit.reuse(prior, [7]*256+[8]*110, "blocks")[0], 256)

    def test_settings(self):
        for name, bad in dict(steps=True, context=2048., workers=[False, 2, 4], avx2=0, scenario="other",
                              server_sha256="a"*64, model_sha256="c"*64, documents_sha256="d"*64,
                              weights="auto", ubatch=512, alias="alias").items():
            d = fixture()
            d["meta"][name] = bad
            with self.assertRaises(ValueError, msg=name):
                audit.verify(d)
        d = fixture()
        d["meta"]["server_sha256"] = "1"*64
        audit.verify(d, server="1"*64)

    def test_schema(self):
        for raw in (b'{"a":1,"a":2}', b'{"x":{"b":1,"b":1}}', b'{"y":NaN}', b'{"q":Infinity}'):
            with self.assertRaises(ValueError):
                audit.decode(raw)
        for k, v in dict(name="Wrong", tokens=[1, 2, False], ids=[0, 151936], scores=[""]*3,
                         text_sha256="A"*64, prompt_n=0, cache_n=268, prompt_ms=450, predicted_ms=300,
                         wall_s=.1, ttft_s=.8, invalid=None).items():
            d = fixture()
            d["rounds"][0]["blocks"]["rows"][1][k] = v
            with self.assertRaises(ValueError, msg=k):
                audit.verify(d)

    def test_controls_and_causality(self):
        for edit in (
            lambda g: g["fresh"]["rows"][1]["scores"].reverse(),
            lambda g: g["blocks"]["rows"][1]["tokens"].reverse(),
            lambda g: g["blocks"]["rows"][1].update(text_sha256="f"*64),
            lambda g: g["automatic"]["rows"][1]["ids"].reverse(),
            lambda g: g["automatic"]["rows"][0]["scores"].reverse(),
            lambda g: g["automatic"]["rows"][1].update(prompt_n=3, cache_n=265),
            lambda g: g["blocks"]["trace"].pop(),
            lambda g: g["blocks"]["trace"].__setitem__(0, "llmcpu prefix blocks 267 268 268 256"),
            lambda g: g["fresh"].update(wall_s=7.5),
            lambda g: g["fresh"].update(events=["llmcpu VNNI encoding AVX-512VL", "llmcpu greedy AVX2"]),
            lambda g: g["fresh"]["events"].pop(),
            lambda g: g["automatic"]["events"].append("llmcpu greedy AVX2"),
            lambda g: g.update(fresh=g.pop("fresh")),
            lambda g: g.pop("automatic"),
        ):
            d = fixture()
            edit(d["rounds"][0])
            with self.assertRaises(ValueError):
                audit.verify(d)
        d = fixture()
        r = d["rounds"][0]["automatic"]["rows"][1]
        r.update(text_sha256="e"*64)
        r["tokens"].reverse()
        audit.verify(d)

    def test_other_products(self):
        for event, weight, avx2 in (("Q4_K raw GEMV AVX2", "mapped", True),
                                    ("Q4_K raw GEMV AVX-512 VNNI", "mapped", False),
                                    ("Q4_K AVX2-FMA", "repack", True),
                                    ("Q4_K GEMV AVX-512 VNNI", "repack", False)):
            m = dict(avx2=avx2, model="granite-moe", weights=weight)
            audit.products(["llmcpu "+event, "llmcpu greedy AVX2"], m)
        m = dict(avx2=True, model="qwen3-0.6b", weights="mapped")
        events = ["llmcpu Q8_0 GEMV AVX2-FMA", "llmcpu Q8_0 prompt AVX2-FMA", "llmcpu greedy AVX2"]
        audit.products(events, m)
        with self.assertRaises(ValueError):
            audit.products(sorted(events + ["llmcpu Q8_0 rows AVX-512 VNNI"]), m)

    def test_references(self):
        d, t = paired()
        raw, timed = dump(d), dump(t)
        for files in ([timed], [raw, raw], [raw+b"\n", timed]):
            with self.assertRaises(ValueError):
                audit.from_bytes(files)
        records = audit.from_bytes([timed, raw])
        result = report.summarize(records)
        view = report.render(result)
        study, = result["studies"]
        total = study["totals"]
        self.assertEqual(total["reused"], 7*256)
        self.assertEqual(total["changed_automatic_scores"], 21)
        self.assertEqual(total["changed_automatic_first_scores"], 7)
        self.assertEqual(total["changed_automatic_ids"], 0)
        m = study["timings"][0]["measurements"]
        self.assertAlmostEqual(m["all"]["median"], 8/4.5)
        self.assertEqual(m["repeated"]["median"], 2.)
        self.assertEqual(m["repeated"]["four_launch_wins"], 2)
        self.assertEqual(m["first"]["wins"], 0)
        self.assertEqual(m["generation"]["wins"], 0)
        self.assertIn("1.778× (4/4)", view)
        self.assertNotIn("Sequence wall", report.render(report.summarize(audit.from_bytes([raw]))))
        self.assertEqual(view, report.render(report.summarize(audit.from_bytes([raw, timed]))))

    def test_timing_failures(self):
        for edit in (
            lambda t: t["rounds"].reverse() or t["rounds"].pop(),
            lambda t: t["rounds"][1].update(blocks=t["rounds"][1].pop("blocks")),
            lambda t: t["rounds"][0]["fresh"]["rows"][0].update(scores=["a"*64]*3),
            lambda t: t["rounds"][2]["blocks"]["rows"][0]["tokens"].reverse(),
            lambda t: t["rounds"][3]["blocks"]["rows"][0].update(text_sha256="b"*64),
            lambda t: t["meta"].update(weights="repack"),
        ):
            d, t = paired()
            edit(t)
            with self.assertRaises(ValueError):
                audit.verify(t, proof=d, proof_sha=t["proof_sha256"])


if __name__ == "__main__":
    unittest.main()
