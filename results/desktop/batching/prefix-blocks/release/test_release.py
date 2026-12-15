"""Check release-only protocol rules using synthetic records kept in memory."""
from copy import deepcopy
import unittest

import verify as v
from test_reuse import fixture

SYNTHETIC = "1" * 64


def make(model, kind, reference=None):
    edges = kind == "edges"
    timed = kind == "time"
    avx2 = kind == "avx2"
    doc = fixture(edges=edges, timed=timed, ref=reference)
    doc["meta"].update(model=model, model_sha256=v.audit.MODELS[model][1],
                       server_sha256=SYNTHETIC, steps=3 if edges else 8, avx2=avx2)
    for group in doc["rounds"]:
        for arm, run in group.items():
            if model == "granite-moe":
                marker = "AVX2" if avx2 else "AVX-512 VNNI"
                run["events"] = ["llmcpu Q4_K raw GEMV "+marker, "llmcpu greedy AVX2"]
            elif avx2:
                run["events"] = ["llmcpu Q8_0 GEMV AVX2-FMA", "llmcpu Q8_0 prompt AVX2-FMA",
                                 "llmcpu greedy AVX2"]
            if not edges:
                for row in run["rows"]:
                    row["tokens"].extend(range(5))
                    if not timed:
                        row["scores"].extend([row["scores"][-1]]*5)
    return doc


def pair(doc):
    return v.packed(doc), v.transcript(doc)


def label(kind, model="qwen3-0.6b"):
    return f"reuse51-{kind}_{model}"


class TestRelease(unittest.TestCase):
    def test_complete(self):
        data = {}
        for model in v.MODELS:
            for kind in ("directory", "edges", "avx2"):
                data[label(kind, model)] = pair(make(model, kind))
            h = v.checksum(data[label("directory", model)][0])
            data[label("time", model)] = pair(make(model, "time", h))
        summary = v.evaluate(data, SYNTHETIC, True)
        self.assertEqual(set(summary), set(v.MODELS))
        self.assertEqual(v.render(summary).count(b"Four timing pairs"), 2)
        for model in v.MODELS:
            case = summary[model]["directory"]
            self.assertEqual(case["totals"]["float_values"], 64*v.audit.MODELS[model][0])
            self.assertEqual(case["timings"][0]["measurements"]["all"]["wins"], 4)
            self.assertFalse(summary[model]["avx2"]["timings"])

    def test_incremental_and_transcript(self):
        obj = make(v.MODELS[0], "directory")
        raw, log = pair(obj)
        data = {label("directory"):(raw, log)}
        self.assertIn(v.MODELS[0], v.evaluate(data, SYNTHETIC))
        with self.assertRaisesRegex(ValueError, "Missing"):
            v.evaluate(data, SYNTHETIC, True)
        with self.assertRaisesRegex(ValueError, "Console"):
            v.evaluate({label("directory"):(raw, log+b"\n")}, SYNTHETIC)
        with self.assertRaises(ValueError):
            v.evaluate(data, v.SERVER)

    def test_protocol_substitution(self):
        doc = make(v.MODELS[0], "directory")
        for wrong in (label("avx2"), label("time"), label("edges"), label("directory", v.MODELS[1])):
            with self.assertRaises(ValueError):
                v.check_label(wrong, doc)
        wrong = deepcopy(doc)
        wrong["meta"]["weights"] = "repack"
        with self.assertRaises(ValueError):
            v.check_label(label("directory"), wrong)

    def test_link(self):
        raw, log = pair(make(v.MODELS[0], "directory"))
        timing = pair(make(v.MODELS[0], "time", v.checksum(raw)))
        with self.assertRaises(ValueError):
            v.evaluate({label("directory"):(raw+b"\n", log), label("time"):timing}, SYNTHETIC)

    def test_same_prefix(self):
        group = make(v.MODELS[0], "directory")["rounds"][0]
        control = group["automatic"]["rows"][1]
        control["tokens"][0] += 1
        self.assertEqual(v.prefix_changes(group), 49)
        control["scores"][0] = group["fresh"]["rows"][1]["scores"][0]
        with self.assertRaises(ValueError):
            v.prefix_changes(group)


if __name__ == "__main__":
    unittest.main()
