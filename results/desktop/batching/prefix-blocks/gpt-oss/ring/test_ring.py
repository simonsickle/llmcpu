"""Check real token pieces, cuts, score drift and rejection of malformed evidence offline."""
from copy import deepcopy
import unittest
import ring as r


class Ring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = r.a.parse((r.HERE / "raw/oss-ring57-768.json").read_bytes())

    def test_layouts(self):
        table = self.doc["tokenization"]
        class Captured:
            def json(self, route, body):
                return dict(tokens=next(groups))
        for b in (256, 512, 768, 1024):
            for tails in ([], [255, 256], [257, 255], [385, 386]):
                groups = iter(table)
                _, actual = r.make_inputs(Captured(), r.a.FIXTURE, b, tails)
                expected = r.inputs(table, r.a.FIXTURE, b, tails)
                self.assertEqual(actual, expected)
                self.assertEqual([len(p) - b + 3 for p in actual[:2]], tails or [10, 9])
                self.assertEqual(len({p[b] for p in actual}), 3)

    def test_drift(self):
        doc = deepcopy(self.doc)
        events = doc["launches"][0]["events"]
        i = next(i for i, s in enumerate(events) if s.startswith("llmcpu slots scores "))
        events[i] = events[i].rsplit(" ", 1)[0] + " " + "a"*64
        result = r.evaluate(doc, r.a.FIXTURE)
        self.assertFalse(result["passed"])
        self.assertEqual(result["differences"][0]["same_history"], [0])

    def test_settings(self):
        prompts = [row["payload"]["prompt"] for row in self.doc["launches"][0]["rows"]]
        for field in ("flags", "setup", "events", "rows"):
            launch = deepcopy(self.doc["launches"][0])
            if field == "setup":
                launch[field] = [s for s in launch[field] if "cells," not in s]
            elif field == "events":
                launch[field].remove("llmcpu delivered 25")
            else:
                launch[field].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                r.records(launch, prompts, self.doc["tokenization"], "reuse")


if __name__ == "__main__":
    unittest.main()
