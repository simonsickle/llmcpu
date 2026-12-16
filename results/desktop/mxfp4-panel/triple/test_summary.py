"""Exercise archive validation and verify the recorded comparison."""
import json
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory
import unittest

import summarize as study

ROOT = Path(__file__).resolve().parent


class TestTriple(unittest.TestCase):
    def test_archive(self):
        result = study.compare(ROOT / "time", ROOT / "native")
        self.assertEqual(study.summary(result), (ROOT / "summary.md").read_text())
        self.assertEqual(study.tsv(result), (ROOT / "pairs.tsv").read_text())
        self.assertFalse(study.gate(result)[0])
        rates = {banks: [s["original_ns"]/s["triple_ns"] for p, samples, _ in result
                         if p["banks"] == banks for s in samples] for banks in (1, 512)}
        self.assertEqual([sum(v > 1 for v in a) for a in rates.values()], [45, 22])
        self.assertEqual(round(median(rates[512]), 4), 0.9870)

    def test_order_geometry_and_coverage(self):
        name, shape = next(iter(study.FILES.items()))
        rows = (ROOT / "time" / name).read_text().splitlines()
        with TemporaryDirectory() as temp:
            path = Path(temp) / name
            for i, key in [(0, "input_span"), (0, "triple_panel"), (1, "id"),
                           (2, "triple_ns"), (-1, "checked_scores")]:
                with self.subTest(field=key):
                    bad = rows.copy()
                    bad[i] = json.dumps(json.loads(bad[i]) | {key: 0})
                    path.write_text("\n".join(bad))
                    with self.assertRaises(ValueError):
                        study.report(path, shape)
            path.write_text("\n".join(rows[:1] + rows[2:]))
            with self.assertRaisesRegex(ValueError, "coverage"):
                study.report(path, shape)

    def test_traces_and_guards(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "time"
            native = Path(temp) / "native"
            shutil.copytree(ROOT / "time", folder)
            shutil.copytree(ROOT / "native", native)
            with (folder / next(iter(study.FILES))).open("a") as trace:
                trace.write("\n")
            with self.assertRaisesRegex(ValueError, "sample manifest"):
                study.compare(folder, native)
            (native / "guards/normal.log").write_text("PASS\n")
            with self.assertRaisesRegex(ValueError, "guards manifest"):
                study.guards(native)

    def test_duplicate_fields(self):
        with self.assertRaisesRegex(ValueError, "duplicate field"):
            study.parse('{"id": 1, "id": 1}')


if __name__ == "__main__":
    unittest.main()
