"""Offline checks of the descriptive chat report and its input reader."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import quality


def answers():
    texts = {
        "warm": "4",
        "advice": "Let it rest! Why? Time helps.",
        "python": "def longest_word(words):\n    return ''",
        "records": '{"LARK":486, "ALTO":1250, "BRIM":328, "PINE":961, "SAND":13, "LAKE":238}',
        "translation": "Sala 214. Inicio a las 09:30. Descanso a las 10:45.",
        "reset": "4",
    }
    return [dict(name=name, text=text, tokens=[1, 151645], stop="eos")
            for name, text in texts.items()]


class Quality(unittest.TestCase):
    def test_rotation_and_excluded_answers(self):
        rows = answers()
        initial = deepcopy(rows)
        info = quality.inspect(rows)
        self.assertEqual(initial, rows)
        self.assertEqual(set(info), {"advice", "python", "records", "translation"})
        self.assertEqual(quality.report(info), quality.report(quality.inspect(rows[2:5] + rows[1:2])))
        self.assertEqual((info["advice"]["words"], info["advice"]["endings"]), (6, 3))
        self.assertTrue(info["translation"]["numbers"])
        self.assertTrue(info["records"]["exact"])
        self.assertTrue(info["python"]["signature"])

    def test_plain_json_mapping(self):
        good = answers()[3]["text"]
        self.assertTrue(quality.exact_records(good))
        self.assertTrue(quality.exact_records(good.replace("1250", "1.25e3")))
        self.assertTrue(quality.exact_records(json.dumps(dict(reversed(list(json.loads(good).items()))))))
        for bad in ('{"LARK":0,' + good[1:], '{"L\\u0041RK":486,' + good[1:],
                    good[:-1] + ', "MORE":0}', good[:-1], "[" + good + "]", good + " " + good,
                    good.replace("PINE", "pine"), good.replace('"LAKE":238', '"LAKE":true'),
                    "~~~json\n" + good + "\n~~~", good.replace("486", "486.00000000000000001"),
                    good.replace("961", "NaN"), good.replace("961", "Infinity"),
                    good.replace("961", '"961"'), good.replace("961", "962")):
            with self.subTest(text=bad):
                self.assertFalse(quality.exact_records(bad))

    def test_python_structure_only(self):
        allowed = "def longest_word(words: list[str], /) -> str:\n    return 1 / 0"
        self.assertEqual(quality.python_shape(allowed), (True, True))
        for source in ("def wrong(seq): pass", "async def longest_word(seq): pass",
                       "def longest_word(*items): pass", "def longest_word(seq, **options): pass",
                       "def longest_word(first, second): pass", "def longest_word(*, seq): pass",
                       "raise RuntimeError()", allowed + "\n" + allowed, allowed + "\nprint(4)"):
            with self.subTest(source=source):
                self.assertEqual(quality.python_shape(source), (True, False))
        for source in ("def longest_word(", "~~~python\n" + allowed + "\n~~~", "x\x00y"):
            self.assertEqual(quality.python_shape(source), (False, False))

    def test_numeric_groups(self):
        rows = answers()
        for translation in ("214 09:30", "214 09:30 10:45 214", "214 09:30 10:45:00",
                            "214 09:30 10:45 1", "1214 09:30 10:45", "214 9:30 10:45"):
            rows[4]["text"] = translation
            with self.subTest(text=translation):
                self.assertFalse(quality.inspect(rows)["translation"]["numbers"])

    def test_limits_and_literal_text(self):
        rows = answers()
        rows[1].update(text="Why?!  Bread...", stop="limit")
        rows[2]["text"] = "~~~python\n~~~~~\n# Raw answer  \n"
        rows[3]["text"] = "missing JSON"
        info = quality.inspect(rows)
        self.assertEqual(info["advice"]["endings"], 2)
        self.assertEqual(info["advice"]["stop"], "limit")
        self.assertFalse(info["python"]["parsed"])
        self.assertFalse(info["records"]["exact"])
        self.assertEqual(info["python"]["text"], rows[2]["text"])
        report = "\n".join(quality.report(info))
        self.assertIn("~~~~~~text\n~~~python\n~~~~~\n# Raw answer\n~~~~~~", report)
        self.assertIn("missing JSON", report)
        self.assertIn("| limit |", report)

    def test_incomplete_or_ambiguous_rows(self):
        rows = answers()
        for variant in (rows[2:], rows + rows[1:2], rows + [dict(name="unknown")]):
            with self.assertRaises(ValueError):
                quality.inspect(variant)
        for change in (dict(tokens=[]), dict(stop="unknown"), dict(text=" ")):
            with self.assertRaises(ValueError):
                quality.inspect([rows[1] | change, *rows[2:5]])

    def test_reader(self):
        rows = answers()
        launch = dict(arm="x4", rows=rows)
        for phase in ("check", "avx2"):
            doc = dict(phase=phase, launches=[dict(arm="eager", rows=[]), launch])
            raw = json.dumps(doc).encode()
            for name, data in (("proof.json", raw), ("proof.json.gz", gzip.compress(raw))):
                with patch.object(Path, "read_bytes", return_value=data):
                    self.assertEqual(quality.capture(Path(name)), quality.inspect(rows))
        for phase, runs in (("time", [launch]), ("check", []), ("avx2", [launch, launch])):
            bad = json.dumps(dict(phase=phase, launches=runs)).encode()
            with patch.object(Path, "read_bytes", return_value=bad), self.assertRaises(ValueError):
                quality.capture(Path("proof.json"))


if __name__ == "__main__":
    unittest.main()
