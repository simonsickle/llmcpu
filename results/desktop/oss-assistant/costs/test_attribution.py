"""Offline replay and negative controls for the assistant time decomposition."""
from copy import deepcopy
import unittest

import attribution as a


class Attribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = a.evidence()
        cls.records = dict(a.pairs(cls.data))

    def test_archive(self):
        self.assertEqual(a.render(self.data), (a.HERE/"README.md").read_text(encoding="utf-8"))
        rows, counts = a.summary(self.data)
        self.assertEqual([counts[k] for k in a.REASONS], [400,2,192,6])
        self.assertEqual(counts["none_draft"], 2571004)
        self.assertEqual(counts["margin_draft"], 2551911)
        self.assertEqual(counts["draft"], 3425020)
        self.assertEqual([rows[i,"parity"]["hit"]+rows[i,"parity"]["miss"] for i in (1,2)], [0,0])
        self.assertEqual(counts["whole"], counts["decode"]+counts["first"])

    def test_rejected_column(self):
        args = deepcopy(self.records[1,"merge"])
        miss = next(g for g in args[1]["groups"] if g["guess"] and not g["accept"])
        miss["rows"][1][0] += 1
        with self.assertRaisesRegex(ValueError, "scored history"):
            a.measure(*args)

    def test_direct_history(self):
        args = deepcopy(self.records[1,"bread"])
        args[0]["groups"][3]["rows"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "Direct step"):
            a.measure(*args)

    def test_changed_margin_or_acceptance(self):
        for change in ("margin", "acceptance"):
            args = deepcopy(self.records[1,"bread"])
            pos = 0
            for call in args[1]["groups"]:
                if call["accept"]:
                    if change=="margin":
                        args[3]["steps"][pos]["roll"][0]["gap"] = 0
                    else:
                        call["accept"] = 0
                    break
                pos += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                a.measure(*args)

    def test_invalid_clock_and_warmup(self):
        for change in ("clock", "pass"):
            args = deepcopy(self.records[2,"parity"])
            if change=="clock":
                args[1]["groups"][3]["target_us"] = 0
            else:
                args[0]["pass"] = 0
            with self.subTest(change=change), self.assertRaises(ValueError):
                a.measure(*args)


if __name__ == "__main__":
    unittest.main()
