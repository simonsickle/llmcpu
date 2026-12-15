"""Exercise the independent Granite report checker without a model or server."""
from copy import deepcopy
import unittest

import check


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = check.read(check.RAW.glob("*.json"))
        cls.docs = check.validate(cls.records)
        cls.key = next(iter(cls.docs))
        cls.example = cls.docs[cls.key]

    def test_one_record(self):
        one = {self.key:self.records[self.key]}
        self.assertIn(self.key,check.validate(one))
        with self.assertRaises(ValueError):
            check.validate(one,complete=True)
        raw,log = one[self.key]
        for replacement in ((raw,log+b" "), (b'{"model":"x",'+raw[1:],log)):
            with self.assertRaises(ValueError):
                check.validate({self.key:replacement})

    def test_malformed(self):
        row = ("rounds",0,"rows")
        changes = [(("threads",),9), (("steps",),13), (("binary_sha256",),"a"*64),
                   (("model_sha256",),"b"*64), (("available_cpus",),[0,4]),
                   (row+("markers",),[]), (row+("batch","threads"),1),
                   (row+("requests","32","input_sha256"),"c"*64),
                   (row+("requests","509","output_sha256"),"d"*64),
                   (row+("requests","reset","text_sha256"),"e"*64),
                   (row+("requests","128","wall_s"),0.),
                   (("stats","wins"),99), (("stats","first","usual","wall"),-1),
                   (("stats","qualified"),not self.example["stats"]["qualified"])]
        for path,value in changes:
            doc = deepcopy(self.example)
            dst = doc
            for k in path[:-1]:
                dst = dst[k]
            dst[path[-1]] = value
            with self.subTest(field=path), self.assertRaises(ValueError):
                check.verify(self.key,doc,dict(check.PROMPTS))

    def test_order(self):
        for nesting in ((),("rows","requests")):
            doc = deepcopy(self.example)
            part = doc["rounds"][0]
            for k in nesting:
                part = part[k]
            first = next(iter(part))
            part[first] = part.pop(first)
            with self.assertRaises(ValueError):
                check.verify(self.key,doc,dict(check.PROMPTS))

    def test_repeated_launch(self):
        doc = deepcopy(self.example)
        trial = doc["rounds"][0]
        trial["rows"]["requests"] = trial["usual"]["requests"]
        with self.assertRaisesRegex(ValueError,"Reused launch"):
            check.verify(self.key,doc,dict(check.PROMPTS))

    def test_balanced_selection(self):
        # Exercise the positive branch even when no measured configuration wins.
        rounds = []
        for i in range(6):
            pair = deepcopy(self.example["rounds"][0])
            for arm,scale in (("usual",1.),("rows",.8)):
                for row in pair[arm]["requests"].values():
                    row.update(wall_s=scale,ttft_s=.2*scale)
                    row["timings"].update(prompt_ms=180*scale,predicted_ms=790*scale)
            rounds.append(dict(reversed(pair.items())) if i%2 else pair)
        stats = check.decision(rounds)
        self.assertTrue(stats["qualified"])
        self.assertAlmostEqual(stats["paired_median"]["wall"],1.25)
        self.assertFalse(check.decision(rounds[:1])["qualified"])
        for trial in rounds[1:4:2]:
            for row in trial["rows"]["requests"].values():
                row["wall_s"] = 1.01
        stats = check.decision(rounds)
        self.assertEqual(stats["wins"],4)
        self.assertFalse(stats["qualified"])
        self.assertIn("both launch orders",stats["reasons"][0])


if __name__ == "__main__":
    unittest.main()
