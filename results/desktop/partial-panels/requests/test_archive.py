"""Negative cases for published padding measurements. No GGUFs or native code."""
from copy import deepcopy
import json
import unittest

import archive as a


def encode(doc):
    return json.dumps(doc,separators=(",",":"),allow_nan=False).encode(),a.transcript(doc)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = a.read(a.RAW.glob("*.json"))
        cls.key = next(name for name in a.LABELS if name in cls.records and a.LABELS[name][0]=="scores")
        cls.raw,cls.log = cls.records[cls.key]
        cls.doc = json.loads(cls.raw)

    def link(self,tag,link):
        # archive.py separately runs scores.audit against the real independent report.
        a.equal((tag,link),(a.LABELS[self.key][1],self.doc["logits"]),"Changed proof link")

    def test_partial(self):
        one = {self.key:(self.raw,self.log)}
        self.assertNotIn(b"Median ratio",a.render(a.validate(one,self.link,False)))
        with self.assertRaisesRegex(ValueError,"Missing Q8"):
            a.validate(one,self.link,True)

    def test_console_and_identity(self):
        with self.assertRaisesRegex(ValueError,"Different console"):
            a.validate({self.key:(self.raw,self.log+b" ")},self.link,False)
        for path in (("files","server"),("logits","report_sha256"),("logits","checker_sha256"),
                     ("trials",1,"scores","31",0),("trials",1,"requests",0,"text_sha256")):
            doc = deepcopy(self.doc)
            part = doc
            for field in path[:-1]:
                part = part[field]
            part[path[-1]] = "b"*64
            with self.subTest(path=path), self.assertRaises(ValueError):
                a.validate({self.key:encode(doc)},self.link,False)

    def test_labels(self):
        other = next(name for name in a.LABELS if name!=self.key)
        with self.assertRaises(ValueError):
            a.validate({other:(self.raw,self.log)},self.link,False)

    def test_missing_or_different_scores(self):
        tag = a.LABELS[self.key][1]
        pilot = dict(self.doc,kind="pilot",proof_sha256="f"*64)
        del pilot["logits"]
        key = f"pad59-serve-pilot-{tag}"
        record = {key:encode(pilot)}
        with self.assertRaisesRegex(ValueError,"Missing server score"):
            a.validate(record,self.link,False)
        with self.assertRaisesRegex(ValueError,"Need exact matching"):
            a.validate(dict(record,**{self.key:(self.raw,self.log)}),self.link,False)

    def test_reused_clocks(self):
        doc = deepcopy(self.doc)
        doc["trials"][1]["requests"] = doc["trials"][0]["requests"]
        with self.assertRaisesRegex(ValueError,"Reused launch"):
            a.validate({self.key:encode(doc)},self.link,False)


if __name__=="__main__":
    unittest.main()
