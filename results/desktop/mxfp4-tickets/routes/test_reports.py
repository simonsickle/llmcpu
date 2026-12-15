"""Reject cross-run substitutions even when individual rows or masks are well formed."""
from copy import deepcopy
import unittest

import audit
import verify


def documents():
    a, public = audit.source(32)
    a["cpus"] = [0,2,4]
    common = [audit.MAPPED,"llmcpu replay 32 32"]
    score = {"rows":public, "scores_sha256":"a"*64}
    a["runs"] = {"upstream":dict(score,binary_sha256="b"*64,markers=common+[audit.UPSTREAM]),
                 "observed":dict(score,binary_sha256="c"*64,markers=common+[audit.Q8,audit.RAW])}
    a["masks"] = [["80000007"]*24 for _ in range(32)]
    a["order"] = ["gu"*12]*33
    a["prefill"] = [[32]*4+[0]*28 for _ in range(23)]+[[1]*4+[0]*28]
    a["hint_sha256"] = audit.digest_events(a["prefill"],a["masks"],a["order"])
    a["hints"] = 33*72
    a["overlap"] = audit.overlaps(a["masks"])
    digest = audit.sha(audit.canonical(a).encode())
    b = verify.base(a,digest)
    b.update(observed=deepcopy(a["runs"]["observed"]),swa_tokens=128,
             hints=17*72,order=["ug"*12]*17)
    b["observed"]["binary_sha256"] = "d"*64
    b["hint_sha256"] = verify.reconstruct(a,b["order"])
    return a,digest,b


class TestReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a,cls.digest,cls.b = documents()

    def test_ok(self):
        hist = audit.validate(self.a)
        self.assertEqual(hist,[0,0,0,0,384])
        self.assertEqual(verify.validate(self.a,self.digest,self.b),hist)

    def test_single(self):
        for key, value in (("history_sha256","e"*64),("cpus",[0,2,2]),("hints",32*72),
                           ("model_sha256","a"*64),("overlap",{})):
            with self.assertRaises(ValueError):
                audit.validate(dict(self.a,**{key:value}))
        bad = deepcopy(self.a)
        bad["runs"]["upstream"]["rows"] = [[0,"e"*64]]*32
        with self.assertRaises(ValueError):
            audit.validate(bad)

    def test_grouped(self):
        for key, value in (("single_sha256","f"*64),("hints",16*72),("steps",64),
                           ("hint_sha256",self.a["hint_sha256"]),("swa_tokens",0),
                           ("history_sha256","f"*64),("cpus",[0,1,2])):
            with self.assertRaises(ValueError):
                verify.validate(self.a,self.digest,dict(self.b,**{key:value}))
        for key, value in (("binary_sha256","c"*64), ("scores_sha256","f"*64),
                           ("rows", self.b["observed"]["rows"][:-1])):
            bad = deepcopy(self.b)
            bad["observed"][key] = value
            with self.assertRaises(ValueError):
                verify.validate(self.a,self.digest,bad)


if __name__=="__main__":
    unittest.main()
