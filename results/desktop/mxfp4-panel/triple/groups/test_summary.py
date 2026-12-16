"""Recheck the grouped MXFP4 measurements and pilot boundaries without a model."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import summarize as s


def fixture(shape):
    _,rows,n,banks,pairs,visits,step,seed = shape
    scores = rows*n*banks
    plan = dict(kind="plan",cpu=1,**dict(zip(s.FIELDS,shape)),groups=n//16,ring=16,
                weight_bytes=512*rows*1530,input_span=n*step*3060*16,original_panel=48960,
                triple_panel=107640,reference_scores=scores)
    samples = [dict(kind="pair",id=i+1,first=("original","triple")[(i^(i>>1)^(i>>2)^seed)&1],
                    original_ns=120 if n>16 else 50,triple_ns=100) for i in range(pairs)]
    return [plan,*samples,dict(kind="pass",checked_scores=26*scores)]


class Sweep(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))
        self.results = []
        for name,shape in s.FILES.items():
            self.write(name,fixture(shape))
            self.results.append(s.report(self.path/name,shape))

    def write(self,name,rows):
        (self.path/name).write_text("".join(json.dumps(r)+"\n" for r in rows))

    def test_shapes(self):
        self.assertEqual(len(self.results),16)
        self.assertEqual(sum(n for _,_,n in self.results),26*512*2*(64+128)*16*15)
        self.assertEqual(len(s.tsv(self.results).splitlines()),193)
        self.assertIn("OPEN",s.summary(self.results))
        self.assertEqual(s.gate(self.results)[4],144)
        with self.assertRaises(ValueError):
            s.gate(self.results[1:])

    def test_gate(self):
        eligible = [a for p,a,_ in self.results if p["groups"]>1]
        # The four deliberately poor single-group controls stay separate.
        for arm in ("original","triple"):
            trial = deepcopy(self.results)
            for _,samples,_ in trial:
                for row in samples:
                    if row["first"]==arm:
                        row["original_ns"]=103
            self.assertFalse(s.gate(trial)[0])
        for row in eligible[0]:
            row["original_ns"]=96
        self.assertFalse(s.gate(self.results)[0])
        for row in eligible[0]:
            row["original_ns"]=97
        self.assertTrue(s.gate(self.results)[0])
        for samples in eligible:
            for i,row in enumerate(samples):
                row["original_ns"]=100 if i<4 else 120
        self.assertEqual(s.gate(self.results)[4],96)
        self.assertTrue(s.gate(self.results)[0])
        eligible[0][4]["original_ns"]=100
        self.assertFalse(s.gate(self.results)[0])
        for samples in eligible:
            for row in samples:
                row["original_ns"]=105
        self.assertFalse(s.gate(self.results)[0])

    def test_mutations(self):
        name,shape = next(iter(s.FILES.items()))
        for i,field in ((0,"ring"),(0,"groups"),(0,"input_span"),(0,"weight_bytes"),(0,"seed"),
                        (0,"reference_scores"),(0,"triple_panel"),(1,"first"),(2,"id"),(4,"original_ns"),
                        (6,"triple_ns"),(-1,"checked_scores")):
            with self.subTest(field=field):
                rows = fixture(shape)
                rows[i][field]=0
                self.write(name,rows)
                with self.assertRaises(ValueError):
                    s.report(self.path/name,shape)
        self.write(name,fixture(shape)[:-1])
        with self.assertRaisesRegex(ValueError,"coverage"):
            s.report(self.path/name,shape)
        for row in ('{"id":1,"id":2}','{"cpu":true}'):
            with self.assertRaises(ValueError):
                s.parse(row)

    def test_manifest(self):
        code = (s.PRIOR/"probe.cpp").read_bytes()
        probe = code.split(b"void time_cases(",1)[0]+(s.HERE/"multi.cpp").read_bytes()+code[code.index(b"} // namespace"):]
        ledger = (s.PRIOR/"native/probe.sha256").read_text()
        ledger = ledger.replace(sha256(code).hexdigest(),sha256(probe).hexdigest())
        (self.path/"probe.sha256").write_text(ledger)
        for name in ["binary.sha256","guards.sha256","native.sha256"]:
            (self.path/name).write_text(name)
        keys = sorted(k.name for k in self.path.glob("*.sha256"))+sorted(s.FILES)
        (self.path/"SHA256SUMS").write_bytes(s.manifest(self.path,keys))
        self.assertEqual(s.compare(self.path),self.results)
        (self.path/next(iter(s.FILES))).write_text("altered")
        with self.assertRaisesRegex(ValueError,"sample manifest"):
            s.compare(self.path)
        (self.path/"probe.sha256").write_text(ledger+"x")
        with self.assertRaisesRegex(ValueError,"Composite"):
            s.inputs(self.path)

    @unittest.skipUnless((s.HERE/"time").is_dir(),"only with published capture")
    def test_recorded(self):
        actual = s.compare(s.HERE/"time",s.HERE/"native")
        self.assertEqual(s.summary(actual),(s.HERE/"summary.md").read_text())
        self.assertEqual(s.tsv(actual),(s.HERE/"pairs.tsv").read_text())


if __name__=="__main__":
    unittest.main()
