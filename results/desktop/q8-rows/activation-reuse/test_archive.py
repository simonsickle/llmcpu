"""Check recorded evidence and reject individual mutations without loading models."""
from collections import Counter
import copy
import unittest

import archive as a
import proof as p
import run


class TestSingleton(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bound=p.check_native()
        cls.files=a.existing()
        cls.docs=p.validate(cls.files,cls.bound)

    def test_counts(self):
        self.assertEqual([run.geometry(run.QWEN,i) for i in range(4)],
                         [[4044,4044,62000],[4044,591,62000],[3153,3153,62000],[3153,591,62000]])
        self.assertEqual([run.geometry(run.OSS,i) for i in range(4)],
                         [[3084,3084,49088],[3084,291,49088],[1905,1905,49088],[1905,291,49088]])
        self.assertEqual(len(self.bound["guards"]),12)

    def test_balanced_order(self):
        arm=[i for r,i in run.schedule(4) if r>=0]
        groups=[arm[i:i+4] for i in range(0,16,4)]
        for col in zip(*groups):
            self.assertEqual(sorted(col),list(range(4)))
        seen=Counter((u,v) for g in groups for u,v in zip(g,g[1:]))
        self.assertEqual(seen,Counter((i,j) for i in range(4) for j in range(4) if i!=j))

    def test_trace_failures(self):
        for model in run.MODELS:
            name=f"q8single62-{model}-trace"
            for mutate in (
                lambda d:d["records"].pop(),
                lambda d:d["records"][1]["trace"][0].__setitem__(1,0),
                lambda d:d["records"][1]["trace"][1].__setitem__(2,0),
                lambda d:d["records"][2]["workers"].reverse(),
                lambda d:d["records"][3]["scores"].__setitem__(0,"a"*64),
                lambda d:d["records"][4]["top"].__setitem__(1,0),
                lambda d:d["events"].extend([d["events"][-1],run.MARKER]),
                lambda d:d["build"]["binaries"].update(trace="a"*64),
            ):
                doc=copy.deepcopy(self.docs[name])
                mutate(doc)
                with self.assertRaises(ValueError):
                    p.validate_record(doc,model,"trace",self.bound)

    def test_clocks(self):
        checked=0
        for model in run.MODELS:
            name=f"q8single62-{model}-time"
            if name not in self.docs:
                continue
            checked+=1
            trace=p.Trace(self.files[f"q8single62-{model}-trace"][0])
            for mutate in (
                lambda d:d.update(proof_sha256="0"*64),
                lambda d:d["records"][5]["wall_ns"].__setitem__(1,0),
                lambda d:d["records"][6].update(arm=0),
                lambda d:d["records"][7]["scores"].__setitem__(8,"f"*64),
                lambda d:d["summary"]["both/current"].update(wins=5),
            ):
                doc=copy.deepcopy(self.docs[name])
                mutate(doc)
                with self.assertRaises(ValueError):
                    p.validate_record(doc,model,"time",self.bound,trace)
            with self.assertRaises(ValueError):
                p.validate({name:self.files[name]},self.bound)
        if not checked:
            self.skipTest("Timing files are pending")

    def test_transcripts(self):
        files=dict(self.files)
        k=next(iter(files))
        raw,log=files[k]
        files[k]=raw,log+b" "
        with self.assertRaises(ValueError):
            p.validate(files,self.bound)
        with self.assertRaises(ValueError):
            p.parse(b'{"tickets":3,"tickets":1}')


if __name__=="__main__":
    unittest.main()
