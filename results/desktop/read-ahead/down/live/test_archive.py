"""Offline rejection checks against the archived code baseline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import copy
import gzip
import json
import unittest
import archive as a


class Baseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.h=a.helpers(Path(cls.temp.name),args.repo,a.build(),args.history,None)
        cls.name="demand75-baseline-code"
        report,log=a.paths(cls.name)
        cls.body=gzip.decompress(report.read_bytes())
        cls.doc=a.parse(cls.body)
        cls.log=log.read_bytes()

    def test_original(self):
        self.assertEqual(a.inspect(self.h,self.name,self.body,self.log),
                         a.parse(a.MANIFEST.read_bytes())["reports"][self.name])

    def test_pair(self):
        with self.assertRaises(ValueError):a.inspect(self.h,self.name,self.body,self.log+b"\n")
        with self.assertRaises(ValueError):a.inspect(self.h,self.name+"-warm",self.body,self.log)
        with self.assertRaises(ValueError):a.inspect(self.h,"demand75-baseline-tiny",self.body,self.log)
        with self.assertRaises(ValueError):a.paths("../outside")

    def test_changes(self):
        for j in range(9):
            body=copy.deepcopy(self.doc)
            row=body["arms"]["observe"]
            if j==0:body["config"]["binary_sha256"]=a.BINS["check-desktop-logits"]
            elif j==1:body["config"]["model_sha256"]="0"*64
            elif j==2:row["first"]["output_sha256"]="0"*64
            elif j==3:row["summary"]["first_down_ms"]=0
            elif j==4:row["resident"]=1
            elif j==5:row["events"]=[s for s in row["events"] if not s.startswith("llmcpu raw down")]
            elif j==6:row["environment"].pop("LLMCPU_RAW_DOWN_TIME")
            elif j==7:row["events"]=[s.replace("deferred 0","deferred 1") for s in row["events"]]
            else:row["repeat"]["output_sha256"]="f"*64
            with self.assertRaises(ValueError,msg=str(j)):
                a.inspect(self.h,self.name,json.dumps(body).encode(),self.log)

    def test_json(self):
        for s in ('{"a":1,"a":2}', '{"a":NaN}', '{"b":1e400}'):
            with self.assertRaises(ValueError):a.parse(s)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--history",action="store_true")
    args,other=p.parse_known_args()
    unittest.main(argv=[__file__]+other)
