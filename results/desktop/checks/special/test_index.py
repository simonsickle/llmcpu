"""Model-free fixtures for the special-token index diagnostic and timing checks."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from struct import pack
import unittest

import index as p


def fixture(pins,phase,proof=None):
    doc = dict(phase=phase,config=p.config(phase,pins),launches=[],summary={})
    if phase == "time":
        doc["proof_sha256"] = p.digest(proof)
    for i,(model,pair,arm) in enumerate(p.schedule(phase)):
        row = p.command(model,pair,arm)
        start = (i+1)*10**9
        us = (133200 if arm=="plain" else 117100)+i*19
        row.update(trace=p.markers(model,pair,arm),exit=0,stream=p.STOCK[model].copy(),
                   load_us=us,clock_ns=[start,start+us*1000+63117000+i])
        doc["launches"].append(row)
    doc["summary"] = p.analyze(doc,pins,proof)
    return doc


class Index(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = fixture(cls.pins,"check")
        cls.proof = p.encode(cls.check)
        cls.time = fixture(cls.pins,"time",cls.proof)

    def test_stream(self):
        def string(s):
            return pack("<I",len(s))+s
        head = pack("<3iq",0x4c43564f,1,1,112345)
        body = string(b"<|end|>")+string(b"\0\xff")+pack("<if",3,.25)+string(b"ab c")
        valid = head+body
        self.assertEqual(p.stream(valid),(112345,dict(tokens=1,merges=1,bytes=len(body),sha256=p.digest(body))))
        for bad in (valid[:-1],valid+b"\0",head,head+pack("<I",2**32-1)+body[4:]):
            with self.assertRaises(ValueError):
                p.stream(bad)

    def test_pins(self):
        src = p.table(self.pins)
        for key in ("scripts/fetch_desktop.py","tests/desktop_logits.cpp",p.DRIVER,*p.BEFORE):
            with self.subTest(key=key),self.assertRaises(ValueError):
                p.identity(p.ledger(src | {key:p.BEFORE.get(key,"0"*64)}))

    def test_controls(self):
        self.assertEqual(len(self.check["launches"]),25)
        self.assertEqual(len(self.time["launches"]),160)
        for i,model in enumerate(p.MODELS):
            rows = self.check["launches"][5*i:5*i+5]
            self.assertEqual([r["arm"] for r in rows],["stock","disabled","plain","direct","auto"])
            self.assertEqual(rows[0]["env"]["LLMCPU_STOCK"],"1")
            self.assertEqual(rows[1]["env"]["LLMCPU_NO_VOCAB"],"1")
            self.assertEqual([r["env"].get("LLMCPU_SPECIAL_INDEX") for r in rows],[None,"1","0","1",None])
            indexed = ["llmcpu indexed BPE specials","llmcpu parallel BPE vocabulary"]
            expected = [[],[],indexed[1:],indexed,indexed] if model.startswith("qwen") else [[]]*5
            self.assertEqual([r["trace"] for r in rows],expected)
            self.assertEqual(self.time["summary"][model]["stream"],p.STOCK[model])
            self.assertEqual(self.time["summary"][model]["load_us"]["wins"],16)

    def test_common_payload_change(self):
        altered = deepcopy(self.check)
        for row in altered["launches"][:5]:
            row["stream"]["sha256"] = "f"*64
        with self.assertRaisesRegex(ValueError,"historical vocabulary"):
            p.analyze(altered,self.pins)

    def test_replay(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            raw = p.encode(doc)
            self.assertEqual(p.validate(raw,self.pins,proof),doc)
            self.assertEqual(p.console(doc).splitlines()[-1].decode(),"PASS "+p.digest(raw))
            for row,field,bad in [(0,"arm","auto"),(1,"clock_ns",[2,1]),(2,"trace",["old"]),
                                  (3,"env",{}),(4,"pair",-1),(16,"load_us",-1),(22,"exit",False)]:
                changed = deepcopy(doc)
                changed["launches"][row][field] = bad
                with self.subTest(field=field),self.assertRaises(ValueError):
                    p.validate(p.encode(changed),self.pins,proof)
        with self.assertRaises(ValueError):
            p.validate(p.encode(self.time),self.pins,self.proof+b"\n")


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    Index.pins = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
