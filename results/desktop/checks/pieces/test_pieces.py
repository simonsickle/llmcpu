"""Replay fixture, stream decoding and rejection checks without model files."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from struct import pack
import unittest

import pieces as p


def fixture(pins,phase,proof=None):
    doc = dict(phase=phase,config=p.config(phase,pins),launches=[],summary={})
    if phase=="time":
        doc["proof_sha256"] = p.digest(proof)
    for i,(model,pair,arm) in enumerate(p.schedule(phase)):
        row = p.command(model,pair,arm)
        tokens = p.MODELS[model]
        stream = dict(tokens=tokens,merges=tokens-1024,bytes=tokens*32,sha256=p.digest(model.encode()))
        start = (i+1)*10**9
        us = (133200 if arm=="plain" else 117100)+i*19
        row.update(trace=p.markers(model,pair,arm),exit=0,stream=stream,load_us=us,
                   clock_ns=[start,start+us*1000+63117000+i])
        doc["launches"].append(row)
    doc["summary"] = p.analyze(doc,pins,proof)
    return doc


class Pieces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = fixture(cls.pins,"check")
        cls.proof = p.encode(cls.check)
        cls.time = fixture(cls.pins,"time",cls.proof)

    def test_binary(self):
        def string(s):
            return pack("<I",len(s))+s
        head = pack("<3iq",0x4c43564f,2,1,112345)
        body = (string(b"abc")+string(b"\0\xff")+pack("<if",1,.25)+string(b"xyz")+string(b"")+
                pack("<if",2,-.5)+string(b"ab c"))
        self.assertEqual(p.stream(head+body),(112345,dict(tokens=2,merges=1,bytes=len(body),sha256=p.digest(body))))
        valid = head+body
        for bad in (valid[:-1],valid+b"x",valid[:7],bytes(4)+valid[4:],head[:12]+bytes(8)+body,
                    head+pack("<I",2**32-1)+body[4:],head[:4]+pack("<i",3)+head[8:]+body):
            with self.assertRaises(ValueError):
                p.stream(bad)

    def test_dispatch(self):
        self.assertEqual(len(self.check["launches"]),25)
        self.assertEqual(len(self.time["launches"]),160)
        for i,model in enumerate(p.MODELS):
            rows = self.check["launches"][5*i:5*i+5]
            self.assertEqual([r["arm"] for r in rows],["stock","disabled","plain","direct","auto"])
            self.assertEqual(rows[0]["env"]["LLMCPU_STOCK"],"1")
            self.assertEqual(rows[1]["env"]["LLMCPU_NO_VOCAB"],"1")
            self.assertEqual([r["env"].get("LLMCPU_BYTE_PIECES") for r in rows[2:]],["0","1",None])
            self.assertEqual([r["trace"] for r in rows],([[],[],[p.PARALLEL],[p.DIRECT,p.PARALLEL],
                                                        [p.DIRECT,p.PARALLEL]] if i<3 else [[]]*5))
            self.assertEqual(self.time["summary"][model]["stream"],self.check["summary"][model]["stream"])
            self.assertEqual(self.time["summary"][model]["load_us"]["wins"],16)

    def test_replay(self):
        for data,proof in ((self.check,None),(self.time,self.proof)):
            raw = p.encode(data)
            self.assertEqual(p.validate(raw,self.pins,proof),data)
            log = p.console(data).splitlines()
            self.assertEqual(len(log),len(data["launches"])+1)
            self.assertEqual(log[-1].decode(),"PASS "+p.digest(raw))
            with self.assertRaises(ValueError):
                p.validate(raw+b"\n",self.pins,proof)

    def reject(self,doc,path,bad,proof=None):
        changed = node = deepcopy(doc)
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = bad
        with self.subTest(path=path),self.assertRaises(ValueError):
            p.validate(p.encode(changed),self.pins,proof)

    def test_check(self):
        for key,bad in [(("config","cpus"),[1]),(("launches",),self.check["launches"][:-1]),
                        (("launches",2,"trace"),[]),(("launches",18,"trace"),[p.PARALLEL]),
                        (("launches",0,"stream","tokens"),65536),(("launches",0,"stream","merges"),0),
                        (("launches",3,"stream","bytes"),1),(("launches",4,"stream","sha256"),"a"*64),
                        (("launches",3,"env","LLMCPU_BYTE_PIECES"),"0"),(("launches",0,"exit"),False),
                        (("launches",0,"load_us"),1_000_000),(("launches",0,"clock_ns",1),0)]:
            self.reject(self.check,key,bad)

    def test_time(self):
        for key,bad in [(("proof_sha256",),"b"*64),(("launches",0,"arm"),"auto"),
                        (("launches",0,"pair"),2),(("launches",1,"argv"),[]),
                        (("launches",2,"env","LLMCPU_TRACE"),"1"),(("launches",3,"stream","sha256"),"f"*64),
                        (("launches",5,"clock_ns",0),1),(("launches",6,"load_us"),-1),
                        (("summary","granite-moe","whole_ms","auto_first"),0),
                        (("summary","smollm2-135m","load_us","wins"),0)]:
            self.reject(self.time,key,bad,self.proof)
        with self.assertRaises(ValueError):
            p.validate(p.encode(self.time),self.pins)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    Pieces.pins = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
