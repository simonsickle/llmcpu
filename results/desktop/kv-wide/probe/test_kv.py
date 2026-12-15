"""Synthetic output and dispatch audit. Does not call native code or open a GGUF."""
from copy import deepcopy
import json
import unittest

import run as r


def fixture(check=True,model="qwen3-0.6b",prefix=517,proof=None):
    cfg=r.settings(model,prefix,check)
    link=dict(drivers={name:r.digest(r.HERE/name) for name in ("probe.cpp","build.sh",*r.PINS)},
              archives=r.hashes(r.HERE/"static.sha256"),launcher=r.digest(r.HERE/"run.py"),
              binary={"kvbench":"7"*64,"kvwide.cpp":r.WRAPPER})
    ids=[10]*max(cfg["lengths"])
    top=list(range(17))
    doc=dict(settings=cfg,build=link,phases={},proof_sha256=None if check else r.sha(proof),
             upstream=[r.reference(n,ids,top,"8"*64) for n in cfg["lengths"]] if check else [])
    for phase in cfg["env"]:
        rows=[]
        events=[r.MODELS[model][-1]]+([r.GROUP] if phase!="plain" else []) if check else []
        header=dict(phase=phase,heads=cfg["heads"],kv_heads=8,layers=cfg["layers"],tokens=ids)
        base=0
        for n in cfg["lengths"]:
            for pair,place,mode in r.schedule(phase):
                hits=[]
                times=[]
                if pair<0:
                    for j in range(r.STEPS):
                        count=0 if phase=="plain" else (n+1+j)*(224 if model=="qwen3-0.6b" else 576)
                        hits.append([0,0,count,count] if mode else [count,count,0,0])
                else:
                    times=[150 if mode else 300]*16
                rows.append(dict(prefix=n,pair=pair,place=place,mode=mode,top=top,hits=hits,
                                 usage=[0]*4,wall_ns=times,cpu_ns=times))
            rows.append(dict(prefix=n,base=base,scores=["a"*64]*17))
            base=n//256*256
        doc["phases"][phase]=dict(header=header,rows=rows,events=events)
    doc["summary"]=r.summary(doc)
    return doc


class KV(unittest.TestCase):
    def test_valid(self):
        for alias in r.MODELS:
            proof=fixture(model=alias,prefix=0)
            raw=json.dumps(proof).encode()
            timed=fixture(False,alias,0,raw)
            r.verify(timed,raw)
            self.assertEqual(proof["summary"]["values_per_path"],7748736)
            self.assertEqual(proof["summary"]["upstream_values"],7292928)
            self.assertEqual(timed["summary"]["3584"]["wall_ns"]["paired"],2)

    def test_dispatch(self):
        good=fixture()
        for mode,slot,change in (("plain",0,1),("old",0,0),("wide",2,0)):
            doc=deepcopy(good)
            doc["phases"][mode]["rows"][-2]["hits"][0][slot]=change
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                r.verify(doc)
        for mode in ("plain","wide"):
            doc=deepcopy(good)
            doc["phases"][mode]["events"].append(r.GROUP)
            with self.assertRaises(ValueError):
                r.verify(doc)

    def test_scores(self):
        doc=fixture()
        doc["phases"]["wide"]["rows"][-1]["scores"][2]="b"*64
        with self.assertRaises(ValueError):
            r.verify(doc)
        doc=fixture()
        doc["upstream"][0]["fp32"]-=1
        with self.assertRaises(ValueError):
            r.verify(doc)
        doc=fixture()
        doc["phases"]["plain"]["header"]["tokens"]=[3]*517
        with self.assertRaises(ValueError):
            r.verify(doc)

    def test_order(self):
        raw=json.dumps(fixture()).encode()
        doc=fixture(False,proof=raw)
        with self.assertRaises(ValueError):
            r.verify(doc,raw+b"\n")
        for key,value in (("place",1),("hits",[[0]*4]*16),("cpu_ns",[0]*16),("usage",[False]*4)):
            changed=deepcopy(doc)
            changed["phases"]["time"]["rows"][2][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.verify(changed,raw)
        doc["summary"]["517"]["cpu_ns"]["old_first"]=0.5
        with self.assertRaises(ValueError):
            r.verify(doc,raw)

    def test_alignment(self):
        doc=fixture(prefix=0)
        doc["phases"]["wide"]["rows"][5]["base"]=517
        with self.assertRaises(ValueError):
            r.verify(doc)


if __name__=="__main__":
    unittest.main()
