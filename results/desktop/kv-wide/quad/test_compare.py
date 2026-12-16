"""Synthetic replay transcripts. Does not open executables or model weights."""
from copy import deepcopy
import json
import unittest

import compare as c
from compare import r
from test_kv import fixture


def simulated(check=True,prefix=0,proof=None,primary=None):
    cfg=c.setup(check,prefix)
    logs={"guards/"+n+".log":c.OFF+"\n" for n in c.NEGATIVE}
    logs["guards/positive.log"]=c.GOOD+"\n"
    link=dict(drivers={name:r.digest(c.HERE/name) for name in c.FILES},guards=logs,
              guard_sha256={k:r.sha(v.encode()) for k,v in logs.items()},binary=c.BINARY.copy(),
              inputs=r.hashes(c.HERE/"inputs.sha256"),static=r.hashes(c.gen.BASE/"static.sha256"))
    ids=[10]*max(cfg["lengths"])
    data=dict(header=dict(tokens=ids,heads=32,kv_heads=8,layers=36,phase="check" if check else "time"),
              events=[r.GROUP,r.MODELS[c.MODEL][-1]] if check else [],rows=[])
    base=0
    refs=[]
    for n in cfg["lengths"]:
        for triple,pos,mode in c.schedule(check):
            values=list(range(17))
            hits=[]
            if triple<0:
                for j in range(16):
                    count=(n+j+1)*288
                    hits.append([[108,0,0,0,0,0,0,0,0],[0,108,0,0,0,0,0,2*count,2*count],
                                 [0,0,108,count,count,0,0,0,0]][mode])
            t=[] if triple<0 else [[900,600,300][mode]]*16
            data["rows"].append(dict(prefix=n,pair=triple,place=pos,mode=mode,top=values,
                                    hits=hits,wall_ns=t,cpu_ns=t.copy(),usage=[0]*4))
        data["rows"].append(dict(prefix=n,base=base,scores=["a"*64]*17))
        refs.append(r.reference(n,ids,values,"8"*64))
        base=n
    return dict(settings=cfg,build=link,process=data,proof_sha256=r.sha(proof) if proof else None,
                primary_sha256=r.sha(primary) if primary else None,
                upstream=refs if check else [],summary=c.summarize(cfg,data))


class ThreeArms(unittest.TestCase):
    def test_lengths_and_orders(self):
        for n in (0,*c.LENGTHS):
            report=simulated(prefix=n)
            c.verify(report)
            raw=json.dumps(report).encode()
            timed=simulated(False,n,raw)
            c.verify(r.read(json.dumps(timed)),raw)
            first=str(n or c.LENGTHS[0])
            stats=timed["summary"][first]["wall_ns"]
            self.assertEqual(stats["plain_over_quad"]["paired"],3.)
            self.assertEqual(stats["pair_over_quad"]["paired"],2.)
            self.assertEqual(stats["plain_over_pair"]["paired"],1.5)
            self.assertEqual(stats["pair_over_quad"]["wins"],12)
            self.assertEqual(len(timed["process"]["rows"]),43*(1 if n else 2))

    def test_coverage(self):
        for position in range(6):
            doc=simulated()
            row=doc["process"]["rows"][position]
            row["hits"][8][row["mode"]]-=1
            with self.assertRaisesRegex(ValueError,"coverage"):
                c.verify(doc)
        for mode,slot in ((0,5),(1,8),(2,4)):
            doc=simulated()
            doc["process"]["rows"][mode]["hits"][1][slot]+=1
            with self.assertRaisesRegex(ValueError,"coverage"):
                c.verify(doc)

    def test_changed_build_and_order(self):
        original=simulated()
        for name in ("quad","reducer.inc","bridge.o","quad.cpp"):
            doc=deepcopy(original)
            doc["build"]["binary"][name]="0"*64
            with self.subTest(name=name),self.assertRaises(ValueError):
                c.verify(doc)
        raw=json.dumps(original).encode()
        for key,value in (("pair",2),("place",1),("mode",2),("hits",[[0]*9]),
                          ("usage",[False]*4),("cpu_ns",[0]*16)):
            timed=simulated(False,0,raw)
            timed["process"]["rows"][3][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.verify(timed,raw)
        timed=simulated(False,0,raw)
        timed["summary"]["2048"]["wall_ns"]["pair_over_quad"]["combined"]=1.0
        with self.assertRaises(ValueError):
            c.verify(timed,raw)

    def test_identity_and_scores(self):
        raw=json.dumps(simulated()).encode()
        timed=simulated(False,0,raw)
        with self.assertRaises(ValueError):
            c.verify(timed,raw+b"\n")
        for key,value in (("scores",["b"*64]*17),("base",0)):
            doc=deepcopy(timed)
            doc["process"]["rows"][-1][key]=value
            with self.assertRaises(ValueError):
                c.verify(doc,raw)
        doc=simulated()
        doc["process"]["events"].remove(r.GROUP)
        with self.assertRaises(ValueError):
            c.verify(doc)

    def test_primary_link(self):
        earlier=fixture(model=c.MODEL,prefix=0)
        raw=json.dumps(earlier).encode()
        doc=simulated(primary=raw)
        c.verify(doc,primary=raw)
        check=json.dumps(doc).encode()
        timed=simulated(False,proof=check,primary=raw)
        c.verify(timed,check,raw)
        with self.assertRaises(ValueError):
            c.verify(timed,check)
        doc["process"]["rows"][6]["scores"][2]="b"*64
        with self.assertRaisesRegex(ValueError,"primary scores"):
            c.verify(doc,primary=raw)


if __name__=="__main__":
    unittest.main()
