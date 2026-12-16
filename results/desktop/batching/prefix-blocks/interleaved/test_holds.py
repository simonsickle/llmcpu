"""Offline prefix routing, score and timing rejection tests."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest

import holds as h


PINS = Path(__file__).with_name("launch.sha256")


def diagnostic(m,e):
    qwen = m["key"]=="q3"
    isa = "AVX-512 VNNI" if not m["avx2"] else ("AVX2-FMA" if qwen else "AVX2")
    markers = ["llmcpu greedy AVX2"]
    if qwen:
        op = "prompt" if m["avx2"] else "16-token prompt"
        markers.extend([f"llmcpu Q8_0 {op} {isa}",f"llmcpu Q8_0 GEMV {isa}"])
    else:
        markers.append("llmcpu Q4_K raw GEMV "+isa)
    arm,case = e["arm"],e["case"]
    if arm=="four":
        n = (896 if qwen else 384)*1024**2
        markers.extend(f"llmcpu KV pages {mode} {n} bytes" for mode in ("mapped","cleared"))
    e.update(launch=deepcopy(h.contract(m,arm)),prefix=[],markers=sorted(markers),rows=[],vmhwm_kib=[])
    assignments = h.SLOTS[case] if arm=="four" else [0]*len(h.SLOTS[case])
    prev = {}
    editions = [0,1,2,0,1,2,0,1] if case=="eight" else [0,1,2,3,0,4,1]
    for i,(slot,edition,q) in enumerate(zip(assignments,editions,h.questions(case),strict=True)):
        lead = 1 if case=="eight" and edition<2 else 100+edition
        ids = [lead]*256+[10+edition]*512+[50+i]
        n,marker = h.audit.reuse(prev.get(slot),ids,"blocks")
        if marker:
            e["prefix"].append(marker)
        count = 3 if i else h.STEPS
        a = dict(id=q["id"],response=f"Reply {i}",stop="eos" if i else "limit",
                 prompt_tokens=len(ids),generated_tokens=count)
        tokens = [100*i+j for j in range(count)]
        trace = []
        for j,t in enumerate(tokens):
            pos,pp = len(ids)+j-1,int(j==0)
            width = len(ids)-n if pp else 1
            start = n if pp else pos
            trace += [f"llmcpu slots view 0 {width} {slot} {start} {pp} 1 {width*pp}",
                      f"llmcpu slots scores {slot} {pos} {pp} {m['width']} {h.digest(str(t).encode())}",
                      f"llmcpu delivered {t}"]
        prev[slot] = dict(ids=ids,tokens=tokens)
        e["rows"].append(dict(index=i,slot=slot,cached=n,ids=ids,template=q["prompt"]+"\nReply",
                              answer=a,trace=trace))
        e["vmhwm_kib"].append(100_000+i*10_000)
    e["stdout"] = h.stdout(row["answer"] for row in e["rows"])


def fixture(key,pins,phase,proof=None,fallback=None):
    m = h.config(key,pins,phase)
    doc = dict(config=m,phase=phase,launches=[],summary={})
    if phase=="time":
        gold = h.gold(m,pins,proof,fallback)
        doc["proofs"] = dict(check=h.digest(proof),avx2=h.digest(fallback))
    for j,(pair,case,arm) in enumerate(h.schedule(phase)):
        e = dict(pair=pair,case=case,arm=arm,argv=h.command(m,arm))
        doc["launches"].append(e)
        if pair:
            scale = 100_000_000 if arm=="one" else 50_000_000+pair*10_000_000
            t = [(j+1)*2_000_000_000+i*scale for i in range(10)]
            e.update(exit=0,clock_ns=t,send_ns=[s+100 for s in t[:8]],stdout=gold,stderr="")
        else:
            diagnostic(m,e)
    doc["summary"] = h.analyze(doc,pins,proof,fallback)
    return doc


class TestHolds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.proof,cls.fallback = [h.encode(fixture("q3",cls.pins,p)) for p in ("check","avx2")]

    def test_matching(self):
        x,y,z = [1]*768,[1]*256+[2]*512,[3]*768
        for length,n in ((0,0),(256,0),(257,256),(512,256),(513,512)):
            self.assertEqual(h.credit(x,x[:length]),n)
        self.assertEqual(h.assign([x,y,z,[]],[0,2,1,-1],x),0)
        self.assertEqual(h.assign([x,[],[],[]],[0,-1,-1,-1],y),1)
        self.assertEqual(h.assign([x,y,z,z],[3,0,1,2],z),3)
        self.assertEqual(h.assign([x,y,z,z],[3,0,1,2],[4]*600),1)
        self.assertEqual(h.assign([x,y,[1]*256,z],[0,2,3,1],[4]*600),2)
        self.assertEqual(h.assign([x,y,z,z],[0,3,2,1],[1]*256+[4]*512),1)

    def test_controls(self):
        for key in h.MODELS:
            pair = [h.encode(fixture(key,self.pins,p)) for p in ("check","avx2")]
            for raw in pair:
                result = h.validate(raw,self.pins)["summary"]
                self.assertEqual(result["eight"]["four"]["total"],5*768)
                self.assertEqual(result["eight"]["one"]["total"],3*256)
                self.assertEqual(result["edges"]["four"]["cached"],[0,0,0,0,768,0,0])
            doc = fixture(key,self.pins,"time",*pair)
            stats = h.validate(h.encode(doc),self.pins,*pair)["summary"]
            self.assertEqual(stats["first_ms"]["wins"],4)
            self.assertEqual(stats["follow_ms"]["one"],700)
            self.assertEqual(stats["last_ms"]["four"],600)

    def reject(self,doc,changes,*refs):
        for path,wrong in changes:
            with self.subTest(path=path), self.assertRaises(ValueError):
                d = target = deepcopy(doc)
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = wrong
                h.validate(h.encode(d),self.pins,*refs)

    def test_ownership(self):
        proof = h.validate(self.proof,self.pins)
        changes = [
            (("config","threads"),4), (("config","model_sha256"),"x"),
            (("launches",1,"markers"),[]), (("launches",1,"launch","slots",1,"llmcpu_prefix_slots"),2),
            (("launches",1,"launch","controls","LLMCPU_KV_PAGES"),"0"),
            (("launches",3,"rows",4,"slot"),1), (("launches",3,"rows",5,"slot"),2),
            (("launches",3,"rows",6,"cached"),256), (("launches",3,"vmhwm_kib",0),0),
            (("launches",1,"prefix",0),"llmcpu prefix blocks 500 600 700 256"),
            (("launches",0,"stdout"),"bad"), (("launches",1,"rows",1,"template"),"wrong"),
            (("launches",1,"rows",1,"trace",0),"llmcpu slots view 0 769 0 0 1 1 769"),
            (("launches",1,"rows",1,"trace",1),"llmcpu slots scores 1 768 1 151936 "+"e"*64),
            (("launches",1,"rows",1,"trace",2),"llmcpu delivered 18"),
            (("summary","edges","four","best",6),0), (("summary","eight","fp32"),0),
        ]
        self.reject(proof,changes)

    def test_timing(self):
        refs = self.proof,self.fallback
        doc = fixture("q3",self.pins,"time",*refs)
        self.reject(doc,[
            (("proofs","avx2"),"a"*64), (("launches",0,"argv"),[]),
            (("launches",1,"clock_ns",0),1), (("launches",0,"send_ns",1),1),
            (("launches",0,"send_ns",0),doc["launches"][0]["clock_ns"][1]),
            (("launches",3,"clock_ns",5),0), (("launches",2,"exit"),1),
            (("launches",5,"stdout"),""), (("launches",4,"stderr"),"bad"),
            (("summary","first_ms","wins"),0), (("summary","last_ms","four_first"),1),
        ],*refs)
        with self.assertRaises(ValueError):
            h.validate(h.encode(doc),self.pins,*refs[::-1])


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--pins",type=Path,default=PINS)
    args,rest = p.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[__file__,*rest])
