"""Synthetic evidence and rejection cases. No model or native server needed."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import window as w


PINS = Path(__file__).with_name("launch.sha256")


def diagnostic(m,e):
    case,arm = e["case"],e["arm"]
    docs = w.questions(case)
    full = case=="eight"
    editions = [0,1,2,0,1,2,0,1] if full else [0,2,0,2]
    order = [0,3,6,2,5,1,4,7] if full else [0,2,1,3]
    if arm=="plain":
        order = range(len(docs))
    isa = "AVX2" if m["avx2"] else "AVX-512 VNNI"
    markers = sorted(["llmcpu greedy AVX2","llmcpu Q4_K raw GEMV "+isa,
                      "llmcpu Q4_K tiled "+isa+" 128x256 fma tail 2"])
    e.update(launch=deepcopy(w.contract(m,case)),prefix=[],markers=markers,rows=[])
    answers = {}
    last = None
    for i in order:
        q,edition = docs[i],editions[i]
        ids = [1 if edition<2 else 2]*256+[10+edition]*512+[20+i]
        cached,marker = w.audit.reuse(last,ids,"blocks")
        if marker:
            e["prefix"].append(marker)
        count = w.STEPS if i==2 else 3
        answer = dict(id=q["id"],response=f"Test {i}",stop="eos" if count<w.STEPS else "limit",
                      prompt_tokens=len(ids),generated_tokens=count)
        answers[i] = answer
        tokens = [600*i+j for j in range(count)]
        trace = []
        for j,tok in enumerate(tokens):
            n = 1 if j else len(ids)-cached
            pos,first = len(ids)+j-1,int(j==0)
            digest = w.digest(str(tok).encode())
            trace += [f"llmcpu slots view 0 {n} 0 {pos if j else cached} {first} 1 {n*first}",
                      f"llmcpu slots scores 0 {pos} {first} 151936 {digest}",f"llmcpu delivered {tok}"]
        e["rows"].append(dict(index=i,ids=ids,answer=answer,template=q["prompt"]+"\nAnswer here",cached=cached,trace=trace))
        last = dict(ids=ids,tokens=tokens)
    e["stdout"] = w.stdout(answers[i] for i in range(len(docs)))


def fixture(key,pins,phase,proof=None,fallback=None):
    m = w.config(key,pins,phase)
    doc = dict(config=m,phase=phase,launches=[],summary={})
    if phase=="time":
        gold = w.gold(m,pins,proof,fallback)
        doc["proofs"] = dict(check=w.digest(proof),avx2=w.digest(fallback))
    for j,(pair,case,arm) in enumerate(w.schedule(phase)):
        e = dict(pair=pair,case=case,arm=arm,argv=w.command(m,case,arm))
        doc["launches"].append(e)
        if pair:
            t0 = (j+1)*2_000_000_000
            delta = 100_000_000 if arm=="plain" else 55_000_000+pair*10_000_000
            t = [t0+i*delta for i in range(10)]
            t[3] = t[2]
            e.update(exit=0,clock_ns=t,stdout=gold,stderr="")
        else:
            diagnostic(m,e)
    doc["summary"] = w.analyze(doc,pins,proof,fallback)
    return doc


class TestWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.docs = {(k,p):fixture(k,cls.pins,p) for k in w.MODELS for p in ("check","avx2")}
        cls.proof,cls.fallback = (w.encode(cls.docs["q2",p]) for p in ("check","avx2"))
        cls.time = fixture("q2",cls.pins,"time",cls.proof,cls.fallback)

    def bad(self,doc):
        deps = (self.proof,self.fallback) if doc["phase"]=="time" else ()
        with self.assertRaises((ValueError,KeyError)):
            w.validate(w.encode(doc),self.pins,*deps)

    def test_replay_and_inputs(self):
        for doc in self.docs.values():
            self.assertEqual(w.validate(w.encode(doc),self.pins),doc)
            self.assertEqual(doc["summary"]["eight"]["window"]["total"],5*768)
            self.assertEqual(doc["summary"]["tail"]["window"]["total"],2*768)
            self.assertIn(b"PASS ",w.console(doc))
        self.assertEqual(w.validate(w.encode(self.time),self.pins,self.proof,self.fallback),self.time)
        self.assertEqual(len(w.inputs("eight").splitlines()),8)
        self.assertEqual(len(w.inputs("tail").splitlines()),4)

    def test_boundary_and_ceiling(self):
        for n in (1,255,256,257,512,513,2048):
            self.assertEqual(w.credit([8]*n,[8]*n),256*((n-1)//256))
        ids = [{"ids":[k]*513} for k in (1,2,1,2,2,2,1,1)]
        self.assertEqual(w.optimum(ids,"eight"),5*512)
        self.assertEqual(w.optimum(ids,"tail"),6*512)
        self.assertEqual(w.credit([1]*256+[4],[1]*256+[5]),256)

    def test_immutable_inputs(self):
        files = w.table(self.pins)
        prior = w.table(w.GAP.read_bytes())
        for k in (w.DRIVER,"src/desktop/dispatch.cpp","scripts/table_prompts.py","Makefile","tests/extra"):
            with self.subTest(k=k),self.assertRaises(ValueError):
                w.identity(w.ledger(files|{k:"b"*64}))
        for k in w.EDITED:
            with self.assertRaises(ValueError):
                w.identity(w.ledger(files|{k:prior[k]}))
        with self.assertRaises(ValueError):
            w.validate(self.proof+b" ",self.pins)

    def test_ownership_and_scores(self):
        d = self.docs["q2","check"]
        arm = d["launches"][1]
        row = arm["rows"][1]
        for k,v in (("ids",row["ids"]+[80]),("cached",0),("index",0),("template",""),
                    ("answer",row["answer"]|{"response":"different"})):
            with self.subTest(k=k),patch.dict(row,{k:v}):
                self.bad(d)
        for j,tail in enumerate(("0","a"*64,"140")):
            trace = list(row["trace"])
            trace[j] = trace[j].rsplit(" ",1)[0]+" "+tail
            with patch.dict(row,{"trace":trace}):
                self.bad(d)
        for k,v in (("prefix",arm["prefix"][1:]),("stdout",arm["stdout"]+" "),
                    ("rows",arm["rows"][::-1]),("argv",arm["argv"][:-2])):
            with self.subTest(k=k),patch.dict(arm,{k:v}):
                self.bad(d)

    def test_settings(self):
        d = self.docs["q3","avx2"]
        row = d["launches"][2]
        with patch.dict(row,{"markers":self.docs["q3","check"]["launches"][2]["markers"]}):
            self.bad(d)
        for k in ("controls","affinity","slot","flags","probes","extra"):
            with self.subTest(k=k),patch.dict(row["launch"],{k:None}):
                self.bad(d)
        with patch.dict(d["summary"]["tail"],{"eos":4}):
            self.bad(d)

    def test_clock_and_answers(self):
        d = self.time
        row = d["launches"][0]
        clock = row["clock_ns"]
        for k,v in (("clock_ns",clock[:-1]),("clock_ns",clock[::-1]),("pair",0),("exit",1),
                    ("stderr","failure"),("stdout",row["stdout"][:-1]),("arm","window")):
            with self.subTest(k=k),patch.dict(row,{k:v}):
                self.bad(d)
        for k in d["summary"]:
            with self.subTest(k=k),patch.dict(d["summary"][k],{"wins":-1}):
                self.bad(d)

    def test_prerequisites(self):
        for p,f in ((None,None),(self.proof,self.proof),(self.fallback,self.proof),
                    (self.proof,w.encode(self.docs["q3","avx2"]))):
            with self.assertRaises(ValueError):
                w.validate(w.encode(self.time),self.pins,p,f)
        with patch.dict(self.time["proofs"],{"check":"0"*64}):
            self.bad(self.time)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[__file__,*rest])
