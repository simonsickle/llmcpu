"""Exercise model-free checks for the mapped Qwen one-shot commands."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest

import decode as d


def trace(n):
    lines = []
    for i,token in enumerate((287,1234,151645)):
        first = int(i==0)
        pos = n+i-1
        lines.extend([f"llmcpu slots view 0 {n if first else 1} 0 {0 if first else pos} {first} 1 {n if first else 0}",
                      f"llmcpu slots scores 0 {pos} {first} {d.WIDTH} {pos:064x}",
                      f"llmcpu delivered {token}"])
    return lines


def fixture(pins,key,phase,proof=None,fallback=None):
    m = d.config(key,pins,phase)
    doc = dict(config=m,phase=phase,launches=[],summary={})
    if phase=="time":
        doc["proofs"] = dict(check=d.digest(proof),avx2=d.digest(fallback))
    for i,(pair,case,arm) in enumerate(d.schedule(phase)):
        text = "A cache." if case=="cache" else "Visit on Thursday."
        row = dict(pair=pair,case=case,arm=arm,argv=d.command(m,case,arm),stdout=text+"\n")
        doc["launches"].append(row)
        lines = d.status(m,case,arm)
        if pair:
            start = 1000000000*(i+1)
            dt = ((7,1,2,3) if arm=="plain" else (2,2,1,5))[pair-1]*1000000
            stderr = ["First output 0.00s, first visible text 0.00s, finished 0.01s, 100.00 tokens/s",
                      "From launch to visible text 0.00s, to completed answer 0.01s (0.00s loading, mapped)",*lines]
            row.update(clock_ns=[start,start+dt,start+dt+1000000],exit=0,stderr="\n".join(stderr)+"\n")
            continue
        n = 52 if case=="cache" else 272
        isa = "AVX2" if m["avx2"] else "AVX-512 VNNI"
        logs = ["llmcpu greedy AVX2","llmcpu Q4_K raw GEMV "+isa,
                "llmcpu Q4_K tiled "+isa+" 128x256 fma tail 2"]
        if arm=="tuned" and not m["avx2"]:
            logs.append(d.g.MARKER)
            if case=="brief" and key=="q3":
                logs.extend(d.ATTENTION)
        row.update(**d.contract(m,arm),probes=d.probes(m),status=lines,evidence=logs+trace(n),
                   affinity=list(d.CPUS),turns=[dict(prompt=n,cached=0,predicted=3,finish="stop",text=text)])
    doc["summary"] = d.analyze(doc,pins,proof,fallback)
    return doc


class Commands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal = fixture(PINS,"q3","check")
        cls.limited = fixture(PINS,"q3","avx2")
        cls.refs = d.encode(cls.normal),d.encode(cls.limited)
        cls.timed = fixture(PINS,"q3","time",*cls.refs)

    def denied(self,doc,*refs):
        with self.assertRaises(ValueError):
            d.validate(d.encode(doc),PINS,*refs)

    def test_inventory(self):
        files = d.table(PINS)
        changed = files.copy()
        changed["src/unexpected.cpp"] = changed.pop("Makefile")
        cases = [changed,files|{"tests/extra":"0"*64},files|{d.DRIVER:"0"*64},
                 {k:v for k,v in files.items() if k!="src/desktop/gap_plan.hpp"}]
        cases.extend(files|{k:"0"*64} for k in d.CSV_FILES)
        for bad in cases:
            with self.assertRaises(ValueError):
                d.identity(d.ledger(bad))

    def test_roundtrip_and_metrics(self):
        for key in d.MODELS:
            proofs = []
            for phase in ("check","avx2","time"):
                refs = proofs if phase=="time" else ()
                doc = fixture(PINS,key,phase,*refs)
                raw = d.encode(doc)
                self.assertEqual(d.validate(raw,PINS,*refs),doc)
                self.assertTrue(d.console(doc).endswith(("PASS "+d.digest(raw)+"\n").encode()))
                if phase!="time":
                    proofs.append(raw)
                    self.assertEqual(doc["summary"]["brief"]["fp32"],455808)
                else:
                    m = doc["summary"]["cache"]["first_ms"]
                    self.assertEqual(m["wins"],2)
                    self.assertEqual(m["ratios"],[3.5,.5,2.,.6])
                    self.assertAlmostEqual(m["paired"],1.3)
                    self.assertAlmostEqual(m["plain_first"],2.05)
                    self.assertAlmostEqual(m["tuned_first"],1.25)
                    self.assertAlmostEqual(m["combined"],1.3)

    def test_commands_and_operators(self):
        for field,value in (("flags",[]),("argv",["scripts/local.py"]),("affinity",[0,1,2]),("probes",{}),
                            ("controls",{}),("status",[]),("stdout","A new answer\n")):
            doc = deepcopy(self.normal)
            doc["launches"][1][field] = value
            self.denied(doc)
        for record,index,marker in ((self.normal,1,d.g.MARKER),(self.normal,3,d.ATTENTION[1]),
                                    (self.limited,1,"llmcpu Q4_K raw GEMV AVX2")):
            doc = deepcopy(record)
            doc["launches"][index]["evidence"].remove(marker)
            self.denied(doc)
        for record,index in ((self.normal,0),(self.limited,1)):
            doc = deepcopy(record)
            doc["launches"][index]["evidence"].append(d.g.MARKER)
            self.denied(doc)

    def test_scores_and_answers(self):
        for index in (-1,-2,-3):
            doc = deepcopy(self.normal)
            logs = doc["launches"][1]["evidence"]
            logs[index] = logs[index].rsplit(" ",1)[0]+" "+("f"*64 if index==-2 else "12")
            self.denied(doc)
        for key,value in (("cached",1),("predicted",1),("finish","length"),("prompt",174),("text","Other")):
            doc = deepcopy(self.normal)
            doc["launches"][1]["turns"][0][key] = value
            self.denied(doc)

    def test_controls(self):
        self.denied(self.timed)
        self.denied(self.timed,*self.refs[::-1])
        self.denied(self.timed,self.refs[0],self.refs[0])
        self.denied(self.timed,d.encode(fixture(PINS,"q2","check")),self.refs[1])
        doc = deepcopy(self.timed)
        doc["proofs"]["avx2"] = "0"*64
        self.denied(doc,*self.refs)
        self.denied(self.normal,*self.refs)

    def test_order_and_clock(self):
        for field,value in (("clock_ns",[0,1,2]),("clock_ns",[1,3,2]),("pair",True),
                            ("stdout","Wrong\n"),("exit",False),("case","brief")):
            doc = deepcopy(self.timed)
            doc["launches"][0][field] = value
            self.denied(doc,*self.refs)
        for edit in ("order","missing","extra","overlap","time","summary"):
            doc = deepcopy(self.timed)
            rows = doc["launches"]
            if edit=="order":
                rows[0],rows[1] = rows[1],rows[0]
            if edit=="missing":
                rows.pop()
            if edit=="extra":
                rows.append(rows[0])
            if edit=="overlap":
                rows[1]["clock_ns"][0] = rows[0]["clock_ns"][2]
            if edit=="time":
                rows[0]["clock_ns"][2] += 100000
            if edit=="summary":
                doc["summary"]["cache"]["whole_ms"]["wins"] = 42
            self.denied(doc,*self.refs)

    def test_timed_status(self):
        for bad in ("LLMCPU_RESULT {}\n",d.LIMIT+"\n","Reused 100 prompt tokens.\n"):
            doc = deepcopy(self.timed)
            doc["launches"][0]["stderr"] += bad
            self.denied(doc,*self.refs)
        doc = deepcopy(self.timed)
        doc["launches"][1]["stderr"] = doc["launches"][0]["stderr"]
        self.denied(doc,*self.refs)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
