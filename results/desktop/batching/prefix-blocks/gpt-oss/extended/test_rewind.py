"""Exercise command archives with public prompts and synthetic scores and clocks."""
from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import unittest
from unittest.mock import patch

import rewind as r


def fixture(pins,phase="check",proof=None,fallback=None):
    timed = phase=="time"
    if timed:
        proof = proof or r.encode(fixture(pins))
        fallback = fallback or r.encode(fixture(pins,"avx2"))
    req = r.reference()[1]
    day,ids = r.prompts(req)
    doc = dict(phase=phase,config=r.config(phase,pins),launches=[],proof_sha256=r.digest(proof) if timed else None,
               fallback_sha256=r.digest(fallback) if timed else None)
    for n,(arm,mode) in enumerate(r.ARMS[phase]):
        rows = []
        for i,tokens in enumerate(ids):
            hit = 512 if i>1 and arm=="extend" else 0
            rows.append(dict(prompt_tokens=len(tokens),prompt_sha256=r.a.digest(tokens),generated=18,
                             cached=hit,evaluated=len(tokens)-hit,output_sha256=r.a.digest([i]*18),
                             text_sha256=r.a.digest([i]),answer=r.r.ANSWERS[i],stop="eos",
                             scores=[] if timed else [r.a.digest([i,j]) for j in range(18)]))
        record = dict(arm=arm,mode=mode,resident=13,metadata=r.metadata(arm,mode,timed,phase=="avx2"),
                      date=day,prefix=r.prefix(ids,rows,arm)[0],inputs=None if timed else deepcopy(req),
                      dense=False,reads=[],rows=rows,stdout=r.output(rows),clocks=None)
        if timed:
            unit = [3,1,2,4,2,4,7,7][n]*10**8
            record["clocks"] = dict(line_ns=[unit*i for i in (1,3,4,5)],whole_ns=6*unit,
                                    prompt_ms=[21.5]*4,predicted_ms=[40.7]*4)
        doc["launches"].append(record)
    doc["summary"] = r.summary(doc)
    return doc


class Trial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check,cls.avx2,cls.timed = (fixture(PINS,key) for key in ("check","avx2","time"))
        cls.refs = tuple(r.encode(doc) for doc in (cls.check,cls.avx2))

    def reject(self,keys,value,phase="check"):
        base = {"check":self.check,"avx2":self.avx2,"time":self.timed}[phase]
        doc = deepcopy(base)
        cursor = doc
        for key in keys[:-1]:
            cursor = cursor[key]
        cursor[keys[-1]] = value
        with self.assertRaises((KeyError,TypeError,ValueError)):
            r.validate(r.encode(doc),PINS,*(self.refs if phase=="time" else ()))

    def test_proof(self):
        for body,ref in zip(self.refs,(self.check,self.avx2),strict=True):
            self.assertEqual(r.validate(body,PINS),ref)
            self.assertEqual(len(r.console(ref).splitlines()),3)
        self.assertTrue(r.gate(*self.refs,PINS))
        s = self.check["summary"]
        self.assertEqual(s["rewinds"],[272,272])
        self.assertEqual(s["cached"],[0,0,512,512])
        self.assertEqual((s["fresh"],s["reused"],s["fp32"]),(2386,1362,72*201088))
        self.assertEqual(self.check["launches"][1]["prefix"][1],"llmcpu prefix blocks 758 767 767 512")

    def test_timing(self):
        self.assertEqual(r.validate(r.encode(self.timed),PINS,*self.refs),self.timed)
        self.assertEqual(len(r.console(self.timed).splitlines()),9)
        s = self.timed["summary"]["metrics"]["whole"]
        self.assertEqual(s["ratios"],[3,2,2,1])
        self.assertEqual((s["paired"],s["wins"]),(2,3))

    def test_history(self):
        self.reject(["launches",0,"inputs",1,"pieces",512,"id"],1)
        self.reject(["launches",0,"inputs",0,"date"],"2026-12-17")
        self.reject(["launches",1,"date"],"2026-12-17")
        self.reject(["launches",1,"prefix",1],"llmcpu prefix blocks 758 767 767 0")
        self.reject(["launches",0,"prefix",2],"llmcpu prefix blocks 758 767 767 512")
        self.reject(["launches",1,"rows",2,"scores",3],"0"*64)

    def test_clock_and_links(self):
        self.reject(["launches",0,"clocks","line_ns",2],100,"time")
        self.reject(["launches",1,"clocks","prompt_ms",2],1e10,"time")
        self.reject(["summary","metrics","first","wins"],0,"time")
        for key in ("proof_sha256","fallback_sha256"):
            self.reject([key],"0"*64,"time")
        with self.assertRaises(ValueError):
            r.validate(r.encode(self.timed),PINS,self.refs[0])
        with self.assertRaises(ValueError):
            r.validate(r.encode(self.timed),PINS,*self.refs[::-1])

    def test_answer_and_work(self):
        for key,val in (("prompt_tokens",768),("generated",3),("stop","limit"),("answer","4"),
                        ("cached",0),("evaluated",767),("output_sha256","3"*64),("text_sha256","4"*64)):
            self.reject(["launches",1,"rows",2,key],val)
        self.reject(["launches",1,"stdout"],"")
        self.reject(["summary","rewinds"],[257,257],"avx2")

    def test_settings(self):
        for tail,val in ((["controls","LLMCPU_PREFIX_REWIND"],"383"),(["slot","llmcpu_prefix_rewind"],"wrong"),
                         (["ops"],[]),(["command"],[]),(["cells"],[2048,2048]),(["masks"],[[0]])):
            self.reject(["launches",1,"metadata",*tail],val)
        self.reject(["launches",0,"metadata","controls","LLMCPU_AVX512"],"1","avx2")
        self.reject(["launches",1,"reads"],["unexpected"])
        self.reject(["launches",0,"resident"],-1)
        self.reject(["launches",1,"arm"],"plain")

    def test_inventory(self):
        m = r.table(PINS)
        for bad in ("Makefile",r.DRIVER,"src/desktop/prefix_oss.inc"):
            altered = dict(m)
            altered[bad] = r.BEFORE.get(bad,"0"*64)
            with self.assertRaises(ValueError):
                r.identity(r.ledger(altered))

    def test_avx2_path(self):
        allowed = self.avx2["launches"][0]["metadata"]["ops"]
        r.instructions(allowed,"avx2")
        for extra in ("llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q4_K AVX-VNNI","llmcpu AVX-512"):
            with self.assertRaises(ValueError):
                r.instructions(allowed+[extra],"avx2")

    def test_capture_trace(self):
        arm = self.check["launches"][1]
        lines = list(arm["metadata"]["ops"])
        tokens = []
        for i,row in enumerate(arm["rows"]):
            if i:
                lines.append(arm["prefix"][i-1])
            tokens.append([i]*row["generated"])
            for j,sha in enumerate(row["scores"]):
                first = int(j==0)
                pos = row["prompt_tokens"]-1+j
                width = row["evaluated"] if first else 1
                lines.extend([f"llmcpu slots view 0 {width} 0 {pos+1-width} {first} 1 {width*first}",
                              f"llmcpu slots scores 0 {pos} {first} {r.WIDTH} {sha}",
                              f"llmcpu delivered {i}"])
        blank = deepcopy(arm)
        for row in blank["rows"]:
            row["scores"] = []
        captured = deepcopy(blank)
        r.r.read_trace(captured,lines,tokens)
        self.assertEqual(captured,arm)
        marker = "llmcpu slots view 0 255 0 512 1 1 255"
        lines[lines.index(marker)] = "llmcpu slots view 0 255 0 256 1 1 255"
        with self.assertRaises(ValueError):
            r.r.read_trace(blank,lines,tokens)

    def test_template_calendar_ids(self):
        # Timestamps are the only part of the native system prompt that is
        # allowed to differ from the pinned earlier template.
        source = deepcopy(self.check["launches"][0]["inputs"])
        for row in source:
            row["date"] = "2026-12-17"
            parts = row["pieces"]
            self.assertEqual(parts[35]["piece"],"16")
            parts[35] = dict(piece="17",id=190123)
        self.assertEqual(r.prompts(source)[0],"2026-12-17")
        source[2]["pieces"][36]["id"] = 190124
        with self.assertRaises(ValueError):
            r.prompts(source)

    def test_day_guard(self):
        with patch.object(r,"datetime") as clock:
            clock.now.return_value = datetime(2026,12,16,23,59,1,tzinfo=timezone.utc)
            r.calendar("2026-12-16",30)
            with self.assertRaises(ValueError):
                r.calendar("2026-12-16",300)
            with self.assertRaises(ValueError):
                r.calendar("2026-12-15",0)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
