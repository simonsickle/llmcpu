"""Exercise complete diagnostic traces and paired clock validation without weights."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import chat as c


def example(n,cache,text,evidence):
    pos = cache
    while pos<cache+n:
        w = min(2048,cache+n-pos)
        out = int(pos+w==cache+n)
        evidence.append(f"llmcpu slots view 0 {w} 0 {pos} 1 {out} {w}")
        pos += w
    for i in range(3):
        if i:
            evidence.append(f"llmcpu slots view 0 1 0 {pos} 0 1 0")
            pos += 1
        evidence.extend([f"llmcpu slots scores 0 {pos-1} {int(i==0)} {c.WIDTH} {i+pos:064x}",
                         f"llmcpu delivered {i+9}"])
    return dict(prompt=n,cached=cache,predicted=3,finish="stop",text=text)


def fixture(pins,threads,phase,proof=None,fallback=None):
    m = c.config(threads,pins,phase)
    doc = dict(config=m,phase=phase,launches=[],summary={})
    if phase=="time":
        doc["proofs"] = dict(check=c.digest(proof),avx2=c.digest(fallback))
    for i,(pair,case,arm) in enumerate(c.schedule(phase)):
        row = dict(pair=pair,case=case,arm=arm,argv=c.command(m,case,arm))
        doc["launches"].append(row)
        text = "Paris" if case=="short" else "Upload 0%, mixed 50%, compute 100%."
        status = c.status(m,case,arm)
        if pair:
            start = 1000000000*(i+1)
            duration = ((7,1,2,3) if arm=="plain" else (2,2,1,5))[pair-1]*1000000
            err = ["From launch to visible text 0.00s, to completed answer 0.01s (0.00s loading, repack)",*status]
            row.update(clock_ns=[start,start+duration,start+duration+100000],stdout=text+"\n",
                       stderr="\n".join(err)+"\n",exit=0)
            continue
        evidence = ["llmcpu Q8_0 GEMV "+("AVX2-FMA" if m["avx2"] else "AVX-512 VNNI")]
        if c.active(m,case,arm):
            evidence.extend(c.MARKS)
        turns = [example(23 if case=="short" else 2791,0,text,evidence)]
        stdout = text+"\n"
        if case=="follow":
            turns.append(example(32,2793,"Compute",evidence))
            stdout = "> "+stdout+"> Compute\n> "
        row.update(controls=c.controls(m,case,arm),flags=c.flags(m,case),probes=c.probes(m),
                   evidence=evidence,turns=turns,stdout=stdout,status=status)
    doc["summary"] = c.analyze(doc,pins,proof,fallback)
    return doc


class Chats(unittest.TestCase):
    def test_source_inventory(self):
        files = c.table(PINS)
        c.identity(PINS)
        for key in c.CSV_FILES:
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.identity(c.ledger(files|{key:"0"*64}))
        swapped = files.copy()
        swapped["src/unexpected.cpp"] = swapped.pop("Makefile")
        missing = {k:h for k,h in files.items() if k not in c.CSV_FILES}
        for bad in (swapped,files|{"src/unexpected.cpp":"0"*64},missing):
            with self.assertRaises(ValueError):
                c.identity(c.ledger(bad))

    @classmethod
    def setUpClass(cls):
        cls.normal = fixture(PINS,3,"check")
        cls.restricted = fixture(PINS,3,"avx2")
        cls.deps = c.encode(cls.normal),c.encode(cls.restricted)
        cls.timed = fixture(PINS,3,"time",*cls.deps)

    def reject(self,doc,*deps):
        with self.assertRaises((ValueError,KeyError,TypeError)):
            c.validate(c.encode(doc),PINS,*deps)

    def test_full_controls(self):
        for n in c.CPUS:
            raw = [c.encode(fixture(PINS,n,p)) for p in ("check","avx2")]
            for payload in raw:
                claims = c.validate(payload,PINS)["summary"]
                self.assertEqual(claims["follow"]["fp32"],6*c.WIDTH)
                self.assertEqual(claims["article"]["turns"][0]["cached"],0)
            cmd = fixture(PINS,n,"time",*raw)
            rep = c.validate(c.encode(cmd),PINS,*raw)
            self.assertEqual(len(rep["launches"]),16)
            stats = rep["summary"]["article"]["first_ms"]
            self.assertEqual(stats["ratios"],[3.5,0.5,2.0,0.6])
            self.assertEqual(stats["plain_first"],2.05)
            self.assertEqual(stats["auto_first"],1.25)
            self.assertEqual(stats["paired"],1.3)
            self.assertEqual(stats["plain"],2.5)
            self.assertEqual(stats["auto"],2)
            self.assertEqual(stats["wins"],2)

    def test_source_controls(self):
        pins = c.table(PINS)
        for name in ("scripts/local.py",c.BINARY,c.DRIVER):
            with self.subTest(name=name), self.assertRaises(ValueError):
                c.validate(self.deps[0],c.ledger(pins|{name:"3"*64}))
        with self.assertRaises(ValueError):
            c.table(PINS+PINS.splitlines(keepends=True)[0])
        with self.assertRaises(ValueError):
            c.validate(b'{"phase":"check",'+self.deps[0][1:],PINS)

    def test_changed_work_or_profile(self):
        for i,mutate in [
            (1,lambda r:r["probes"].update(LLMCPU_AVX512="0")),
            (2,lambda r:r["flags"].append("--no-repack")),
            (3,lambda r:r["argv"].append("--tuned-ops")),
            (3,lambda r:r["controls"].pop("LLMCPU_FA512_PACK")),
            (4,lambda r:r["status"].clear()),
            (4,lambda r:r["turns"][0].update(finish="length")),
            (5,lambda r:r["turns"][1].update(cached=0)),
            (6,lambda r:r.update(stdout="different\n")),
            (6,lambda r:r["turns"].pop()),
        ]:
            doc = deepcopy(self.normal)
            mutate(doc["launches"][i])
            self.reject(doc)

    def test_changed_dispatch_or_trace(self):
        for rec,i,mutate in [
            (self.restricted,2,lambda e:e.extend(c.MARKS)),
            (self.normal,3,lambda e:e.remove(c.MARKS[-1])),
            (self.normal,3,lambda e:e.append("llmcpu profile 0 weights=1")),
            (self.normal,3,lambda e:e.pop(-1)),
            (self.normal,3,lambda e:e.__setitem__(-1,"llmcpu delivered 500")),
            (self.normal,3,lambda e:e.__setitem__(-2,e[-2][:-64]+"0"*64)),
            (self.normal,3,lambda e:e.__setitem__(-3,"llmcpu slots view 0 1 0 4 0 1 0")),
            (self.normal,3,lambda e:e.__setitem__(-2,e[-2].replace(str(c.WIDTH),"1024"))),
            (self.normal,5,lambda e:e.append("llmcpu delivered 123")),
        ]:
            doc = deepcopy(rec)
            mutate(doc["launches"][i]["evidence"])
            self.reject(doc)

    def test_timing_rejections(self):
        self.reject(self.timed,*reversed(self.deps))
        wrong = c.encode(fixture(PINS,4,"avx2"))
        self.reject(self.timed,self.deps[0],wrong)
        for mutate in [
            lambda d:d["proofs"].update(check="0"*64),
            lambda d:d["summary"]["short"]["whole_ms"].update(wins=4),
            lambda d:d["launches"].reverse(),
            lambda d:d["launches"].pop(),
            lambda d:d["launches"][2].update(stdout="wrong\n"),
            lambda d:d["launches"][3].update(stderr=""),
            lambda d:d["launches"][5].update(exit=1),
            lambda d:d["launches"][7].update(clock_ns=[1,2,3]),
            lambda d:d["launches"][8].update(pair=5),
        ]:
            doc = deepcopy(self.timed)
            mutate(doc)
            self.reject(doc,*self.deps)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--pins",type=Path,required=True)
    args,rest = p.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
