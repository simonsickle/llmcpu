"""Synthetic checks of the launch selection, score proofs and paired clocks."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest

import quick as q


def evidence(tag,m,case,arm,n):
    lines = ["llmcpu greedy AVX2"]
    if tag in ("small","four"):
        lines.append("llmcpu Q8_0 GEMV "+("AVX2-FMA" if m["avx2"] else "AVX-512 VNNI"))
    else:
        isa = "AVX2" if m["avx2"] else "AVX-512 VNNI"
        lines += ["llmcpu Q4_K raw GEMV "+isa,"llmcpu Q4_K tiled "+isa+" 128x256 fma tail 2"]
        if not m["avx2"]:
            lines.append(q.g.MARKER)
    if arm=="pages":
        extent = {"small":448,"four":448,"q2":112,"q3":576}[tag]
        size = (extent<<20)*(2 if case=="short8192" else 1)
        lines += [f"llmcpu KV pages mapped {size} bytes"]+[f"llmcpu KV pages cleared {size} bytes"]*2
    for i,tok in enumerate((8979,151645)):
        pp,pos = int(i==0),n+i-1
        lines.extend((f"llmcpu slots view 0 {n if pp else 1} 0 {0 if pp else pos} {pp} 1 {n*pp}",
                      f"llmcpu slots scores 0 {pos} {pp} 151936 {pos:064x}",f"llmcpu delivered {tok}"))
    return lines


def generate(tag,phase,pins,proof=None,fallback=None):
    m = q.config(tag,pins,phase)
    doc = dict(config=m,phase=phase,launches=[],summary={})
    if phase=="time":
        doc["proofs"] = dict(check=q.digest(proof),avx2=q.digest(fallback))
    for i,(pair,case,arm) in enumerate(q.schedule(phase)):
        row = q.request(m,pair,case,arm)
        doc["launches"].append(row)
        text = "A CPU cache." if case=="cache" else "Paris"
        row["stdout"] = text+"\n"
        if not pair:
            n = 33 if case=="cache" else 26
            turn = dict(prompt=n,predicted=2,cached=0,finish="stop",text=text)
            row.update(**q.contract(m,case,arm),probes=q.chat.probes(m),affinity=m["cpus"],turns=[turn],
                       evidence=evidence(tag,m,case,arm,n),status=q.status(m),vmhwm_kib=[5000 if arm=="pages" else 7000])
            continue
        duration = (2 if pair%4 in (0,1) else 4) if arm=="plain" else 1
        start = (i+1)*10_000_000_000
        first = start+duration*10**9
        lines = ["First output 0.10s, first visible text 0.10s, finished 0.20s, 10.00 tokens/s",
                 f"From launch to visible text 0.50s, to completed answer 0.60s (0.40s loading, {m['weights']})"]
        row.update(clock_ns=[start,first,first+10**8],stderr="\n".join(lines+q.status(m))+"\n",exit=0,
                   usage=dict(utime=0.2,stime=0.1,minflt=duration*100,majflt=0,inblock=0,nvcsw=2,nivcsw=3))
    doc["summary"] = q.analyze(doc,pins,proof,fallback)
    return q.encode(doc)


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = [generate("small",k,PINS) for k in ("check","avx2")]
        cls.normal = q.validate(cls.refs[0],PINS)
        cls.clocks = q.validate(generate("small","time",PINS,*cls.refs),PINS,*cls.refs)

    def test_profiles(self):
        for tag in q.MODELS:
            refs = []
            for phase in ("check","avx2","time"):
                args = refs if phase=="time" else ()
                raw = generate(tag,phase,PINS,*args)
                doc = q.validate(raw,PINS,*args)
                self.assertTrue(q.console(doc).endswith(("PASS "+q.digest(raw)+"\n").encode()))
                if not args:
                    refs.append(raw)
                self.assertEqual(len(doc["launches"]),40 if args else 6)
                for row in doc["launches"]:
                    plain = row["arm"]=="plain"
                    self.assertEqual(row["env"],{"LLMCPU_KV_PAGES":"0"} if plain else {})
                    self.assertEqual("--tuned-ops" in row["argv"],plain or tag in ("q2","q3"))
                    self.assertNotIn("--mask",row["argv"])
                    self.assertLessEqual(len(row["argv"][2].encode()),128)
            for case,times in doc["summary"].items():
                metric = times["first_ms"]
                count = 4 if case=="cache" else 8
                self.assertEqual((metric["plain_first"],metric["pages_first"],metric["paired"]),(2,4,3))
                self.assertEqual((metric["wins"],metric["ratios"]),(count,[2,4,4,2]*(count//4)))

    def test_diagnostics(self):
        for field,value in (("argv",[]),("env",{"LLMCPU_KV_PAGES":"1"}),("flags",[]),("controls",{}),
                            ("affinity",[1]),("probes",{}),("status",[]),("vmhwm_kib",[0])):
            with self.subTest(field=field),self.assertRaises(ValueError):
                doc = deepcopy(self.normal)
                doc["launches"][1][field] = value
                q.analyze(doc,PINS)
        for i in (1,2,3,-3,-2,-1):
            with self.subTest(index=i),self.assertRaises(ValueError):
                doc = deepcopy(self.normal)
                doc["launches"][1]["evidence"][i] += "1"
                q.analyze(doc,PINS)
        for tag in ("q2","q3"):
            doc = q.validate(generate(tag,"check",PINS),PINS)
            doc["launches"][1]["evidence"].remove(q.g.MARKER)
            with self.assertRaises(ValueError):
                q.analyze(doc,PINS)

    def test_binding_and_clocks(self):
        for proof in (self.refs[::-1],[self.refs[0],None],[generate("four","check",PINS),self.refs[1]]):
            with self.assertRaises(ValueError):
                q.analyze(self.clocks,PINS,*proof)
        for field,value in (("pair",2),("exit",1),("stdout","Other\n"),("clock_ns",[1,2,3]),("usage",{}),
                            ("stderr",self.clocks["launches"][1]["stderr"].replace("repack","mapped"))):
            with self.subTest(field=field),self.assertRaises(ValueError):
                doc = deepcopy(self.clocks)
                doc["launches"][1][field] = value
                q.analyze(doc,PINS,*self.refs)
        doc = deepcopy(self.clocks)
        doc["summary"]["cache"]["first_ms"]["paired"] = 1
        with self.assertRaises(ValueError):
            q.validate(q.encode(doc),PINS,*self.refs)

    def test_pins(self):
        for key in (q.DRIVER,"src/desktop/kv_pages.hpp"):
            bad = q.table(PINS)
            bad[key] = "0"*64
            with self.assertRaises(ValueError):
                q.identity(q.ledger(bad))


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
