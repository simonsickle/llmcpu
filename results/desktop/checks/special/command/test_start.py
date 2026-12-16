"""Replay the actual prior Paris decisions with synthetic index markers and paired clocks."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest

import start as s


def generate(tag,phase,pins,proof=None,fallback=None):
    m = s.config(tag,pins,phase)
    doc = dict(config=m,phase=phase,launches=[],summary={})
    if phase=="time":
        doc["proofs"] = dict(check=s.digest(proof),avx2=s.digest(fallback))
    for i,(pair,case,arm) in enumerate(s.schedule(phase)):
        row = s.request(m,pair,case,arm)
        doc["launches"].append(row)
        if not pair:
            old = deepcopy(s.historical(tag,phase)[0])
            if arm=="index":
                old["evidence"].insert(0,s.MARK)
            old.update(arm=arm,**s.contract(m,arm))
            row.update(old)
            continue
        duration = (2 if pair%4 in (0,1) else 4) if arm=="plain" else 1
        start = (i+1)*10_000_000_000
        first = start+duration*10**9
        lines = ["First output 0.10s, first visible text 0.10s, finished 0.20s, 10.00 tokens/s",
                 f"From launch to visible text 0.50s, to completed answer 0.60s (0.40s loading, {m['weights']})"]
        row.update(clock_ns=[start,first,first+10**8],stderr="\n".join(lines+s.q.status(m))+"\n",exit=0,
                   usage=dict(utime=0.2,stime=0.1,minflt=duration*100,majflt=0,inblock=0,nvcsw=2,nivcsw=3),
                   stdout="Paris\n",markers=s.expected_markers(m,arm),**s.contract(m,arm))
    doc["summary"] = s.analyze(doc,pins,proof,fallback)
    return s.encode(doc)


class Commands(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = [generate("small",phase,PINS) for phase in ("check","avx2")]
        cls.normal = s.validate(cls.refs[0],PINS)
        cls.clocks = s.validate(generate("small","time",PINS,*cls.refs),PINS,*cls.refs)

    def test_profiles(self):
        for tag in s.MODELS:
            refs = []
            for phase in ("check","avx2","time"):
                args = refs if phase=="time" else ()
                raw = generate(tag,phase,PINS,*args)
                doc = s.validate(raw,PINS,*args)
                self.assertTrue(s.console(doc).endswith(("PASS "+s.digest(raw)+"\n").encode()))
                if not args:
                    refs.append(raw)
                    turn, = doc["summary"][s.CASE]["turns"]
                    self.assertEqual((turn["text"],turn["finish"],turn["fp32"]),("Paris","stop",303872))
                self.assertEqual(len(doc["launches"]),16 if args else 2)
                for row in doc["launches"]:
                    plain = row["arm"]=="plain"
                    self.assertEqual(row["env"],{})
                    self.assertEqual(row["controls"].get(s.OPTION),"0" if plain else None)
                    self.assertEqual(row["controls"]["LLMCPU_KV_PAGES"],"1")
                    self.assertEqual("--tuned-ops" in row["argv"],tag in ("q2","q3"))
                    self.assertNotIn("--mask",row["argv"])
                    self.assertEqual(row["markers" if args else "evidence"].count(s.MARK),int(not plain))
                    if not args:
                        delivered = [int(x.split()[-1]) for x in row["evidence"] if x.startswith("llmcpu delivered ")]
                        self.assertEqual(delivered,[59604,151645])
            metric = doc["summary"][s.CASE]["first_ms"]
            self.assertEqual((metric["plain_first"],metric["index_first"],metric["paired"]),(2,4,3))
            self.assertEqual((metric["wins"],metric["ratios"]),(8,[2,4,4,2]*2))

    def test_diagnostics(self):
        for field,value in (("argv",[]),("env",{s.OPTION:"0"}),("flags",[]),("controls",{}),
                            ("affinity",[1]),("probes",{}),("status",[]),("vmhwm_kib",[0])):
            with self.subTest(field=field),self.assertRaises(ValueError):
                doc = deepcopy(self.normal)
                doc["launches"][1][field] = value
                s.analyze(doc,PINS)
        for tag in s.MODELS:
            doc = s.validate(generate(tag,"check",PINS),PINS)
            for prefix in ("llmcpu slots scores ","llmcpu delivered ","llmcpu KV pages ",s.MARK):
                with self.subTest(tag=tag,marker=prefix), self.assertRaises(ValueError):
                    bad = deepcopy(doc)
                    lines = bad["launches"][1]["evidence"]
                    lines.remove(next(x for x in lines if x.startswith(prefix)))
                    s.analyze(bad,PINS)

    def test_proofs_and_clocks(self):
        for proof in (self.refs[::-1],[self.refs[0],None],[generate("q2","check",PINS),self.refs[1]]):
            with self.assertRaises(ValueError):
                s.analyze(self.clocks,PINS,*proof)
        for field,value in (("pair",2),("exit",1),("stdout","Other\n"),("clock_ns",[1,2,3]),("usage",{}),
                            ("markers",[]),("controls",{}),("flags",[]),
                            ("stderr",self.clocks["launches"][1]["stderr"].replace("repack","mapped"))):
            with self.subTest(field=field),self.assertRaises(ValueError):
                doc = deepcopy(self.clocks)
                doc["launches"][1][field] = value
                s.analyze(doc,PINS,*self.refs)
        doc = deepcopy(self.clocks)
        doc["summary"][s.CASE]["first_ms"]["paired"] = 1
        with self.assertRaises(ValueError):
            s.validate(s.encode(doc),PINS,*self.refs)

    def test_consistently_wrong(self):
        for field in ("evidence","markers"):
            doc = deepcopy(self.normal if field=="evidence" else self.clocks)
            args = () if field=="evidence" else self.refs
            for launch in doc["launches"]:
                launch[field].append(s.MARK)
            with self.assertRaises(ValueError):
                s.analyze(doc,PINS,*args)
        doc = deepcopy(self.normal)
        for row in doc["launches"]:
            seq = row["evidence"]
            i = next(i for i,v in enumerate(seq) if v.startswith("llmcpu slots scores "))
            seq[i] = seq[i][:-64]+"c"*64
        with self.assertRaises(ValueError):
            s.analyze(doc,PINS)

    def test_pins(self):
        for key in (s.DRIVER,"src/desktop/vocab.hpp","scripts/local.py"):
            bad = s.table(PINS)
            bad[key] = "0"*64
            with self.assertRaises(ValueError):
                s.identity(s.ledger(bad))


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
