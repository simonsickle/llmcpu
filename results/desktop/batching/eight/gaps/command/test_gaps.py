"""Offline mutations using archived score data and synthetic launch settings and clocks."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import gaps as g


def fixture(key,phase,normal=None,fallback=None):
    m = g.config(key,PINS,phase)
    old = g.v.read(gzip.decompress((g.OLD/f"natural/raw/gapchat62-{key}-scores.json.gz").read_bytes()))
    templates = {e["arm"]:e for e in old["launches"]}
    doc = dict(config=m,phase=phase,dispatch=[],launches=[],summary=old["result"])
    for pair,arm,_ in g.schedule(m):
        e = deepcopy(templates[arm])
        e.update(flags=g.flags(arm),controls=g.controls(m,arm,pair))
        if m["avx2"]:
            e["kernels"] = ["llmcpu Q4_K raw GEMV AVX2","llmcpu greedy AVX2"]
        if pair:
            del e["delivered"],e["trace"]
            e.update(submitted=g.q.tasks(pair),pair=pair)
            rows = {r["case"]:r for r in e["rows"]}
            e["rows"] = [rows[k] for k in e["submitted"]]
            for i,r in enumerate(e["rows"]):
                a = (i+1)*10**8
                r.update(slot=i%8,clock_ns=[a,a+(5 if arm=="pool8" else 4)*10**8])
            e["wall_ns"] = e["rows"][-1]["clock_ns"][-1]
        doc["launches"].append(e)
        doc["dispatch"].append(g.dispatch(m,arm))
    if m["pairs"]:
        doc["proofs"] = dict(check=g.digest(normal),avx2=g.digest(fallback))
        inputs,_,gold,_ = g.reference(key)
        with patch.object(g.q,"rows",g.production_rows()):
            doc["summary"] = g.q.summary(doc["launches"],m,inputs,gold,m["pairs"])
    return doc


class Evidence(unittest.TestCase):
    def test_source_inventory(self):
        files = g.table(PINS)
        g.identity(PINS)
        for key in g.CSV_FILES:
            with self.subTest(key=key), self.assertRaises(ValueError):
                g.identity(g.ledger(files|{key:"0"*64}))
        swapped = files.copy()
        swapped["src/unexpected.cpp"] = swapped.pop("Makefile")
        missing = {k:h for k,h in files.items() if k not in g.CSV_FILES}
        for bad in (swapped,files|{"src/unexpected.cpp":"0"*64},missing):
            with self.assertRaises(ValueError):
                g.identity(g.ledger(bad))

    @classmethod
    def setUpClass(cls):
        cls.normal = g.encode(fixture("q3","check"))
        cls.fallback = g.encode(fixture("q3","avx2"))
        cls.timing = g.encode(fixture("q3","time",cls.normal,cls.fallback))

    def test_anchors(self):
        for key,prompt,tokens,fp in (("q3",764,336,58343424),("granite",687,309,18334815)):
            doc = g.validate(g.encode(fixture(key,"check")),PINS)
            self.assertEqual(len(g.console(doc).splitlines()),4)
            for arm in g.c.ARMS:
                stats = doc["summary"][arm]
                self.assertEqual([stats[k] for k in ("prompt","tokens","fp32","eos","probes")],
                                 [prompt,tokens,fp,14,16])

    def test_slot_and_isa(self):
        for change in ("policy","slot","marker","cli","status","control","flags","isa","affinity"):
            doc = g.v.read(self.fallback)
            e,r = doc["launches"][-1],doc["dispatch"][-1]
            if change=="policy": r["slots"][7].pop("llmcpu_slot_policy")
            if change=="slot": r["slots"][1]["llmcpu_slot_gaps"] = "rows-v2"
            if change=="marker": r["indexed"] = 0
            if change=="cli": r["cli"].remove("--slot-gaps")
            if change=="status": r["stderr"] = []
            if change=="control": e["controls"].pop("LLMCPU_SLOT_GAPS")
            if change=="flags": e["flags"][-1] = "--cache-prompt"
            if change=="isa": e["kernels"].insert(0,"llmcpu Q4_K AVX-512 VNNI")
            if change=="affinity": r["affinity"].pop()
            with self.subTest(change=change),self.assertRaises(ValueError):
                g.validate(g.encode(doc),PINS)

    def test_fp32_and_answers(self):
        for raw,index in ((self.normal,0),(self.normal,2),(self.fallback,1)):
            doc = g.v.read(raw)
            trace = doc["launches"][index]["trace"]
            j = next(i for i,s in enumerate(trace) if s.startswith("llmcpu slots scores "))
            trace[j] = trace[j][:-64]+"0"*64
            with self.assertRaises(ValueError):
                g.validate(g.encode(doc),PINS)
        doc = g.v.read(self.normal)
        for e in doc["launches"]:
            e["rows"][0]["text_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            g.validate(g.encode(doc),PINS)

    def test_time(self):
        doc = g.validate(self.timing,PINS,self.normal,self.fallback)
        self.assertEqual(doc["summary"]["wall_s"]["wins"],6)
        for first,second in ((None,None),(self.normal,None),(self.fallback,self.normal),
                             (self.normal,g.encode(fixture("granite","avx2")))):
            with self.assertRaises(ValueError):
                g.validate(self.timing,PINS,first,second)
        for change in ("clock","marker","instrument","summary","pair","token","proof"):
            doc = g.v.read(self.timing)
            entry = doc["launches"][1]
            if change=="clock": entry["rows"][0]["clock_ns"] = [5,3]
            if change=="marker": doc["dispatch"][1]["indexed"] = 0
            if change=="instrument": entry["controls"]["LLMCPU_TEST_IDS"] = "1"
            if change=="summary": doc["summary"]["wall_s"]["wins"] = 0
            if change=="pair": entry["pair"] = 4
            if change=="token": entry["rows"][0]["tokens"][0] += 1
            if change=="proof": doc["proofs"]["avx2"] = "a"*64
            with self.subTest(change=change),self.assertRaises(ValueError):
                g.validate(g.encode(doc),PINS,self.normal,self.fallback)

    def test_manifest(self):
        for key in (g.DRIVER,g.q.CHAT,g.BINARY,"scripts/local.py"):
            table = g.table(PINS)
            table[key] = "0"*64
            with self.subTest(key=key),self.assertRaises(ValueError):
                g.validate(self.normal,g.ledger(table))
        with self.assertRaises(ValueError):
            g.identity(PINS+PINS)
        with self.assertRaises(ValueError):
            g.validate(b'{"phase":"check",'+self.normal[1:],PINS)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
