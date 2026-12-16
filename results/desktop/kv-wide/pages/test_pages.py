"""Replay Qwen3 probes and reject invalid pages, scores, timing and launch records offline."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from statistics import median
import unittest

import pages as p


def fixture(pins,phase,proof=None,fallback=None):
    m = p.config(phase,pins)
    doc = dict(config=m,phase=phase,launches=[],summary={})
    if phase=="time":
        doc["proofs"] = dict(check=p.digest(proof),avx2=p.digest(fallback))
    base = p.parent("check" if phase=="time" else phase)
    for i,(pair,case,arm) in enumerate(p.schedule(phase)):
        k = p.kind(case)
        row = dict(pair=pair,case=case,arm=arm,argv=p.command(m,case))
        doc["launches"].append(row)
        src = next(r for r in base["launches"] if r["case"]==k and r["arm"]=="auto")
        if not pair:
            for key in ("turns","evidence","stdout","status","probes"):
                row[key] = deepcopy(src[key])
            peak = 1250000 if arm=="pages" else 1750000
            row.update(flags=p.flags(m,case),controls=p.controls(m,case,arm),
                       vmhwm_kib=[peak+j for j in range(len(row["turns"]))])
            if arm=="pages":
                n = p.CONTEXTS[case]*114688
                row["evidence"][:0] = [f"llmcpu KV pages mapped {n} bytes"]+[
                    f"llmcpu KV pages cleared {n} bytes"]*(1 if k=="follow" else 2)
            continue
        start = 10**10*(i+1)
        setup = ((400,300,250,450) if arm=="plain" else (200,350,300,300))[(pair-1)%4]
        t = start+(setup+300)*10**6+i
        lines = ["First output 0.10s, first visible text 0.10s, finished 0.20s, 21.39 tokens/s",
                 f"From launch to visible text {(setup+100)/1000:.2f}s, to completed answer "
                 f"{(setup+200)/1000:.2f}s ({setup/1000:.2f}s loading, repack)",*src["status"]]
        row.update(clock_ns=[start,t,t+140000000],stdout=src["stdout"],stderr="\n".join(lines)+"\n",
                   exit=0,usage=dict(utime=.6,stime=setup/2000,minflt=setup*300,majflt=0,
                                     inblock=0,nvcsw=2,nivcsw=1))
    doc["summary"] = p.analyze(doc,pins,proof,fallback)
    return doc


class Pages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal = fixture(PINS,"check")
        cls.avx2 = fixture(PINS,"avx2")
        cls.deps = p.encode(cls.normal),p.encode(cls.avx2)
        cls.timed = fixture(PINS,"time",*cls.deps)

    def reject(self,doc,*refs):
        with self.assertRaises((ValueError,KeyError,TypeError)):
            p.validate(p.encode(doc),PINS,*refs)

    def test_source(self):
        files = p.table(PINS)
        p.identity(PINS)
        for k in (p.HEADER,"scripts/local.py","tests/test_desktop.py",*p.chat.CSV_FILES):
            changed = files.copy()
            changed["other.cpp"] = changed.pop(k)
            with self.subTest(path=k),self.assertRaises(ValueError):
                p.identity(p.ledger(changed))

    def test_invariants(self):
        for doc in (self.normal,self.avx2):
            self.assertEqual(p.validate(p.encode(doc),PINS),doc)
            for case,size in (("short4096",448),("short8192",896),("article",448),("follow",448)):
                s = doc["summary"][case]
                self.assertEqual(s["mapped_bytes"],size*2**20)
                self.assertEqual(s["fp32"],sum(t["predicted"]*151936 for t in s["turns"]))
                self.assertEqual(set(s["vmhwm_kib"]),{"plain","pages"})
                a,b = [r for r in doc["launches"] if r["case"]==case]
                self.assertEqual(a["flags"],b["flags"])
                self.assertEqual(a["argv"],b["argv"])
                self.assertIn("--tuned-ops",a["argv"])
                self.assertEqual(a["controls"]|{"LLMCPU_KV_PAGES":"1"},b["controls"])
                self.assertEqual(a["controls"]["LLMCPU_KV_PAGES"],"0")
                self.assertEqual(a["flags"][a["flags"].index("-c")+1],str(p.CONTEXTS[case]))

    def test_controls_and_order(self):
        for key,wrong in [("pair",1),("case","short8192"),("arm","plain"),("flags",[]),
                          ("argv",[]),("controls",self.normal["launches"][0]["controls"]),
                          ("probes",{}),("status",[]),("vmhwm_kib",[0]),("stdout","Paris")]:
            with self.subTest(key=key):
                doc = deepcopy(self.normal)
                doc["launches"][1][key] = wrong
                self.reject(doc)
        doc = deepcopy(self.avx2)
        doc["launches"][2]["evidence"] = self.normal["launches"][2]["evidence"]
        self.reject(doc)

    def test_mapping(self):
        for index,change in ((0,"llmcpu KV pages mapped 469762048 bytes"),
                             (1,"llmcpu KV pages mapped 939524096 bytes"),
                             (1,"llmcpu KV pages cleared 469762048 bytes")):
            with self.subTest(index=index,change=change):
                doc = deepcopy(self.normal)
                doc["launches"][index]["evidence"].insert(0,change)
                self.reject(doc)
        for i in (0,1):
            doc = deepcopy(self.normal)
            doc["launches"][1]["evidence"].pop(i)
            self.reject(doc)

    def test_reference_scores(self):
        # Matching each other is insufficient if both now emit the wrong row.
        for prefix in ("llmcpu slots scores ","llmcpu delivered "):
            doc = deepcopy(self.normal)
            for row in doc["launches"][:2]:
                e = row["evidence"]
                index = next(i for i,s in enumerate(e) if s.startswith(prefix))
                e[index] = e[index][:-1]+("0" if e[index][-1]!="0" else "1")
            with self.assertRaises(ValueError):
                p.analyze(doc,PINS)
        doc = deepcopy(self.normal)
        doc["launches"][-1]["turns"][1]["cached"] -= 1
        self.reject(doc)

    def test_pair_statistics(self):
        doc = p.validate(p.encode(self.timed),PINS,*self.deps)
        for case,count in (("short4096",12),("short8192",12),("article",4)):
            rows = [r for r in doc["launches"] if r["case"]==case]
            self.assertEqual([r["arm"] for r in rows],["plain","pages","pages","plain",
                             "pages","plain","plain","pages"]*(count//4))
            for field,j in (("first_ms",1),("whole_ms",2)):
                a,b = [[r["clock_ns"][j]-r["clock_ns"][0] for r in rows if r["arm"]==arm]
                       for arm in ("plain","pages")]
                ratios = [x/y for x,y in zip(a,b,strict=True)]
                m = doc["summary"][case][field]
                self.assertEqual(m["ratios"],ratios)
                self.assertEqual(m["plain"],median(a)/1e6)
                self.assertEqual(m["pages"],median(b)/1e6)
                self.assertEqual(m["paired"],median(ratios))
                self.assertEqual(m["combined"],sum(a)/sum(b))
                self.assertEqual(m["wins"],sum(x>1 for x in ratios))
                self.assertEqual(m["plain_first"],median(ratios[::4]+ratios[3::4]))
                self.assertEqual(m["pages_first"],median(ratios[1::4]+ratios[2::4]))

    def test_timing_bindings(self):
        self.reject(self.timed)
        self.reject(self.timed,*self.deps[::-1])
        other = deepcopy(self.normal)
        other["launches"][0]["vmhwm_kib"][0] += 4
        other["summary"] = p.analyze(other,PINS)
        self.reject(self.timed,p.encode(other),self.deps[1])
        for key,wrong in [("clock_ns",[1,1,3]),("stdout","Paris"),("stderr",""),
                          ("usage",{}),("exit",False),("argv",[]),("pair",2),("case","article")]:
            with self.subTest(key=key):
                doc = deepcopy(self.timed)
                doc["launches"][0][key] = wrong
                self.reject(doc,*self.deps)
        for name in p.USAGE:
            doc = deepcopy(self.timed)
            doc["launches"][0]["usage"][name] = -1
            self.reject(doc,*self.deps)
        doc = deepcopy(self.timed)
        doc["summary"]["short8192"]["minflt"]["wins"] += 1
        self.reject(doc,*self.deps)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
