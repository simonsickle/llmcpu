"""In-memory checks of the worker contract, balanced order and full replay."""
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

import run
import study as s

rr = run.module("paired",s.REQUESTS/"run.py")
fixture = run.module("three_fixture",s.DESKTOP/"granite-routing/model/test_study.py")


def example(layout, short):
    # Start with the published three-worker synthetic records, then
    # reconstruct the exact four-worker settings and case sequence.
    settings = s.settings(layout,short)
    original = {k:v for k,v in s.req.CASES.items() if k!=s.LATE}
    with patch.dict(s.req.CASES,original,clear=True), patch.object(s,"settings",return_value=settings):
        proof, timing, marker = fixture.example(layout)
    if not short:
        for report in (proof,timing):
            order = list(s.schedule(report is proof,report["rounds"]))
            for trial, (_,_,cases) in zip(report["trials"],order,strict=True):
                requests = {row["case"]:row for row in trial["requests"]}
                late = deepcopy(requests[s.req.C])
                late.update(case=s.LATE,prompt_n=509,prompt_ids=list(range(509)),prompt_sha256="9"*64)
                requests[s.LATE]=late
                trial["requests"] = [requests[k] for k in cases]
                for i,r in enumerate(trial["requests"]):
                    r["start_ms"]=200+2000*i
                if report is proof:
                    trial["scores"][s.LATE]=[marker]*32
        extra = deepcopy(proof["replay"][s.req.C])
        extra["events"][1]="llmcpu replay 509 31"
        extra["prefix_sha256"]=sha256(s.sequence_ids(list(range(509)))).hexdigest()
        proof["replay"][s.LATE]=extra
        timing["summary"] = s.summary(timing["trials"])
    return proof,timing,marker


class Tests(unittest.TestCase):
    def test_runtime(self):
        for short in (False,True):
            with s.workload(short):
                cfg = s.settings("mapped",short)
                self.assertEqual(cfg["threads"],4)
                self.assertEqual(cfg["mask"],"0x1f")
                self.assertEqual(cfg["batch"],rr.audit.BATCH)
                self.assertEqual(cfg["cpus"],rr.audit.CPUS)
                self.assertEqual(cfg["ubatch"],512 if short else 256)
                self.assertEqual(s.LATE in rr.audit.CASES,not short)
            self.assertEqual(rr.audit.BATCH["threads"],3)
            self.assertNotIn(s.LATE,rr.audit.CASES)

    def test_order(self):
        with s.workload(False):
            rows=[c[1:] for _,_,c in list(s.schedule(False,4))[::2]]
            self.assertEqual(len({(a,b) for row in rows for a,b in zip(row,row[1:])}),12)
            self.assertTrue(all(len(set(column))==4 for column in zip(*rows)))

    def test_full(self):
        for short, layout in ((False,"mapped"),(True,"repack")):
            with s.workload(short):
                proof,timing,h = example(layout,short)
                s.verify(timing,proof,h)
                self.assertEqual(len(proof["replay"]),2 if short else 3)
                self.assertEqual(len(timing["summary"]),4 if short else 5)
                for key,value in (("threads",3),("cpus",[0,2,4]),("short",not short),
                                  ("ubatch",512 if not short else 256),("process_mask_check",False)):
                    bad = deepcopy(proof)
                    bad["identity"]["settings"][key]=value
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        s.verify(bad)
                with self.assertRaises(ValueError):
                    s.verify(timing,proof,"f"*64)

    def test_late(self):
        with s.workload(False):
            proof, _, _ = example("repack",False)
            s.verify(proof)
            for kind in ("hash","position","missing","layout"):
                bad = deepcopy(proof)
                if kind=="hash":
                    bad["replay"][s.LATE]["scores"][-1]="0"*64
                elif kind=="position":
                    bad["replay"][s.LATE]["events"][1]="llmcpu replay 508 31"
                elif kind=="layout":
                    bad["trials"][1]["kernels"].remove(s.PREFIX+"Q4_Kx8 rows AVX-512 VNNI")
                else:
                    del bad["replay"][s.LATE]
                with self.subTest(kind=kind),self.assertRaises(ValueError):
                    s.verify(bad)


if __name__=="__main__":
    unittest.main()
