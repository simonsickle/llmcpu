"""Offline synthetic report checks. No model, executable or clock is used."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import single as study
import run


def fixture(ref, phase, proof=None):
    probe = phase == "proof"
    blank = [0]*6
    truth = ref["single"]["runs"]["upstream"]
    markers = sorted(("llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI",
                      "llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu Q8_0 GEMV queue grain 128"))
    setup = dict(kind="setup", history_sha256=ref["single"]["history_sha256"], rounds=0 if probe else 8,
                 width=1,row_probe=probe,cpus=[0,2,4],context=1024,batch=256,ubatch=256,
                 buffer_bytes=51478528,setup_ns=10,initial=blank)
    end = dict(kind="complete",peak_kib=9,final=blank)
    doc = dict(phase=phase,policy=study.policy(ref),executables={"proof":"1"*64,"time":"2"*64},
               host=dict(cpu="test",cpu_max="local",memory_max="local",page_size=4096),
               proof_sha256=study.digest(proof) if proof else None,setup=setup,complete=end,
               trials=[],mapped_mib=11536.18,markers=markers)
    for r,order in study.sequence(phase):
        for i,mode in enumerate(order):
            w = 80 if mode else 100
            warm = r<0
            item = dict(kind="trial",round=r,index=i,strip=mode,prompt_ns=200,wall_ns=64*w,
                        cpu_ns=128*w,span_ns=64*w+10,peak_kib=9,first=ref["first"],
                        scores_sha256=truth["scores_sha256"],rows=truth["rows"],
                        events=4680 if warm else 0,active=18432 if warm else 0,
                        planned_strips=110592 if warm and mode else 0,
                        observed_strips=(110592 if mode else 829440) if probe else 0,
                        workers=[[cpu,69,3,4608,4608 if mode else 0] for cpu in (0,2,4)],
                        counters=[blank]*4,samples=[[w,2*w,blank]]*64)
            doc["trials"].append(item)
    return doc


class Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = study.reference()
        cls.probe = fixture(cls.ref,"proof")
        cls.raw = json.dumps(cls.probe).encode()
        cls.timed = fixture(cls.ref,"time",cls.raw)

    def test_controls(self):
        self.assertEqual(study.digest(study.packet(self.ref)),
                         "0e3e2fea8dff1dbf538ca163728c01b48ace0ecbd32886526314928de2881369")
        self.assertEqual(len(study.packet(self.ref).split()),2597)
        self.assertEqual(len({tuple(op) for op in study.ROUNDS}),2)
        self.assertEqual(study.ROUNDS.count((0,480)),4)
        self.assertEqual(study.ROUNDS.count((480,0)),4)
        summary = study.validate(self.timed,self.ref,self.raw)
        self.assertEqual(summary["paired_median"],1.25)
        self.assertEqual(summary["default_first"],1.25)
        self.assertEqual(summary["candidate_first"],1.25)
        self.assertEqual(summary["wins"],8)

    def test_shape_dispatch_and_ticket_counts(self):
        trial = self.probe["trials"][1]
        for change in (dict(strip=64),dict(active=18431),dict(planned_strips=829440),dict(events=4608),
                       dict(observed_strips=110591),dict(observed_strips=True),dict(index=False),
                       dict(workers=[[c,69,4611,0,0] for c in (0,2,4)]),
                       dict(workers=[[c,69,3,4608,4611] for c in (0,2,4)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.check_trial({**trial,**change},self.ref,"proof",-1,1,480)

    def test_scores_timing_and_isolation(self):
        trial = self.timed["trials"][3]
        bad = deepcopy(trial["rows"])
        bad[63][1]="0"*64
        for change in (dict(first=[0,"1"*64]),dict(scores_sha256="2"*64),dict(rows=bad),
                       dict(observed_strips=110592),dict(planned_strips=110592),dict(events=4680),
                       dict(samples=trial["samples"][:-1]),dict(wall_ns=20),dict(cpu_ns=20),
                       dict(peak_kib=0),dict(counters=[[0]*6,[0]*6,[0]*6,[-1]*6])):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                study.check_trial({**trial,**change},self.ref,"time",0,1,480)

    def test_wrong_reference_and_missing_evidence(self):
        d = self.probe
        for change in (dict(policy={**d["policy"],"width":2}),dict(setup={**d["setup"],"width":2}),
                       dict(setup={**d["setup"],"row_probe":False}),dict(markers=d["markers"][:-1]),
                       dict(mapped_mib=0),dict(trials=d["trials"][:-1])):
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                study.validate({**d,**change},self.ref)
        with self.assertRaises(ValueError):
            study.validate(self.timed,self.ref,self.raw+b"\n")
        with self.assertRaises(ValueError):
            study.validate(self.timed,self.ref)
        with self.assertRaises(ValueError):
            study.load('{"phase":"proof","phase":"time"}')

    def test_clean_controls(self):
        env = run.environment()
        self.assertEqual(env["LLMCPU_DEMAND"],"1")
        for key in ("LLMCPU_MX_STRIP","LLMCPU_STABLE","LLMCPU_NO_PAIRS","LLMCPU_SLOT_POLICY"):
            self.assertNotIn(key,env)
        with self.assertRaises(ValueError):
            run.markers(["CPU_REPACK model buffer size = 11536.18 MiB"])


if __name__ == "__main__":
    unittest.main()
