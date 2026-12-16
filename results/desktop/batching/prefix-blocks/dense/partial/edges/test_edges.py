"""Offline edge verifier tests. Synthetic scores and outputs are confined to these tests."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest

import edges as e


def mock_case(model,phase,pins):
    cfg = e.config(model,pins,phase)
    base = e.q.reference(model,cfg["avx2"])[0]["ids"]
    control = []
    for i,name in enumerate(e.NAMES):
        ids = e.fixture(base,i,control)
        control.append(dict(name=name,ids=ids,prompt_n=len(ids),cache_n=0,tokens=[1,3],
                            text="ok",text_sha256=e.digest(b"ok"),scores=["a"*64,"b"*64]))
    isa = "AVX2" if cfg["avx2"] else "AVX-512 VNNI"
    runs = {}
    for arm in e.ARMS:
        rows = deepcopy(control)
        if arm=="partial":
            for row,credit in zip(rows,[0,0,32,0,32,64,32,0],strict=True):
                row.update(cache_n=credit,prompt_n=len(row["ids"])-credit)
        runs[arm] = dict(launch=e.q.contract(cfg,arm,True),rows=rows,
                         events=["llmcpu Q4_K raw GEMV "+isa,"llmcpu greedy AVX2"],
                         status=[],exit_status=0,trace=e.trace(cfg,arm,rows))
    return dict(phase=phase,config=cfg,runs=runs,summary=e.analyze(cfg,runs))


def sync_trace(doc,arm="partial"):
    run = doc["runs"][arm]
    run["trace"] = e.trace(doc["config"],arm,run["rows"])


class Boundary(unittest.TestCase):
    def setUp(self):
        self.doc = mock_case(e.q.MODELS["q2"],"check",PINS)

    def test_work(self):
        for model in e.q.MODELS.values():
            for phase in ("check","avx2"):
                data = mock_case(model,phase,PINS)
                with self.subTest(model=model,phase=phase):
                    s = e.validate(e.encode(data),PINS)["summary"]
                    self.assertEqual(s["inputs"],1184)
                    self.assertEqual(s["output_ids"],16)
                    self.assertEqual(s["fp32_per_arm"],16*151936)
                    self.assertEqual(s["evaluated"],dict(recompute=1184,partial=1024))
                    self.assertEqual(s["cached"],dict(recompute=0,partial=160))
                    self.assertEqual(s["verdict"],"pass")
                    self.assertEqual(s["same_history"],16)
                    self.assertIn(b"PASS ",e.console(data))

    def test_common_prefix(self):
        run = self.doc["runs"]["partial"]
        markers = [s for s in run["trace"] if s.startswith("llmcpu prefix blocks ")]
        actual = [list(map(int,m.split()[3:])) for m in markers]
        self.assertEqual(actual,[[95,95,96,0],[97,96,97,32],[31,97,127,0],
                                 [127,127,128,32],[128,128,128,64],[63,128,256,32],
                                 [257,256,257,0]])

    def test_answers_from_recompute(self):
        for i in (2,7):
            doc = deepcopy(self.doc)
            for run in doc["runs"].values():
                run["rows"][i]["ids"][-1] ^= 1
            with self.subTest(index=i),self.assertRaisesRegex(ValueError,"edge prompt"):
                e.validate(e.encode(doc),PINS)

    def test_reference_must_repeat(self):
        run = self.doc["runs"]["recompute"]
        run["rows"][5]["scores"][-1] = "1"*64
        sync_trace(self.doc,"recompute")
        with self.assertRaisesRegex(ValueError,"scores differ"):
            e.validate(e.encode(self.doc),PINS)

    def test_rejection_preserves_same_history_counts(self):
        doc = self.doc
        row = doc["runs"]["partial"]["rows"][1]
        row.update(scores=["1"*64,"2"*64],tokens=[4,3],text="no",text_sha256=e.digest(b"no"))
        sync_trace(doc)
        with self.assertRaisesRegex(ValueError,"verdict"):
            e.validate(e.encode(doc),PINS)
        doc["summary"] = e.analyze(doc["config"],doc["runs"])
        s = e.validate(e.encode(doc),PINS)["summary"]
        self.assertEqual(s["verdict"],"reject")
        self.assertEqual(s["same_history"],15)
        self.assertEqual(s["changed_same_history"],1)
        self.assertEqual(s["changed_scores"],2)
        self.assertEqual(s["changed_tokens"],1)
        self.assertEqual(s["changed_text"],1)
        self.assertIn(b"REJECT ",e.console(doc))

    def test_score_only_rejection(self):
        doc = self.doc
        doc["runs"]["partial"]["rows"][4]["scores"][1] = "3"*64
        sync_trace(doc)
        doc["summary"] = e.analyze(doc["config"],doc["runs"])
        s = e.validate(e.encode(doc),PINS)["summary"]
        self.assertEqual(s["verdict"],"reject")
        self.assertEqual(s["same_history"],16)
        self.assertEqual(s["changed_same_history"],1)
        self.assertEqual(s["changed_tokens"],0)

    def test_broken_evidence(self):
        for key in ("credit","tile","avx2","affinity","trace","exit","answer","label","digest","config"):
            doc = deepcopy(self.doc)
            run = doc["runs"]["partial"]
            if key=="credit":
                run["rows"][-1].update(cache_n=256,prompt_n=1)
            elif key=="tile":
                run["launch"]["slot"]["llmcpu_prefix_partial"] = 16
            elif key=="avx2":
                run["events"][0] = "llmcpu Q4_K raw GEMV AVX2"
            elif key=="affinity":
                run["launch"]["affinity"] = [0,1,2]
            elif key=="trace":
                run["trace"].pop()
            elif key=="exit":
                run["exit_status"] = 1
            elif key=="answer":
                run["rows"][-1]["text"] = "changed"
            elif key=="label":
                run["rows"][0]["name"] = "different"
            elif key=="digest":
                run["rows"][0]["scores"][0] = "x"*64
            elif key=="config":
                doc["config"]["steps"] = 3
            with self.subTest(key=key),self.assertRaises(ValueError):
                e.validate(e.encode(doc),PINS)

    def test_pin_identity(self):
        self.assertEqual(e.manifest(e.parent(PINS)),PINS)
        for key in (e.DRIVER,"driver/partial.py"):
            pins = e.ledger(e.table(PINS)|{key:"0"*64})
            with self.subTest(key=key),self.assertRaises(ValueError):
                e.validate(e.encode(self.doc),pins)
        with self.assertRaises(ValueError):
            e.validate(e.encode(self.doc)+b" ",PINS)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,remaining = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*remaining])
