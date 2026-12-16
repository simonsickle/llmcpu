"""Offline controller tests using constructed inputs. No model, server or timing run."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import longdense as t


def report(model,phase,pins,proof=None,fallback=None):
    meta = t.experiment(phase,model,pins,proof,fallback)
    cfg = meta["config"]
    p,_ = t.adapter(pins)
    scores = phase!="time"
    groups = []
    for n,order in enumerate(t.schedule(model,phase)):
        runs = {}
        groups.append(dict(order=order,runs=runs))
        for arm in order:
            mode = "reuse" if arm=="tuned" else arm
            events = ["llmcpu Q4_K raw GEMV "+("AVX2" if cfg["avx2"] else "AVX-512 VNNI"),
                      "llmcpu greedy AVX2"]
            events.extend(t.FEATURES[k] for k in t.features(cfg,arm))
            rows = []
            for i,(name,_,_) in enumerate(p.QUESTIONS):
                prompt = [1]*2136+[2+i]
                cached = 2048 if i and mode=="reuse" else 0
                row = dict(name=name,ids=prompt,tokens=[2,3,4,5],text=name,text_sha256=t.digest(name.encode()),
                           prompt_n=len(prompt)-cached,cache_n=cached)
                if scores:
                    row["scores"] = [t.digest(f"{name}/{j}".encode()) for j in range(4)]
                else:
                    row.update(ttft_s=.12,wall_s=.2,prompt_ms=110.,predicted_ms=60.)
                rows.append(row)
            opts = cfg | dict(tuned=arm=="tuned")
            item = runs[arm] = dict(rows=rows,launch=p.contract(opts,mode,scores),events=sorted(events),
                                    trace=p.trace(rows,cfg,mode,scores),status=t.status(cfg,arm),exit_status=0)
            if not scores:
                item.update(setup_s=.3,queue_s=10. if n==0 else (2. if arm=="recompute" else 1.))
    summary = t.analyze(meta,groups,pins,proof)
    raw = t.encode(meta | dict(rounds=groups,summary=summary))
    return t.validate(raw,pins,proof,fallback)


class TestLong(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS
        cls.model = t.MODELS["q3"]
        cls.doc = report(cls.model,"check",PINS)
        cls.auto = t.encode(cls.doc)
        cls.avx = t.encode(report(cls.model,"avx2",PINS))
        cls.timed = report(cls.model,"time",PINS,cls.auto,cls.avx)

    def test_setup_chain(self):
        # The shared CLI patches the short controller in its private module.
        with patch.multiple(t.q,snapshot=t.snapshot,identity=t.identity,check_setup=t.check_setup,
                            experiment=t.experiment,live=t.live,validate=t.validate,console=t.console):
            self.assertEqual(t.q.identity(self.pins),t.table(self.pins))
            self.assertEqual(t.q.validate(self.auto,self.pins),self.doc)
        old = t.baseline()
        self.assertEqual(len(old),352)
        rows = t.table(self.pins)
        for key in t.CHANGED:
            with self.subTest(key), self.assertRaises(ValueError):
                t.identity(t.ledger(rows | {key:old[key]}))
        for key in ("src/desktop/schema_forecast.hpp",t.DRIVER):
            with self.subTest(key), self.assertRaises(ValueError):
                t.identity(t.ledger(rows | {key:"0"*64}))

    def test_qwen4b_markers_and_credit(self):
        summary = self.doc["summary"]
        self.assertEqual(summary["cached"],dict(fresh=0,recompute=0,reuse=4096,tuned=4096))
        self.assertEqual(summary["fp32_per_arm"],1823232)
        self.assertEqual(summary["features"],["products","transpose","masks","paired","prefetch","four"])
        self.assertEqual(t.validate(self.avx,self.pins)["summary"]["features"],[])
        self.assertIn(b"1823232 FP32",t.console(self.doc))
        runs = self.doc["rounds"][0]["runs"]
        self.assertNotIn("LLMCPU_PREFIX_BLOCKS",runs["fresh"]["launch"]["controls"])
        self.assertNotIn("LLMCPU_KV512_LONG",runs["tuned"]["launch"]["controls"])
        self.assertNotIn("LLMCPU_FA512",runs["reuse"]["launch"]["controls"])
        self.assertIn("four queries per KV head",runs["tuned"]["status"][1])

    def test_qwen25(self):
        model = t.MODELS["q2"]
        a,b = [t.encode(report(model,k,self.pins)) for k in ("check","avx2")]
        timed = report(model,"time",self.pins,a,b)
        self.assertEqual(timed["rounds"][0]["order"],["recompute","reuse"])
        self.assertEqual(timed["summary"]["features"],[])
        self.assertEqual(timed["summary"]["queue_s"]["paired"],2)
        with self.assertRaises(ValueError):
            t.experiment("time",model,self.pins,a,self.avx)

    def test_launch_integrity(self):
        for key in ("status","prefetch","partial","avx2","exit","slot","fresh","order"):
            doc = deepcopy(self.doc)
            group = doc["rounds"][0]
            trial = group["runs"]["tuned"]
            ctrl = trial["launch"]["controls"]
            if key=="status":
                trial["status"] = []
            if key=="prefetch":
                trial["events"].remove(t.FEATURES[key])
            if key=="partial":
                ctrl["LLMCPU_PREFIX_PARTIAL"] = self.model
            if key=="avx2":
                ctrl["LLMCPU_AVX512"] = "0"
            if key=="exit":
                trial["exit_status"] = 1
            if key=="slot":
                trial["launch"]["slot"]["n_ctx"] = 2048
            if key=="fresh":
                group["runs"]["fresh"]["launch"]["controls"]["LLMCPU_PREFIX_BLOCKS"] = "1"
            if key=="order":
                group["order"].reverse()
            with self.subTest(key), self.assertRaises(ValueError):
                t.validate(t.encode(doc),self.pins)

    def test_trajectory_and_cache(self):
        for key in ("credit","score","token","text","trace","input"):
            doc = deepcopy(self.doc)
            trial = doc["rounds"][0]["runs"]["tuned"]
            row = trial["rows"][1]
            if key=="credit":
                row.update(cache_n=1792,prompt_n=row["prompt_n"]+256)
            if key=="score":
                row["scores"][2] = "0"*64
            if key=="token":
                row["tokens"][0] += 1
            if key=="text":
                row.update(text="abc",text_sha256=t.digest(b"abc"))
            if key=="trace":
                trial["trace"].pop()
            if key=="input":
                row["ids"][-1] += 5
            with self.subTest(key), self.assertRaises(ValueError):
                t.validate(t.encode(doc),self.pins)

    def test_pairs_and_warmup(self):
        s = self.timed["summary"]["queue_s"]
        self.assertEqual([r["order"][0] for r in self.timed["rounds"]],
                         ["recompute","recompute","tuned","tuned","recompute"])
        self.assertEqual((s["paired"],s["a_first"],s["b_first"],s["wins"],s["combined"]),(2.,2.,2.,4,2.))
        self.assertIn(b"4/4",t.console(self.timed))
        for key in ("timing","order","summary","output"):
            doc = deepcopy(self.timed)
            group = doc["rounds"][1]
            if key=="timing":
                group["runs"]["tuned"]["queue_s"] = .01
            if key=="order":
                group["order"].reverse()
            if key=="summary":
                doc["summary"]["queue_s"]["wins"] -= 1
            if key=="output":
                group["runs"]["tuned"]["rows"][1]["tokens"][1] += 1
            with self.subTest(key), self.assertRaises(ValueError):
                t.validate(t.encode(doc),self.pins,self.auto,self.avx)

    def test_score_prerequisites(self):
        for pair in ((None,None),(self.auto,None),(self.auto,self.auto),(self.avx,self.auto)):
            with self.assertRaises(ValueError):
                t.validate(t.encode(self.timed),self.pins,*pair)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,required=True)
    opts,argv = parser.parse_known_args()
    PINS = opts.pins.read_bytes()
    unittest.main(argv=[__file__,*argv])
