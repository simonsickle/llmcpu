"""Replay the dense contracts with simulated slots, streams and command input."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dense

CLI = "c87bba0ffc64992577bf943ccf52a7f10a77b1bf2065909f62c9eabedf519423"
SOURCE = None
PINS = dense.HERE/"after.sha256"
SERVER = "1"*64


def fixture(p, manifest, alias, ctx=dense.CTX, avx2=False):
    m = p.metadata(alias, ctx, avx2, SERVER, dense.script_hashes(p,manifest))
    markers = ["llmcpu Q4_K raw GEMV "+("AVX2" if avx2 else "AVX-512 VNNI"), "llmcpu greedy AVX2"]
    def launch(arm, scores):
        rows = []
        for i, (key,_,_) in enumerate(p.QUESTIONS):
            ids = [1]*640+[i+2]
            cache = 512 if rows and arm=="reuse" else 0
            row = dict(name=key,ids=ids,tokens=[7]*p.STEPS,text="answer",text_sha256=p.sha(b"answer"),
                       prompt_n=len(ids)-cache,cache_n=cache)
            if scores:
                row["scores"] = [p.sha(bytes([i,j])) for j in range(p.STEPS)]
            else:
                row.update(wall_s=0.4,ttft_s=0.15,prompt_ms=20,predicted_ms=30)
            rows.append(row)
        data = dict(rows=rows,trace=p.trace(rows,m,arm,scores),events=markers,
                    launch=p.contract(m,arm,scores),exit_status=0)
        if not scores:
            data.update(queue_s=2 if arm=="reuse" else 3, setup_s=0.1)
        return data
    proof = dict(meta=m,scores=True,proof_sha256=None,rounds=[{arm:launch(arm,True) for arm in p.ARMS}])
    raw = json.dumps(proof).encode()
    timed = dict(meta=m,scores=False,proof_sha256=p.sha(raw),
                 rounds=[{arm:launch(arm,False) for arm in seq} for seq in p.PAIRS])
    return proof,timed,raw


class Dense(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = PINS.read_bytes()
        cls.p, cls.driver = dense.adapter(cls.manifest)

    def test_both_models(self):
        p = self.p
        for alias in dense.MODELS:
            for avx2 in (False,True):
                proof, timed, raw = fixture(p, self.manifest, alias, avx2=avx2)
                dense.audit(p,raw,alias,avx2,SERVER,self.manifest)
                self.assertEqual(p.summarize(proof)["fp32_per_arm"],1823232)
                self.assertEqual(p.summarize(proof)["credits"], [0,512,512])
                if not avx2:
                    dense.audit(p,json.dumps(timed).encode(),alias,False,SERVER,self.manifest,raw)
                    self.assertEqual(p.summarize(timed)["queue_s"]["paired"],1.5)

    def test_exact_proof(self):
        p = self.p
        alias = dense.MODELS[1]
        proof, timed, raw = fixture(p,self.manifest,alias)
        for other in (None, raw+b"\n"):
            with self.assertRaises(ValueError):
                dense.audit(p,json.dumps(timed).encode(),alias,False,SERVER,self.manifest,other)
        for key, replacement in (("tokens",[9]*p.STEPS),("text","changed")):
            change = deepcopy(timed)
            run = change["rounds"][2]["reuse"]
            run["rows"][1][key] = replacement
            run["rows"][1]["text_sha256"] = p.sha(run["rows"][1]["text"].encode())
            run["trace"] = p.trace(run["rows"],proof["meta"],"reuse",False)
            with self.assertRaises(ValueError):
                p.verify(change,proof=raw)

    def test_scores_and_slot(self):
        p = self.p
        proof, _, _ = fixture(p,self.manifest,dense.MODELS[0])
        for what in ("credits","scores","trace","slot","exit","selector","flags","dispatch"):
            change = deepcopy(proof)
            reuse = change["rounds"][0]["reuse"]
            if what=="credits":
                reuse["rows"][1].update(cache_n=256,prompt_n=385)
            if what=="scores":
                reuse["rows"][1]["scores"][1] = "c"*64
                reuse["trace"] = p.trace(reuse["rows"],proof["meta"],"reuse",True)
            if what=="trace":
                reuse["trace"].pop()
            if what=="slot":
                reuse["launch"]["slot"].pop("llmcpu_prefix_dense")
            if what=="exit":
                reuse["exit_status"] = 1
            if what=="selector":
                change["rounds"][0]["fresh"]["launch"]["controls"]["LLMCPU_PREFIX_DENSE"] = dense.MODELS[0]
            if what=="flags":
                reuse["launch"]["flags"].append("--cache-prompt")
            if what=="dispatch":
                reuse["events"] = ["llmcpu greedy AVX2"]
            with self.subTest(what=what), self.assertRaises(ValueError):
                p.verify(change)

    def test_avx2_and_identity(self):
        p = self.p
        alias = dense.MODELS[1]
        proof,timed,raw = fixture(p,self.manifest,alias,avx2=True)
        for other,mode,server in ((alias,False,SERVER),(dense.MODELS[0],True,SERVER),(alias,True,"e"*64)):
            with self.assertRaises(ValueError):
                dense.audit(p,raw,other,mode,server,self.manifest)
        with self.assertRaises(ValueError):
            dense.audit(p,json.dumps(timed).encode(),alias,True,SERVER,self.manifest,raw)
        proof["rounds"][0]["fresh"]["events"].insert(0,"llmcpu Q4_K raw GEMV AVX-512 VNNI")
        with self.assertRaises(ValueError):
            p.verify(proof)

    def test_cli(self):
        if not SOURCE:
            self.skipTest("Supply --source to exercise the actual operator scripts")
        p, driver = self.p, self.driver
        dense.pins(self.manifest,SOURCE)
        p.exact(p.sources(SOURCE),dense.script_hashes(p,self.manifest),"Wrong operator files")
        records = SimpleNamespace(fixture=lambda *args:fixture(p,self.manifest,*args))
        with patch.dict(sys.modules,{"protocol":p, "run":driver, "test_records":records}):
            edits = (("ctx//2+256","640"),("pid=-1","pid=-1\n            returncode=0"),
                     ("steps=8","steps=p.STEPS"),("n_predict=8,ignore_eos","n_predict=p.STEPS,ignore_eos"),
                     ("predicted_n=8","predicted_n=p.STEPS"),("n_predict=8,temperature","n_predict=p.STEPS,temperature"))
            cli = dense.pinned("test_cli.py",CLI,edits)
        transport, batch, local, _ = driver.load(SOURCE.resolve())
        for alias in dense.MODELS:
            for restricted, scores in ((False,True),(True,True),(False,False)):
                with self.subTest(alias=alias,restricted=restricted,scores=scores), redirect_stdout(StringIO()):
                    cli.exercise(SOURCE,transport,batch,local,alias,dense.CTX,restricted,scores)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    cli.add_argument("--source",type=Path)
    args, extra = cli.parse_known_args()
    PINS, SOURCE = args.pins, args.source
    unittest.main(argv=[sys.argv[0],*extra])
