"""Check the two reduction requests and their trace and score requirements without a model."""
from argparse import ArgumentParser
from contextlib import ExitStack,redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mathrows as run

with patch.dict(sys.modules,{"rows":run.rows}):
    fixtures = run.parent("test_rows","9a14f2c8cabba3ab3100c02707b7797b4fc1c21cca5d76847b6c291728b6a97f")
SERVER = fixtures.SERVER
PINS = run.HERE/"after.sha256"
SOURCE = None
PREVIOUS = (run.PACK,run.MARK,run.MASK)
REDUCTIONS = (run.MAX,run.SOFTMAX)


def example(p,bank,anchors,proof=None,avx2=False):
    with patch.object(p,"evaluate",return_value={}):
        doc = fixtures.example(p,bank,anchors,proof,avx2)
    if not avx2:
        plain = doc["launches"]["plain"]["events"]
        wide = doc["launches"]["wide"]["events"]
        start = wide.index(run.MASK)
        plain[start:start] = PREVIOUS
        pos = wide.index(run.MARK)+1
        wide[pos:pos] = REDUCTIONS
    doc["summary"] = p.evaluate(doc,proof)
    return doc


class Reductions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.p,cls.serve,cls.bank,cls.anchors = stack.enter_context(run.driver(run.read_pins(PINS)))
        cls.check = example(cls.p,cls.bank,cls.anchors)
        cls.proof = json.dumps(cls.check,separators=(",",":")).encode()
        cls.time = example(cls.p,cls.bank,cls.anchors,cls.proof)
        cls.restricted = example(cls.p,cls.bank,cls.anchors,avx2=True)

    def verify(self,doc,proof=None,avx2=False):
        run.verify(self.p,doc,SERVER,"time" if proof else "check",self.anchors,proof,avx2)

    def test_work_and_dispatch(self):
        for doc,proof,avx2 in ((self.check,None,False),(self.time,self.proof,False),(self.restricted,None,True)):
            self.verify(doc,proof,avx2)
            for name in ("prefill.py","pack.py","mask.py","rows.py","mathrows.py","windows/after.sha256"):
                self.assertIn(name,doc["tools"])
            for name in ("fa512_math.inc","fa512_external.cpp","fa512_external.h","fa512_max.inc","fa512_softmax.inc"):
                self.assertIn("src/desktop/"+name,doc["sources"])
            with redirect_stdout(StringIO()) as out:
                run.show(self.p,doc,json.dumps(doc).encode())
            self.assertIn("plain maximum markers 0 softmax markers 0",out.getvalue())
            active = int(not avx2)
            self.assertIn(f"wide maximum markers {active} softmax markers {active}",out.getvalue())
            for arm in run.ARMS:
                counters = doc["launches"][arm]["counts"]
                self.assertEqual(counters["prompt_tokens_cached_total"],0)
                self.assertEqual(counters["prompt_tokens_total"],46_592 if proof else 6_656)
            if not proof:
                self.assertEqual(doc["summary"]["compared_fp32"],1_823_232)
        for n in run.LENGTHS:
            for metric in ("first","overall","prompt"):
                self.assertEqual(self.time["summary"][str(n)][metric]["ratios"],[2.]*6)

    def test_wrong_path(self):
        for marker in PREVIOUS+REDUCTIONS:
            for arm in run.ARMS:
                bad = deepcopy(self.restricted)
                bad["launches"][arm]["events"].append(marker)
                with self.assertRaises(ValueError):
                    self.verify(bad,avx2=True)
                for doc,proof in ((self.check,None),(self.time,self.proof)):
                    bad = deepcopy(doc)
                    events = bad["launches"][arm]["events"]
                    if marker in events:
                        events.remove(marker)
                    else:
                        events.insert(events.index(run.MARK)+1,marker)
                    with self.assertRaises(ValueError):
                        self.verify(bad,proof)
        for marker in (run.SOFTMAX,"llmcpu tiled attention other","llmcpu paired KV AVX-512"):
            bad = deepcopy(self.check)
            events = bad["launches"]["wide"]["events"]
            events.insert(events.index(run.MARK)+1,marker)
            with self.assertRaises(ValueError):
                self.verify(bad)

    def test_marker_order(self):
        for slot in ("early","late","concurrent"):
            bad = deepcopy(self.check)
            events = bad["launches"]["wide"]["events"]
            events.remove(run.SOFTMAX)
            if slot=="concurrent":
                events.insert(events.index(run.MAX),run.SOFTMAX)
                self.verify(bad)
                continue
            events.insert(events.index(run.MARK) if slot=="early" else len(events),run.SOFTMAX)
            with self.assertRaises(ValueError):
                self.verify(bad)

    def test_original_inputs(self):
        with self.assertRaises(ValueError):
            self.verify(self.time,self.proof+b" ")
        for file in ("fa512_max.inc","fa512_softmax.inc","fa512_math.inc"):
            bad = deepcopy(self.check)
            del bad["sources"]["src/desktop/"+file]
            with self.assertRaises(ValueError):
                self.verify(bad)
        bad = deepcopy(self.check)
        del bad["launches"]["wide"]["env"]["LLMCPU_FA512_SOFTMAX"]
        with self.assertRaises(ValueError):
            self.verify(bad)

    def test_launcher(self):
        class Stop(Exception): pass
        def stop(*args,**kw): raise Stop
        root = (SOURCE or run.ROOT).resolve()
        sys.path.insert(0,str(root/"tests"))
        import slot_replay as rr
        self.assertEqual(rr.ROOT,root)
        if SOURCE:
            self.assertEqual(self.p.source(root),self.p.PINS)
        args = SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/self.p.FILENAME)
        for kind,avx2 in (("check",True),("check",False),("time",False)):
            cfg = self.p.config(kind,"mapped",avx2)
            for arm in run.ARMS:
                rec = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary),self.assertRaises(Stop):
                    self.serve.start(stack,rr,args,cfg,arm,rec)
                env = rec["env"]
                self.assertEqual(env,self.p.controls(cfg,arm))
                wanted = {"LLMCPU_FA512","LLMCPU_FA512_PACK","LLMCPU_FA512_MASK"}
                if arm=="wide":
                    wanted.update(("LLMCPU_FA512_MAX","LLMCPU_FA512_SOFTMAX"))
                self.assertEqual({k for k in env if k.startswith("LLMCPU_FA512")},wanted)
                self.assertTrue(all(env[k]=="1" for k in wanted))
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    parser.add_argument("--source",type=Path)
    args,rest = parser.parse_known_args()
    PINS,SOURCE = args.pins,args.source
    unittest.main(argv=[sys.argv[0],*rest])
