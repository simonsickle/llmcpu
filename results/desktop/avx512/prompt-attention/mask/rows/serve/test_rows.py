"""Verify the ordinary and combined paths without running a model or server."""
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

import rows

with patch.dict(sys.modules,{"mask":rows.mask}):
    fixtures = rows.parent("test_mask","6857efbd603f3f81792d5a31a7cc7698f57f4013c4306e385fea9901ece5ea37")
SERVER = fixtures.SERVER
PINS = rows.HERE/"after.sha256"
SOURCE = None
FLAGS = {"LLMCPU_FA512","LLMCPU_FA512_PACK","LLMCPU_FA512_MASK"}


def example(p,bank,anchors,proof=None,avx2=False):
    with patch.object(p,"evaluate",return_value={}):
        doc = fixtures.example(p,bank,anchors,proof,avx2)
    if not avx2:
        for marker in (rows.PACK,rows.MARK):
            doc["launches"]["plain"]["events"].remove(marker)
    doc["summary"] = p.evaluate(doc,proof)
    return doc


class Combined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.p,cls.serve,cls.bank,cls.anchors = stack.enter_context(rows.driver(rows.read_pins(PINS)))
        cls.check = example(cls.p,cls.bank,cls.anchors)
        cls.proof = json.dumps(cls.check,separators=(",",":")).encode()
        cls.time = example(cls.p,cls.bank,cls.anchors,cls.proof)

    def verify(self,doc,proof=None,avx2=False):
        rows.verify(self.p,doc,SERVER,"time" if proof else "check",self.anchors,proof,avx2)

    def test_trajectories(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            self.verify(doc,proof)
            for name in ("prefill.py","pack.py","mask.py","rows.py"):
                self.assertIn(name,doc["tools"])
            with redirect_stdout(StringIO()) as output:
                rows.show(self.p,doc,json.dumps(doc).encode())
            self.assertIn("plain mask markers 0",output.getvalue())
            self.assertIn("wide mask markers 1",output.getvalue())
            for arm in rows.ARMS:
                counts = doc["launches"][arm]["counts"]
                self.assertEqual(counts["prompt_tokens_cached_total"],0)
                self.assertEqual(counts["prompt_tokens_total"],46_592 if proof else 6_656)
        self.assertEqual(self.check["summary"]["compared_fp32"],1_823_232)
        for length in rows.LENGTHS:
            for metric in ("first","overall","prompt"):
                self.assertEqual(self.time["summary"][str(length)][metric]["ratios"],[2.]*6)

    def test_reject_markers(self):
        fallback = example(self.p,self.bank,self.anchors,avx2=True)
        self.verify(fallback,avx2=True)
        for marker in (rows.MASK,rows.MARK,rows.PACK):
            bad = deepcopy(fallback)
            bad["launches"]["wide"]["events"].append(marker)
            with self.assertRaises(ValueError):
                self.verify(bad,avx2=True)
            for doc,proof in ((self.check,None),(self.time,self.proof)):
                for arm in rows.ARMS:
                    bad = deepcopy(doc)
                    events = bad["launches"][arm]["events"]
                    if arm=="plain":
                        events.append(marker)
                    else:
                        events.remove(marker)
                    with self.assertRaises(ValueError):
                        self.verify(bad,proof)
        with self.assertRaises(ValueError):
            self.verify(self.time,self.proof+b" ")

    def test_launcher(self):
        class Stop(Exception): pass
        def stop(*args,**kwargs): raise Stop
        root = (SOURCE or rows.ROOT).resolve()
        sys.path.insert(0,str(root/"tests"))
        import slot_replay as rr
        self.assertEqual(rr.ROOT,root)
        if SOURCE:
            self.assertEqual(self.p.source(root),self.p.PINS)
        args = SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/self.p.FILENAME)
        for kind,avx2 in (("check",True),("check",False),("time",False)):
            cfg = self.p.config(kind,"mapped",avx2)
            for arm in rows.ARMS:
                rec = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary),self.assertRaises(Stop):
                    self.serve.start(stack,rr,args,cfg,arm,rec)
                env = rec["env"]
                self.assertEqual(env,self.p.controls(cfg,arm))
                self.assertEqual(set(env)&FLAGS,FLAGS if arm=="wide" else set())
                self.assertTrue(all(env[k]=="1" for k in FLAGS&env.keys()))
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    parser.add_argument("--source",type=Path)
    args,rest = parser.parse_known_args()
    PINS,SOURCE = args.pins,args.source
    unittest.main(argv=[sys.argv[0],*rest])
