"""Exercise the mask comparison with synthetic requests and an intercepted launcher."""
from contextlib import ExitStack,redirect_stdout
from copy import deepcopy
from io import StringIO
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mask

with patch.dict(sys.modules,{"pack":mask.packed}):
    fixtures = mask.parent("test_pack","5cf96a3acf0ff05a5aade7e0ca9c3b8dbb7b2a9a89036fa3d581967ee72748e4")
SERVER = fixtures.SERVER


def example(p,bank,anchors,proof=None,avx2=False):
    with patch.object(p,"evaluate",return_value={}):
        doc = fixtures.example(p,bank,anchors,proof,avx2)
    if not avx2:
        plain = doc["launches"]["plain"]["events"]
        wide = doc["launches"]["wide"]["events"]
        plain.insert(plain.index(mask.MARK),mask.PACK)
        wide.insert(wide.index(mask.PACK),mask.MASK)
    doc["summary"] = p.evaluate(doc,proof)
    return doc


options = SimpleNamespace(pins=mask.HERE/"after.sha256",source=None)
if __name__=="__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=options.pins)
    parser.add_argument("--source",type=Path)
    options,rest = parser.parse_known_args()


class Mask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.p,cls.serve,cls.bank,cls.anchors = stack.enter_context(mask.driver(mask.read_pins(options.pins)))
        cls.check = example(cls.p,cls.bank,cls.anchors)
        cls.proof = json.dumps(cls.check,separators=(",",":")).encode()
        cls.time = example(cls.p,cls.bank,cls.anchors,cls.proof)

    def verify(self,doc,proof=None,avx2=False):
        mask.verify(self.p,doc,SERVER,"time" if proof else "check",self.anchors,proof,avx2)

    def test_mask_order(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            self.verify(doc,proof)
            for name in ("mask.py","pack.py","prefill.py"):
                self.assertIn(name,doc["tools"])
            for offset in range(3):
                trial = deepcopy(doc)
                events = trial["launches"]["wide"]["events"]
                events.remove(mask.MASK)
                events.insert(events.index(mask.PACK)+offset,mask.MASK)
                self.verify(trial,proof)
            with redirect_stdout(StringIO()) as output:
                mask.show(self.p,doc,json.dumps(doc).encode())
            self.assertIn("wide mask markers 1",output.getvalue())
        self.assertEqual(self.check["summary"]["compared_fp32"],1_823_232)
        self.assertEqual(self.time["summary"]["4096"]["prompt"]["ratios"],[2.]*6)

    def test_restricted(self):
        doc = example(self.p,self.bank,self.anchors,avx2=True)
        self.verify(doc,avx2=True)
        for marker in (mask.PACK,mask.MARK,mask.MASK):
            bad = deepcopy(doc)
            bad["launches"]["wide"]["events"].append(marker)
            with self.assertRaises(ValueError):
                self.verify(bad,avx2=True)

    def test_reject(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            for change in (
                lambda d:d["launches"]["wide"]["events"].remove(mask.MASK),
                lambda d:d["launches"]["plain"]["events"].remove(mask.PACK),
                lambda d:d["launches"]["wide"]["events"].remove(mask.MARK),
                lambda d:d["launches"]["wide"]["events"].append(mask.MASK),
                lambda d:d["launches"]["plain"]["events"].append(mask.MASK),
                lambda d:d["launches"]["wide"]["env"].pop("LLMCPU_FA512_MASK"),
                lambda d:d["launches"]["plain"]["env"].pop("LLMCPU_FA512_PACK"),
                lambda d:d["settings"].update(ubatch=512),
                lambda d:d["tools"].pop("mask.py"),
                lambda d:d["rows"][-1].update(finish="early"),
            ):
                bad = deepcopy(doc)
                change(bad)
                with self.assertRaises(ValueError):
                    self.verify(bad,proof)
            for late in (True,False):
                bad = deepcopy(doc)
                events = bad["launches"]["wide"]["events"]
                if late:
                    events.remove(mask.MASK)
                    events.append(mask.MASK)
                else:
                    i,j = events.index(mask.PACK),events.index(mask.MARK)
                    events[i],events[j] = events[j],events[i]
                with self.assertRaises(ValueError):
                    self.verify(bad,proof)
        with self.assertRaises(ValueError):
            self.verify(self.time,self.proof+b" ")

    def test_launch(self):
        class Stop(Exception): pass
        def stop(*args,**kwargs): raise Stop
        source = (options.source or mask.ROOT).resolve()
        sys.path.insert(0,str(source/"tests"))
        import slot_replay as rr
        self.assertEqual(rr.ROOT,source)
        if options.source:
            self.assertEqual(self.p.source(source),self.p.PINS)
        args = SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/self.p.FILENAME)
        for kind,avx2 in (("check",True),("check",False),("time",False)):
            cfg = self.p.config(kind,"mapped",avx2)
            for arm in mask.ARMS:
                receipt = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary),self.assertRaises(Stop):
                    self.serve.start(stack,rr,args,cfg,arm,receipt)
                env = receipt["env"]
                self.assertEqual(env,self.p.controls(cfg,arm))
                self.assertEqual(env["LLMCPU_FA512"],"1")
                self.assertEqual(env["LLMCPU_FA512_PACK"],"1")
                self.assertEqual(env.get("LLMCPU_FA512_MASK"),"1" if arm=="wide" else None)
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0],*rest])
