"""Check the incremental key transpose comparison without launching an executable."""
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

import pack

PINS = pack.HERE/"after.sha256"
SOURCE = None
with patch.dict(sys.modules,{"prefill":pack.base}):
    fixtures = pack.shared("test_prefill","a3f30cecb9f934382a144ab651327f5e0e8f76cd02d48f359ecdd55bb439a9b5")
SERVER = fixtures.SERVER


def example(p,bank,anchors,proof=None,avx2=False):
    with patch.object(p,"evaluate",return_value={}):
        doc = fixtures.example(p,bank,anchors,proof,avx2)
    if not avx2:
        plain = doc["launches"]["plain"]["events"]
        wide = doc["launches"]["wide"]["events"]
        i = wide.index(pack.MARK)
        plain.insert(i,pack.MARK)
        wide.insert(i,pack.PACK)
    doc["summary"] = p.evaluate(doc,proof)
    return doc


class Pack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.p,cls.serve,cls.bank,cls.anchors = stack.enter_context(pack.driver(pack.read_pins(PINS)))
        cls.check = example(cls.p,cls.bank,cls.anchors)
        cls.proof = json.dumps(cls.check,separators=(",",":")).encode()
        cls.time = example(cls.p,cls.bank,cls.anchors,cls.proof)

    def validate(self,doc,proof=None,avx2=False):
        pack.verify(self.p,doc,SERVER,"time" if proof else "check",self.anchors,proof,avx2)

    def test_tiled_both_arms(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            self.validate(doc,proof)
            self.assertIn("prefill.py",doc["tools"])
            self.assertIn("pack.py",doc["tools"])
            for arm,launch in doc["launches"].items():
                self.assertEqual(launch["events"].count(pack.MARK),1)
                self.assertEqual(launch["events"].count(pack.PACK),int(arm=="wide"))
                self.assertEqual(launch["counts"]["prompt_tokens_cached_total"],0)
            with redirect_stdout(StringIO()) as output:
                pack.show(self.p,doc,json.dumps(doc).encode())
            self.assertIn("wide key transpose markers 1",output.getvalue())
        self.assertEqual(self.check["summary"]["compared_fp32"],1_823_232)
        self.assertEqual(self.time["summary"]["4096"]["prompt"]["ratios"],[2.]*6)

    def test_fallback(self):
        doc = example(self.p,self.bank,self.anchors,avx2=True)
        self.validate(doc,avx2=True)
        for marker in (pack.PACK,pack.MARK):
            bad = deepcopy(doc)
            bad["launches"]["wide"]["events"].append(marker)
            with self.assertRaises(ValueError):
                self.validate(bad,avx2=True)

    def test_reject(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            for change in (
                lambda d:d["launches"]["plain"]["events"].remove(pack.MARK),
                lambda d:d["launches"]["wide"]["events"].remove(pack.MARK),
                lambda d:d["launches"]["wide"]["events"].remove(pack.PACK),
                lambda d:d["launches"]["plain"]["events"].append(pack.PACK),
                lambda d:d["launches"]["wide"]["env"].pop("LLMCPU_FA512_PACK"),
                lambda d:d["launches"]["plain"]["env"].pop("LLMCPU_FA512"),
                lambda d:d["rows"][-1].update(text="changed"),
                lambda d:d["tools"].pop("pack.py"),
                lambda d:d["settings"].update(ubatch=512),
            ):
                bad = deepcopy(doc)
                change(bad)
                with self.assertRaises(ValueError):
                    self.validate(bad,proof)
            bad = deepcopy(doc)
            events = bad["launches"]["wide"]["events"]
            i = events.index(pack.PACK)
            events[i],events[i+1] = events[i+1],events[i]
            with self.assertRaises(ValueError):
                self.validate(bad,proof)
        with self.assertRaises(ValueError):
            self.validate(self.time,self.proof+b"\n")

    def test_launch(self):
        class Stop(Exception): pass
        def stop(*args,**kwargs): raise Stop
        source = (SOURCE or pack.ROOT).resolve()
        sys.path.insert(0,str(source/"tests"))
        import slot_replay as rr
        self.assertEqual(rr.ROOT,source)
        if SOURCE:
            self.assertEqual(self.p.source(source),self.p.PINS)
        args = SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/self.p.FILENAME)
        for kind,avx2 in (("check",True),("check",False),("time",False)):
            cfg = self.p.config(kind,"mapped",avx2)
            for arm in pack.ARMS:
                receipt = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary),self.assertRaises(Stop):
                    self.serve.start(stack,rr,args,cfg,arm,receipt)
                env = receipt["env"]
                self.assertEqual(env,self.p.controls(cfg,arm))
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)
                self.assertEqual(env["LLMCPU_FA512"],"1")
                self.assertEqual(env.get("LLMCPU_FA512_PACK"),"1" if arm=="wide" else None)
                self.assertNotIn("LLMCPU_KV512",env)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    parser.add_argument("--source",type=Path)
    args,rest = parser.parse_known_args()
    PINS,SOURCE = args.pins,args.source
    unittest.main(argv=[sys.argv[0],*rest])
