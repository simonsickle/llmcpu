"""Exercise the new score switch and launcher without starting a process or reading model weights."""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import scores as run

SERVER = "1"*64
PINS = run.HERE/"after.sha256"
SOURCE = None


def example(p,bank,anchors,proof=None,avx2=False):
    # Keep real trajectories, masks and clocks, changing only synthetic
    # process identity, settings and dispatch traces in this in-memory copy.
    doc = run.control(p,"time" if proof else "avx2-check" if avx2 else "check")
    doc.update(tools=p.tools(),server_sha256=SERVER,sources=p.PINS.copy(),
               proof_sha256=p.sha(proof) if proof else None)
    for arm,launch in doc["launches"].items():
        launch["env"] = p.controls(doc["settings"],arm)
        if not avx2:
            events = launch["events"]
            if arm=="wide":
                i = max(events.index(run.MARK),events.index(run.MASK))+1
                events.insert(i,run.SCORES)
            else:
                i = events.index(run.MARK)+1
                events[i:i] = [run.MAX,run.SOFTMAX]
    p.verify(doc,proof)
    return doc


class Scores(unittest.TestCase):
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

    def test_exact_work(self):
        self.verify(self.check)
        self.verify(self.time,self.proof)
        self.verify(self.restricted,avx2=True)
        for doc in (self.check,self.restricted):
            self.assertEqual(doc["summary"]["compared_fp32"],1_823_232)
        for launch in self.time["launches"].values():
            self.assertEqual(launch["counts"]["prompt_tokens_total"],46_592)
            self.assertEqual(launch["counts"]["prompt_tokens_cached_total"],0)
        with self.assertRaises(ValueError):
            self.verify(self.time,self.proof+b" ")

    def test_marker(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            for change in ("missing","duplicate","early","late","control"):
                bad = deepcopy(doc)
                arm = "plain" if change=="control" else "wide"
                events = bad["launches"][arm]["events"]
                if change not in ("duplicate","control"):
                    events.remove(run.SCORES)
                if change!="missing":
                    start = len(events) if change=="late" else events.index(run.MARK)+int(change!="early")
                    events.insert(start,run.SCORES)
                with self.assertRaises(ValueError):
                    self.verify(bad,proof)
            for arm in run.ARMS:
                for mark in (run.MARK,run.PACK,run.MASK,run.MAX,run.SOFTMAX):
                    bad = deepcopy(doc)
                    bad["launches"][arm]["events"].remove(mark)
                    with self.assertRaises(ValueError):
                        self.verify(bad,proof)
        for arm in run.ARMS:
            bad = deepcopy(self.restricted)
            bad["launches"][arm]["events"].append(run.SCORES)
            with self.assertRaises(ValueError):
                self.verify(bad,avx2=True)

    def test_common_score_drift(self):
        # Both arms can agree while disagreeing with the earlier model results.
        bad = deepcopy(self.check)
        for launch in bad["launches"].values():
            events = launch["events"]
            i = next(i for i,s in enumerate(events) if s.startswith("llmcpu slots scores "))
            events[i] = events[i][:-64]+"f"*64
        bad["summary"] = self.p.evaluate(bad)
        with self.assertRaisesRegex(ValueError,"Changed tile baseline summary"):
            self.verify(bad)

    def test_settings(self):
        for arm in run.ARMS:
            bad = deepcopy(self.check)
            bad["launches"][arm]["env"].pop("LLMCPU_FA512_SCORES")
            with self.assertRaises(ValueError):
                self.verify(bad)
        for name in ("scripts/local.py","src/desktop/fa512_max.inc","src/desktop/fa512_scores.inc"):
            bad = deepcopy(self.check)
            bad["sources"][name] = "f"*64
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
            self.assertEqual({k:h for k,h in self.p.source(root).items() if self.p.PINS[k]!=h},{})
        args = SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/self.p.FILENAME)
        for kind,avx2 in (("check",True),("check",False),("time",False)):
            cfg = self.p.config(kind,"mapped",avx2)
            actual = {}
            for arm in run.ARMS:
                rec = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary),self.assertRaises(Stop):
                    self.serve.start(stack,rr,args,cfg,arm,rec)
                env = rec["env"]
                self.assertEqual(env,self.p.controls(cfg,arm))
                for suffix in ("","_MASK","_PACK","_MAX","_SOFTMAX"):
                    self.assertEqual(env["LLMCPU_FA512"+suffix],"1")
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)
                self.assertEqual(env.pop("LLMCPU_FA512_SCORES"),"1" if arm=="wide" else "0")
                actual[arm] = env
            self.assertEqual(actual["plain"],actual["wide"])


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    parser.add_argument("--source",type=Path)
    args,rest = parser.parse_known_args()
    PINS,SOURCE = args.pins,args.source
    unittest.main(argv=[sys.argv[0],*rest])
