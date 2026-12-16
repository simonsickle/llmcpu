"""Exercise both 4B attention traces with synthetic 512-ID output and archived longer controls."""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import four

SOURCE = None


def example(avx2=False):
    with four.driver() as (p,_,bank,refs):
        cfg = p.config("check","mapped",avx2)
        doc = dict(settings=cfg,tools=p.tools(),sources=p.PINS.copy(),server_sha256=four.SERVER,
                   bank=bank,launches={},rows=[],summary={},proof_sha256=None)
        kernel = "AVX2" if avx2 else "AVX-512 VNNI"
        for arm in four.ARMS:
            doc["launches"][arm] = dict(exit_status=0,flags=p.flags("mapped"),env=p.controls(cfg,arm),
                events=["llmcpu Q4_K raw GEMV "+kernel],masks={"0":1,"2":1,"4":1})
        for ix,step in enumerate(p.schedule("check")):
            n,_,_,_,arm = step
            tokens,hashes = refs[avx2].get(n,([8,9,10,11],[str(i)*64 for i in range(4)]))
            doc["rows"].append(dict(case=p.point(*step),input_sha256=p.ids_hash(bank["directory"][:n]),
                tokens=tokens.copy(),text="synthetic",clock=[float(10*ix+1+i) for i in range(6)],
                timings=dict(prompt_n=n,cache_n=0,predicted_n=4,prompt_ms=1.,predicted_ms=1.),
                parked_ticks=0,finish="limit",truncated=False))
            events = doc["launches"][arm]["events"]
            for i,(token,digest) in enumerate(zip(tokens,hashes)):
                pos,first = n+i-1,int(i==0)
                count,start = (n,0) if first else (1,pos)
                events.append(f"llmcpu slots view 0 {count} 0 {start} {first} 1 {count*first}")
                if first and n==512 and arm=="wide" and not avx2:
                    events.extend([four.PACK,four.MARK,four.MASK])
                events.extend([f"llmcpu slots scores 0 {pos} {first} 151936 {digest}",f"llmcpu delivered {token}"])
        for arm,launch in doc["launches"].items():
            launch["counts"] = p.counts([r for r in doc["rows"] if r["case"]["arm"]==arm])
        doc["summary"] = p.evaluate(doc)
        return doc


class Four(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = [example(False),example(True)]

    def test_identity(self):
        for avx2 in (True,False):
            doc = self.docs[avx2]
            four.verify(doc,avx2=avx2)
            with self.assertRaises(ValueError):
                four.verify(doc,avx2=not avx2)
            self.assertEqual(doc["summary"]["compared_fp32"],1_823_232)
            self.assertEqual(doc["settings"]["ctx"],4096)
            for launch in doc["launches"].values():
                self.assertEqual(launch["counts"]["prompt_tokens_total"],6144)
                self.assertEqual(launch["counts"]["prompt_tokens_cached_total"],0)

    def test_dispatch(self):
        with four.driver() as (p,_,_,refs):
            for marker in (four.PACK,four.MARK,four.MASK):
                for arm,avx2 in (("wide",True),("wide",False),("plain",False)):
                    bad = deepcopy(self.docs[avx2])
                    events = bad["launches"][arm]["events"]
                    if avx2 or arm=="plain":
                        events.append(marker)
                    else:
                        events.remove(marker)
                    with self.assertRaises(ValueError):
                        four.check(p,bad,refs,avx2)
            for change in (
                lambda d:d["tools"].pop("four.py"),
                lambda d:d["sources"].pop("src/desktop/fa512.inc"),
                lambda d:d["bank"]["directory"].reverse(),
                lambda d:d["rows"][0]["timings"].update(cache_n=1,prompt_n=511),
                lambda d:d["rows"][0].update(text="different"),
                lambda d:d["rows"][-1].update(truncated=True),
                lambda d:d["launches"]["wide"]["env"].update(LLMCPU_FA512_MAX="1"),
                lambda d:d["launches"]["plain"]["events"].append("llmcpu paired KV"),
                lambda d:d["launches"]["wide"]["events"].pop(0),
            ):
                bad = deepcopy(self.docs[False])
                change(bad)
                with self.assertRaises(ValueError):
                    four.check(p,bad,refs,False)

    def test_shared_score_drift(self):
        with four.driver() as (p,_,_,refs):
            for avx2 in (True,False):
                for n in (2048,3584):
                    bad = deepcopy(self.docs[avx2])
                    for launch in bad["launches"].values():
                        events = launch["events"]
                        index, = [i for i,e in enumerate(events) if e.startswith(f"llmcpu slots scores 0 {n-1} 1 ")]
                        events[index] = events[index][:-64]+"a"*64
                    bad["summary"] = p.evaluate(bad)
                    with self.assertRaisesRegex(ValueError,"Different earlier 4B score vectors"):
                        four.check(p,bad,refs,avx2)

    def test_launcher(self):
        class Stop(Exception): pass
        root = (SOURCE or four.windows.ROOT).resolve()
        with patch.object(sys,"path",[str(root/"tests"),*sys.path]), four.driver() as (p,serve,_,_):
            import slot_replay as rr
            self.assertEqual(rr.ROOT,root)
            if SOURCE:
                self.assertEqual(p.source(root),p.PINS)
            args = SimpleNamespace(binary=Path(__file__).resolve(),model=Path("/unused")/p.FILENAME)
            for avx2 in (True,False):
                cfg = p.config("check","mapped",avx2)
                for arm in four.ARMS:
                    rec = {}
                    with ExitStack() as stack,patch.object(subprocess,"Popen",side_effect=Stop) as spawn,\
                            self.assertRaises(Stop):
                        serve.start(stack,rr,args,cfg,arm,rec)
                    self.assertEqual(spawn.call_args.args[0][0],str(args.binary))
                    self.assertEqual(rec["env"],p.controls(cfg,arm))
                    self.assertEqual(rec["flags"],p.flags("mapped"))
                    self.assertIn("--no-cache-prompt",rec["flags"])
                    keys = {k for k in rec["env"] if k.startswith(("LLMCPU_FA512","LLMCPU_KV512"))}
                    wanted = {"LLMCPU_FA512","LLMCPU_FA512_PACK","LLMCPU_FA512_MASK"}
                    self.assertEqual(keys,wanted if arm=="wide" else set())


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=four.PINFILE)
    parser.add_argument("--source",type=Path)
    args,rest = parser.parse_known_args()
    four.windows.read_pins(args.pins)
    SOURCE = args.source
    unittest.main(argv=[sys.argv[0],*rest])
