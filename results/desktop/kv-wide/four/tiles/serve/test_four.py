"""Exercise the 4B HTTP contract without loading weights or starting a server."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack,redirect_stdout
from copy import deepcopy
from io import StringIO
import itertools
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import four

SOURCE=None
PINS=four.HERE/"after.sha256"
SERVER="1"*64


def example(p,ids,anchors,proof=None,avx2=False):
    kind="time" if proof else "check"
    cfg=p.config(kind,"mapped",avx2)
    bank=dict(directory=ids)
    cases=p.prompts(bank)
    launches={}
    for arm in p.arms(kind):
        kernel="AVX2" if avx2 else "AVX-512 VNNI"
        launches[arm]=dict(flags=p.flags("mapped"),env=p.controls(cfg,arm),masks={"0":1,"2":1,"4":1},
                           rss_kib=12345,events=["llmcpu Q4_K raw GEMV "+kernel],exit_status=0)
    rows=[]
    for j,step in enumerate(p.schedule(kind)):
        n,cached,pair,place,arm=step
        tokens,scores=anchors[n] if n in anchors else (
            list(range(n,n+17)),[p.sha(str(i+n).encode()) for i in range(17)])
        dt={"plain":4.,"wide":4.,"hint":2.,"tile":1.,"both":0.5}[arm]
        times=dict(prompt_n=n-cached,cache_n=cached,predicted_n=17,prompt_ms=2*dt,predicted_ms=16*dt)
        rows.append(dict(case=p.point(*step),input_sha256=p.ids_hash(cases[n]),timings=times,
                         tokens=tokens.copy(),text=str(n),clock=[j*128.+1+i*dt for i in range(19)],
                         parked_ticks=0))
        events=launches[arm]["events"]
        for i,token in enumerate(tokens):
            first=int(i==0)
            pos=n+i-1
            size=n-cached if first else 1
            if not proof:
                events.append(f"llmcpu slots view 0 {size} 0 {cached if first else pos} {first} 1 {first*size}")
            if not avx2 and arm!="plain" and pos==2048 and p.MARK not in events:
                events.append(p.MARK)
                if arm in ("hint","both"):
                    events.append(four.h.HINT)
                events.append(four.FOUR)
                if arm in ("tile","both"):
                    events.append(four.INTERLEAVE)
            if not proof:
                events.append(f"llmcpu slots scores 0 {pos} {first} {p.WIDTH} "+scores[i])
            events.append("llmcpu delivered "+str(token))
    for arm,launch in launches.items():
        launch["counts"]=p.counts([r for r in rows if r["case"]["arm"]==arm])
    doc=dict(settings=cfg,tools=p.tools(),sources=p.PINS.copy(),server_sha256=SERVER,bank=bank,
             launches=launches,rows=rows,proof_sha256=p.sha(proof) if proof else None,summary={})
    doc["summary"]=p.evaluate(doc,proof)
    return doc


class TestFour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack=ExitStack()
        cls.addClassCleanup(stack.close)
        cls.p,cls.serve,cls.ids,cls.anchors=stack.enter_context(four.driver(four.read_pins(PINS)))
        cls.check=example(cls.p,cls.ids,cls.anchors)
        cls.proof=json.dumps(cls.check,separators=(",",":")).encode()
        cls.time=example(cls.p,cls.ids,cls.anchors,cls.proof)

    def validate(self,doc,proof=None,avx2=False):
        four.verify(self.p,doc,SERVER,"time" if proof else "check",self.anchors,proof,avx2)

    def test_plan(self):
        rounds=[four.order(i) for i in range(8)]
        self.assertEqual(len(set(rounds)),8)
        self.assertEqual(tuple(self.check["launches"]),four.ARMS)
        self.assertEqual(tuple(self.time["launches"]),four.TIMED)
        self.assertEqual(four.ARMS,("plain","wide","hint","tile","both"))
        self.assertEqual(four.TIMED,("wide","hint","tile","both"))
        for r in rounds:
            self.assertCountEqual(r,four.TIMED)
        for place in range(4):
            self.assertEqual(Counter(r[place] for r in rounds),Counter({arm:2 for arm in four.TIMED}))
        self.assertEqual(Counter(pair for r in rounds for pair in zip(r,r[1:])),
                         Counter({pair:2 for pair in itertools.permutations(four.TIMED,2)}))
        for a,b in four.PAIRS:
            self.assertEqual(sum(r.index(a)<r.index(b) for r in rounds),4)
        self.assertEqual(len(self.check["rows"]),20)
        self.assertEqual(len(self.time["rows"]),80)
        self.assertEqual(self.check["summary"]["compared_fp32"],10331648)
        cases=self.p.prompts(self.check["bank"])
        self.assertEqual(cases[2049][:2048],cases[3584][:2048])
        self.assertNotEqual(cases[2049][-1],cases[3584][2048])
        for n in four.BASES:
            self.assertNotEqual(cases[n+1][-1],self.anchors[n][0][0])
            pairs=self.time["summary"][str(n+1)]
            for key,expected in (("wide_over_hint",2.),("wide_over_tile",4.),("wide_over_both",8.),
                                 ("hint_over_tile",2.),("hint_over_both",4.),("tile_over_both",2.)):
                values=pairs[key]["decode"]
                self.assertEqual(values["ratios"],[expected]*8)
                self.assertEqual(values["base_first"],expected)
                self.assertEqual(values["candidate_first"],expected)

    def test_success(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            self.validate(doc,proof)
            with redirect_stdout(StringIO()) as stream:
                four.show(self.p,self.serve,doc,json.dumps(doc).encode())
            self.assertIn("PASS ",stream.getvalue())
        doc=example(self.p,self.ids,self.anchors,avx2=True)
        self.validate(doc,avx2=True)
        doc["launches"]["both"]["events"].append(four.INTERLEAVE)
        with self.assertRaises(ValueError):
            self.validate(doc,avx2=True)
        doc=deepcopy(self.check)
        doc["launches"]["plain"]["events"].append(four.FOUR)
        with self.assertRaises(ValueError):
            self.validate(doc)

    def test_dispatch(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            for marker in (self.p.MARK,four.FOUR,four.h.HINT,four.INTERLEAVE):
                for action in ("missing","reordered","duplicate"):
                    bad=deepcopy(doc)
                    events=bad["launches"]["both"]["events"]
                    i=events.index(marker)
                    if action=="missing":
                        events.remove(marker)
                    if action=="reordered":
                        events[i],events[i+1]=events[i+1],events[i]
                    if action=="duplicate":
                        events.append(marker)
                    with self.assertRaises(ValueError):
                        self.validate(bad,proof)
            for change in (
                lambda d:d["launches"]["tile"]["events"].remove(four.INTERLEAVE),
                lambda d:d["launches"]["hint"]["events"].append(four.INTERLEAVE),
                lambda d:d["launches"]["tile"]["events"].append(four.h.HINT),
                lambda d:d["launches"]["both"]["env"].pop("LLMCPU_KV512_INTERLEAVE"),
                lambda d:d["launches"]["tile"]["env"].update(LLMCPU_KV512_PREFETCH="1"),
                lambda d:d["launches"]["wide"]["events"].append(four.h.HINT),
                lambda d:d["launches"]["hint"].update(rss_kib=0),
                lambda d:d["launches"]["tile"].update(exit_status=1),
                lambda d:d["launches"]["hint"]["flags"].pop(),
                lambda d:d["launches"]["wide"]["counts"].update(prompt_tokens_total=2048),
                lambda d:d["rows"][-1]["timings"].update(cache_n=0),
                lambda d:d["rows"][-1]["tokens"].pop(),
                lambda d:d["rows"].reverse(),
                lambda d:d["bank"]["directory"].pop(),
                lambda d:d["sources"].pop("src/desktop/kv512.inc"),
            ):
                bad=deepcopy(doc)
                change(bad)
                with self.assertRaises(ValueError):
                    self.validate(bad,proof)

    def test_anchor(self):
        # Consistent changes across all five servers still have to match the independent comparison.
        bad=deepcopy(self.check)
        for launch in bad["launches"].values():
            events=launch["events"]
            i=next(i for i,s in enumerate(events) if s.startswith("llmcpu slots scores 0 2048 0 "))
            events[i]=events[i][:-64]+"3"*64
        bad["summary"]=self.p.evaluate(bad)
        with self.assertRaisesRegex(ValueError,"earlier 4B score"):
            self.validate(bad)

    def test_clocks(self):
        with self.assertRaises(ValueError):
            self.validate(self.time,self.proof+b" ")
        for change in (lambda r:r.update(parked_ticks=2),lambda r:r["clock"].reverse(),
                       lambda r:r["case"].update(place=7),lambda r:r.update(text="changed")):
            bad=deepcopy(self.time)
            change(bad["rows"][-1])
            with self.assertRaises(ValueError):
                self.validate(bad,self.proof)

    def test_launcher(self):
        class Stop(Exception): pass
        def stop(*args,**kwargs): raise Stop
        source=(SOURCE or four.ROOT).resolve()
        sys.path.insert(0,str(source/"tests"))
        import slot_replay as rr
        self.assertEqual(rr.ROOT,source)
        if SOURCE:
            self.assertEqual(self.p.source(source),self.p.PINS)
        args=SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/four.FILENAME)
        for kind,avx2 in (("check",True),("check",False),("time",False)):
            cfg=self.p.config(kind,"mapped",avx2)
            for arm in self.p.arms(kind):
                receipt={}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary),self.assertRaises(Stop):
                    self.serve.start(stack,rr,args,cfg,arm,receipt)
                self.assertEqual(receipt["env"],self.p.controls(cfg,arm))
                self.assertEqual(receipt["env"].get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)
                self.assertEqual(receipt["env"].get("LLMCPU_KV512"),None if arm=="plain" else "1")
                self.assertEqual(receipt["env"].get("LLMCPU_KV512_PREFETCH"),"1" if arm in ("hint","both") else None)
                self.assertEqual(receipt["env"].get("LLMCPU_KV512_INTERLEAVE"),"1" if arm in ("tile","both") else None)


if __name__=="__main__":
    parser=ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    parser.add_argument("--source",type=Path)
    args,rest=parser.parse_known_args()
    PINS,SOURCE=args.pins,args.source
    unittest.main(argv=[sys.argv[0],*rest])
