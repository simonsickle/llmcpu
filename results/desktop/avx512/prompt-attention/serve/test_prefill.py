"""Test the uncached prefill protocol offline, without starting a process or loading weights."""
from argparse import ArgumentParser
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import prefill as run

SOURCE = None
PINS = run.HERE/"after.sha256"
SERVER = "1"*64


def example(p,bank,anchors,proof=None,avx2=False):
    kind = "time" if proof else "check"
    cfg = p.config(kind,"mapped",avx2)
    cases = p.prompts(bank)
    launches,rows = {},[]
    for arm in run.ARMS:
        kernel = "AVX2-FMA" if avx2 else "AVX-512 VNNI"
        launches[arm] = dict(flags=p.flags("mapped"),env=p.controls(cfg,arm),masks={"0":1,"2":1,"4":1},
                             events=["llmcpu Q8_0 GEMV "+kernel],exit_status=0)
    for j,step in enumerate(p.schedule(kind)):
        n,cached,pair,place,arm = step
        tokens,scores = anchors[avx2] if n==2048 else (
            list(range(n,n+4)),[p.sha(str(i+n).encode()) for i in range(4)])
        dt = 2. if arm=="plain" else 1.
        times = dict(prompt_n=n,cache_n=0,predicted_n=4,prompt_ms=10*dt,predicted_ms=3*dt)
        rows.append(dict(case=p.point(*step),input_sha256=p.ids_hash(cases[n]),timings=times,
                         finish="limit",truncated=False,tokens=tokens.copy(),text=str(n),
                         clock=[100.*j+1+i*dt for i in range(6)],parked_ticks=0))
        events = launches[arm]["events"]
        for i,token in enumerate(tokens):
            first = int(i==0)
            pos = n+i-1
            count = n if first else 1
            if not proof:
                events.append(f"llmcpu slots view 0 {count} 0 {0 if first else pos} {first} 1 {count*first}")
            if not avx2 and arm=="wide" and n==512 and pair==-2 and first:
                events.append(run.MARK)
            if not proof:
                events.append(f"llmcpu slots scores 0 {pos} {first} {p.WIDTH} "+scores[i])
            events.append("llmcpu delivered "+str(token))
    for arm,launch in launches.items():
        launch["counts"] = p.counts([r for r in rows if r["case"]["arm"]==arm])
    doc = dict(settings=cfg,tools=p.tools(),sources=p.PINS.copy(),server_sha256=SERVER,bank=deepcopy(bank),
               launches=launches,rows=rows,proof_sha256=p.sha(proof) if proof else None,summary={})
    doc["summary"] = p.evaluate(doc,proof)
    return doc


class Prefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.p,cls.serve,cls.bank,cls.anchors = stack.enter_context(run.driver(run.read_pins(PINS)))
        cls.check = example(cls.p,cls.bank,cls.anchors)
        cls.proof = json.dumps(cls.check,separators=(",",":")).encode()
        cls.time = example(cls.p,cls.bank,cls.anchors,cls.proof)

    def validate(self,doc,proof=None,avx2=False):
        run.verify(self.p,doc,SERVER,"time" if proof else "check",self.anchors,proof,avx2)

    def test_full_work_and_order(self):
        cases = self.p.prompts(self.bank)
        self.assertEqual(list(map(len,cases.values())),[512,2048,4096])
        self.assertEqual(len({ids[0] for ids in cases.values()}),3)
        self.assertEqual(len(self.check["rows"]),6)
        self.assertEqual(len(self.time["rows"]),42)
        self.assertEqual(self.check["summary"]["compared_fp32"],1_823_232)
        for n in cases:
            rows = [r["case"] for r in self.time["rows"] if r["case"]["length"]==n]
            self.assertEqual([r["cached"] for r in rows],[0]*14)
            first = [r["arm"] for r in rows if r["pair"]>=0 and r["place"]==0]
            self.assertEqual(first.count("wide"),3)
            self.assertEqual(first.count("plain"),3)
            for name in ("prompt","first","overall"):
                summary = self.time["summary"][str(n)][name]
                self.assertEqual(summary["ratios"],[2.]*6)
                self.assertEqual(summary["plain_first"],2.)
                self.assertEqual(summary["wide_first"],2.)
        for rec in self.time["launches"].values():
            self.assertEqual(rec["counts"]["prompt_tokens_total"],46_592)
            self.assertEqual(rec["counts"]["n_decode_total"],84)
            self.assertEqual(rec["counts"]["prompt_tokens_cached_total"],0)

    def test_success_and_fallback(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            self.validate(doc,proof)
            with redirect_stdout(StringIO()) as stream:
                run.show(self.p,doc,json.dumps(doc).encode())
            self.assertIn("PASS ",stream.getvalue())
        doc = example(self.p,self.bank,self.anchors,avx2=True)
        self.validate(doc,avx2=True)
        with self.assertRaises(ValueError):
            self.validate(doc)
        doc["launches"]["wide"]["events"].append(run.MARK)
        with self.assertRaises(ValueError):
            self.validate(doc,avx2=True)
        with self.assertRaises(ValueError):
            self.p.config("time","mapped",True)

    def test_marker_position(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            for action in ("missing","late","duplicate","paired"):
                bad = deepcopy(doc)
                events = bad["launches"]["wide"]["events"]
                i = events.index(run.MARK)
                if action=="missing":
                    events.remove(run.MARK)
                elif action=="late":
                    events[i],events[i+1] = events[i+1],events[i]
                elif action=="duplicate":
                    events.append(run.MARK)
                else:
                    events.append("llmcpu paired KV AVX-512")
                with self.subTest(action=action),self.assertRaises(ValueError):
                    self.validate(bad,proof)

    def test_work_and_identity(self):
        for doc,proof in ((self.check,None),(self.time,self.proof)):
            for change in (
                lambda d:d["launches"]["plain"]["events"].append(run.MARK),
                lambda d:d["launches"]["wide"]["masks"].update({"3":1}),
                lambda d:d["launches"]["plain"].update(exit_status=1),
                lambda d:d["launches"]["wide"]["flags"].pop(),
                lambda d:d["launches"]["wide"]["env"].pop("LLMCPU_FA512"),
                lambda d:d["launches"]["wide"]["counts"].update(prompt_tokens_cached_total=1),
                lambda d:d["rows"][-1]["timings"].update(cache_n=256),
                lambda d:d["rows"][-1]["tokens"].pop(),
                lambda d:d["rows"][-1].update(text="changed"),
                lambda d:d["rows"][-1].update(finish="eos"),
                lambda d:d["rows"][-1].update(truncated=True),
                lambda d:d["rows"].reverse(),
                lambda d:d["bank"]["directory"].pop(),
                lambda d:d["sources"].pop("src/desktop/fa512.inc"),
                lambda d:d.update(server_sha256="2"*64),
            ):
                bad = deepcopy(doc)
                change(bad)
                with self.assertRaises(ValueError):
                    self.validate(bad,proof)

    def test_scores_and_timing_dependency(self):
        # Even equal digests from both servers must agree with the archived
        # 2048-token trajectory. Changing only one fails the pair check first.
        bad = deepcopy(self.check)
        for i,launch in enumerate(bad["launches"].values()):
            events = launch["events"]
            j = next(j for j,s in enumerate(events) if s.startswith("llmcpu slots scores 0 2047 1 "))
            events[j] = events[j][:-64]+"3"*64
            if not i:
                with self.assertRaisesRegex(ValueError,"Score drift"):
                    self.p.evaluate(bad)
        bad["summary"] = self.p.evaluate(bad)
        with self.assertRaisesRegex(ValueError,"Different archived"):
            self.validate(bad)
        with self.assertRaises(ValueError):
            self.validate(self.time,self.proof+b" ")
        for change in (lambda r:r.update(parked_ticks=2),lambda r:r["clock"].reverse(),
                       lambda r:r["case"].update(place=7),lambda r:r["timings"].update(prompt_ms=0)):
            bad = deepcopy(self.time)
            change(bad["rows"][-1])
            with self.assertRaises(ValueError):
                self.validate(bad,self.proof)

    def test_stream(self):
        def chunks(client,url,payload):
            self.assertEqual(url,"/completion")
            self.assertIs(payload["cache_prompt"],False)
            self.assertEqual(payload["n_predict"],4)
            for k in range(4):
                yield float(k),dict(tokens=[k],index=0,id_slot=0,stop=False,content="x")
            yield 5.,dict(tokens=[],index=0,id_slot=0,stop=True,content="",stop_type="limit",truncated=False,
                          generation_settings=dict(temperature=0,ignore_eos=True,n_predict=4,backend_sampling=False),
                          timings=dict(prompt_n=512,predicted_n=4,prompt_ms=1.,predicted_ms=2.))
        rr = SimpleNamespace(local=SimpleNamespace(events=chunks))
        case = self.p.point(*next(self.p.schedule("check")))
        with patch.object(self.serve,"ticks",return_value=0):
            row = self.serve.send(rr,None,None,case,self.p.prompts(self.bank)[512])
        self.assertEqual(row["tokens"],list(range(4)))
        self.assertEqual(row["finish"],"limit")
        self.assertIs(row["truncated"],False)
        self.assertIs(rr.local.events,chunks)

    def test_launcher(self):
        class Stop(Exception): pass
        def stop(*args,**kwargs): raise Stop
        source = (SOURCE or run.ROOT).resolve()
        sys.path.insert(0,str(source/"tests"))
        import slot_replay as rr
        self.assertEqual(rr.ROOT,source)
        if SOURCE:
            self.assertEqual(self.p.source(source),self.p.PINS)
        args = SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/self.p.FILENAME)
        for kind,avx2 in (("check",True),("check",False),("time",False)):
            cfg = self.p.config(kind,"mapped",avx2)
            for arm in run.ARMS:
                receipt = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary),self.assertRaises(Stop):
                    self.serve.start(stack,rr,args,cfg,arm,receipt)
                env = receipt["env"]
                self.assertEqual(env,self.p.controls(cfg,arm))
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)
                self.assertEqual(env.get("LLMCPU_FA512"),"1" if arm=="wide" else None)
                self.assertNotIn("LLMCPU_KV512",env)
                self.assertIn("--no-cache-prompt",receipt["flags"])
                self.assertEqual(receipt["flags"].count("8192"),2)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    parser.add_argument("--source",type=Path)
    args,rest = parser.parse_known_args()
    PINS,SOURCE = args.pins,args.source
    unittest.main(argv=[sys.argv[0],*rest])
