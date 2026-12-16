"""Offline controls using the earlier 0.6B graph records and artificial launch clocks."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
from pathlib import Path
import sys
import unittest

import large as r


PINS = None
OLD = r.D/"grammar-qwen/forecast/stream/raw"
FIXTURES = {
    "check":("proof","cac39286c50c3ae84c085cfbd65e1a5dd82b35f712e074d9a4508b5de7979052"),
    "avx2":("avx2","af63e612b24a567e6d868565d7022b99768fd069917bbd738a66993404363ac6")
}


def diagnostic(phase,closed):
    # Reuse real rejection, clipping and reset traces. These fixtures
    # exercise the verifier only and are never admitted as live results.
    key,h = FIXTURES[phase]
    data = (OLD/f"stream118-q3-{key}.json.gz").read_bytes()
    r.need(r.digest(data)==h,"Changed synthetic test input")
    old = r.p.parse(gzip.decompress(data))["rounds"][0]
    runs = {}
    for arm in r.ARMS:
        run = old["runs"][arm]
        source = iter(run["events"])
        by_case = {}
        for row in run["rows"]:
            trace = r.p.events_for(source,row["timings"]["predicted_n"])
            by_case.setdefault(row["case"],[]).append((row,trace))
        rows,events = [],[]
        for name in ("plain",*r.CASES,"plain"):
            row,trace = by_case[name].pop(0)
            if closed and name=="list":
                row["text"] = "[]"
            rows.append(row)
            events.extend(trace)
        signals = [s.replace("qwen3-0.6b",r.MODEL) for s in run["signals"]]
        runs[arm] = dict(run,rows=rows,events=events,signals=signals)
    return dict(order=list(r.ARMS),cases=list(r.CASES),runs=runs)


def command(arm,ref,index):
    ids,proposal = ref["identity"],ref["proposal"]
    n = list(r.ARMS).index(arm)
    start = (3*index+1)*10**9
    t = dict(prompt_n=len(ids["prompt"]),predicted_n=len(ids["output"]),
             draft_n=proposal["offered"],draft_n_accepted=proposal["accepted"])
    reply = dict(text=ids["text"],finish="stop",ttft_s=.02,visible_s=.04,
                 wall_s=.6-.05*n,timings=t,chunk_gap_max_ms=5+n+index%2)
    markers = ["llmcpu AVX-512 VNNI"]
    if arm!="direct":
        markers += ["llmcpu verification order 15","llmcpu checked grammar head "+r.MODEL]
    report = dict(batch=r.cmd.POOL.copy(),weights="mapped",setup_s=.25,chat=reply,
                  evidence=markers+r.cmd.trace(proposal))
    status = [r.MODEL+r.cmd.STATUS] if n>=2 else []
    return dict(arm=arm,argv=r.argv(arm),stdout=reply["text"]+"\n",exit=0,status=status,report=report,
                clock_ns=[start,start+400000000+n*50000,start+1200000000-n*50000000])


def fixture(phase,proof=None,fallback=None,*,closed=False):
    doc = dict(phase=phase,config=r.config(phase,PINS),rounds=[],proof_sha256=None,fallback_sha256=None)
    if phase=="time":
        doc.update(proof_sha256=r.digest(proof),fallback_sha256=r.digest(fallback))
        refs = r.reference(PINS,proof,fallback)
        for i,order in enumerate(r.ORDER):
            launches = {k:command(k,refs[k]["list"],4*i+j) for j,k in enumerate(order)}
            doc["rounds"].append(dict(order=list(order),cases=["list"],runs=launches))
        doc["summary"] = r.times(doc,refs)
    else:
        doc["rounds"].append(diagnostic(phase,closed))
        doc["summary"] = r.score_doc(doc)[0]
    return doc


class Controller(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.auto = fixture("check")
        cls.refs = (r.encode(cls.auto),r.encode(fixture("avx2")))
        cls.clock = fixture("time",*cls.refs)

    def reject(self,object_,edit):
        item = deepcopy(object_)
        edit(item)
        refs = self.refs if object_ is self.clock else ()
        with self.assertRaises(ValueError):
            r.validate(r.encode(item),PINS,*refs)

    def test_diagnostics(self):
        self.assertTrue(r.gate(PINS,*self.refs))
        for raw in self.refs:
            doc = r.validate(raw,PINS)
            result = doc["summary"]
            self.assertTrue(result["list"]["strict"])
            self.assertFalse(result["clipped"]["strict"])
            self.assertEqual(result["clipped"]["answer"],27)
            self.assertEqual(result["list"]["fp32_per_arm"],121*151936)
            self.assertTrue(any(x["accepted"]<x["offered"] for x in result["reverse"]["arms"].values()))
            self.assertTrue(r.console(doc).endswith(("PASS "+r.digest(raw)+"\n").encode()))

    def test_pin_set(self):
        files = r.table(PINS)
        parent = r.table(r.PARENT.read_bytes())
        self.assertEqual(len(files),359)
        for k in (r.DRIVER,r.BINARY,*r.CHANGED,"scripts/batch_prompts.py",r.cmd.SCHEMA):
            copy = files.copy()
            if k in r.CHANGED:
                copy[k] = parent[k]
            elif k==r.BINARY:
                del copy[k]
            else:
                copy[k] = "0"*64
            with self.subTest(k=k), self.assertRaises(ValueError):
                r.identity(r.ledger(copy))
        with self.assertRaises(ValueError):
            r.table(PINS+PINS.splitlines(True)[-1])

    def test_gate(self):
        bad = fixture("check",closed=True)
        self.assertFalse(r.gate(PINS,r.encode(bad),self.refs[1]))
        with self.assertRaises(ValueError):
            r.reference(PINS,r.encode(bad),self.refs[1])
        for arm in ("medium","both"):
            for kind in ("seed","wide"):
                result = deepcopy(self.auto["summary"])
                result["list"]["arms"][arm]["selected"][kind] = 0
                self.assertFalse(r.approved(result))
        for args in (self.refs[::-1],(self.refs[0],None),(None,self.refs[1])):
            with self.assertRaises(ValueError):
                r.gate(PINS,*args)
        self.reject(bad,lambda d:d["summary"].update(gate_open=True))

    def test_score_and_id_checks(self):
        for prefix in (r.p.SCORE,r.p.DELIVER,r.p.BATCH,r.p.SCHEMA+"wide "):
            def corrupt(doc):
                events = doc["rounds"][0]["runs"]["medium"]["events"]
                idx = next(i for i,v in enumerate(events) if v.startswith(prefix))
                val = "0"*64 if prefix==r.p.SCORE else "32" if prefix.startswith(r.p.SCHEMA) else "0"
                events[idx] = events[idx].rsplit(" ",1)[0]+" "+val
            self.reject(self.auto,corrupt)
        self.reject(self.auto,lambda d:d["rounds"][0]["runs"]["direct"].update(signals=[]))
        self.reject(self.auto,lambda d:d["rounds"][0]["runs"]["both"].update(limit=31))
        self.reject(self.auto,lambda d:d["rounds"][0]["runs"]["schema"]["rows"][1].update(finish="length"))

    def test_timing(self):
        result = r.validate(r.encode(self.clock),PINS,*self.refs)
        self.assertEqual(r.console(result),r.console(self.clock))
        stats = result["summary"]["command_ms"]
        self.assertEqual(len(stats["pairs"]),6)
        self.assertEqual(stats["pairs"]["direct/both"]["wins"],4)
        for arm in r.ARMS:
            self.assertEqual(sorted(o.index(arm) for o in r.ORDER),list(range(4)))
            for other in set(r.ARMS)-{arm}:
                self.assertEqual(sum(o.index(arm)<o.index(other) for o in r.ORDER),2)
        self.assertEqual(r.argv("medium")[-2:],["--draft-tokens","31"])
        self.assertNotIn("--draft-tokens",r.argv("both"))
        with self.assertRaises(ValueError):
            r.validate(r.encode(self.clock),PINS,*self.refs[::-1])

    def test_fresh_command(self):
        def arm(doc):
            return doc["rounds"][0]["runs"]["medium"]
        for field,bad in (("argv",r.argv("both")),("stdout","[]\n"),("exit",1),("status",[]),
                          ("clock_ns",[10,11,12]),("clock_ns",[1,2,4*10**10])):
            self.reject(self.clock,lambda d:arm(d).update({field:bad}))
        self.reject(self.clock,lambda d:arm(d)["report"]["evidence"].append("llmcpu delivered 1"))
        self.reject(self.clock,lambda d:arm(d)["report"]["chat"]["timings"].update(draft_n=0))
        self.reject(self.clock,lambda d:arm(d)["report"]["chat"].update(chunk_gap_max_ms=-1))
        self.reject(self.clock,lambda d:arm(d)["report"]["batch"].update(threads=2))

    def test_order_and_summary(self):
        self.reject(self.clock,lambda d:d["rounds"].reverse())
        self.reject(self.clock,lambda d:d["rounds"][0]["runs"].pop("schema"))
        self.reject(self.clock,lambda d:d["summary"]["command_ms"]["pairs"]["direct/both"].update(paired=1))
        self.reject(self.clock,lambda d:d.update(proof_sha256="0"*64))


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,remaining = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*remaining])
