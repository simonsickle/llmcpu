"""Check the paired attention boundary, cache ownership and timings with synthetic data."""
from argparse import ArgumentParser
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import medium as f

PINS = None


def example(row,phase):
    n,cached = row["n"],row["cached"]
    trace = []
    for i,tok in enumerate(row["tokens"]):
        pos = n-1+i
        if phase=="check":
            size = 1 if i else n-cached
            trace.append(f"llmcpu slots view 0 {size} 0 {pos+1-size} {int(not i)} 1 {size if not i else 0}")
        if i==2 and n==1023 and row["arm"]=="mid":
            trace.extend([f.MARK,f.HINT,f.MID])
        if phase=="check":
            trace.append(f"llmcpu slots scores 0 {pos} {int(not i)} 151936 {pos:064x}")
            trace.append(f"llmcpu delivered {tok}")
    return trace


def fixture(pins,phase="check",proof=None):
    if phase=="time" and proof is None:
        proof = f.encode(fixture(pins))
    doc = dict(phase=phase,proof_sha256=f.digest(proof) if proof else None,config=f.config(phase,pins),
               launches={},rows=[],summary={})
    kernels = sorted(["llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu greedy AVX2",
                      "llmcpu tiled attention AVX-512","llmcpu tiled attention K pack AVX-512",
                      "llmcpu tiled attention mask AVX-512"])
    for arm in f.ARMS:
        doc["launches"][arm] = dict(flags=f.FLAGS.copy(),controls=f.controls(phase,arm),exit_status=0,
                                   slot=f.SLOT.copy(),trace=[],kernels=kernels[:],masks={"0":2,"2":2,"4":2,"0,2,4":8})
    for serial,(n,cached,pair,place,arm) in enumerate(f.schedule(phase),1):
        clocks = None
        if pair>=0:
            unit = (3 if arm=="paired" else 2)*10**6
            clocks = dict(start_ns=serial*10**9,arrival_ns=[unit*i for i in range(1,33)],wall_ns=33*unit,
                          prompt_ms=unit/1e6,decode_ms=unit*31/1e6)
        row = dict(n=n,cached=cached,pair=pair,place=place,arm=arm,parked_ticks=0,clocks=clocks,
                   prompt_n=n-cached,predicted_n=32,stop="limit",text="fixture",tokens=list(range(n,n+32)),
                   input_sha256=f.digest(f.encode(f.prompts()[n])))
        doc["rows"].append(row)
        doc["launches"][arm]["trace"].extend(example(row,phase))
    for arm in f.ARMS:
        doc["launches"][arm]["counts"] = f.totals([r for r in doc["rows"] if r["arm"]==arm])
    doc["summary"] = f.summary(doc,f.validate(proof,pins) if proof else None)
    return doc


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = fixture(PINS)
        cls.proof = f.encode(cls.check)
        cls.timing = fixture(PINS,"time",cls.proof)

    def reject(self,where,value,timed=False):
        doc = deepcopy(self.timing if timed else self.check)
        dest = doc
        for k in where[:-1]:
            dest = dest[k]
        self.assertNotEqual(dest[where[-1]],value)
        dest[where[-1]] = value
        with self.assertRaises(ValueError):
            f.validate(f.encode(doc),PINS,self.proof if timed else None)

    def test_deployment(self):
        f.identity(PINS)
        files = f.table(PINS)
        for name in (f.DRIVER,"scripts/local.py","tests/paired_attention.inc"):
            changed = f.OLD.get(name,"0"*64)
            with self.assertRaises(ValueError):
                f.identity(f.ledger(files|{name:changed}))
        for changed in ({"../replacement":"c"*64},{"scripts/x.py":"a"*64}):
            with self.assertRaises(ValueError):
                f.identity(f.ledger(files|changed))
        files.pop(f.BINARY)
        with self.assertRaises(ValueError):
            f.identity(f.ledger(files))
        self.reject(["config","build","server"],f.digest(PINS))
        self.reject(["config","ubatch"],512)

    def test_prompt_work(self):
        bank = f.prompts()
        for x,y,shared in ((1023,1025,768),(1025,1537,1024),(1537,1793,1536)):
            self.assertEqual((len(bank[x]),len(bank[y])),(x,y))
            self.assertEqual(next(i for i,(a,b) in enumerate(zip(bank[x],bank[y])) if a!=b),shared)
        for doc,proof,prompt,cached in [(self.check,None,2053,7680),(self.timing,self.proof,2077,42496)]:
            f.validate(f.encode(doc),PINS,proof)
            for launch in doc["launches"].values():
                self.assertEqual(launch["counts"]["prompt_tokens_total"],prompt)
                self.assertEqual(launch["counts"]["prompt_tokens_cached_total"],cached)
        self.assertEqual(self.check["summary"]["fp32"],34033664)
        self.assertEqual(len(self.timing["rows"]),62)
        self.reject(["rows",2,"cached"],4096)
        self.reject(["rows",3,"prompt_n"],258)
        self.reject(["rows",9,"input_sha256"],"e"*64)
        self.reject(["launches","paired","counts","n_decode_total"],84)

    def test_launch_and_dispatch(self):
        base = ["launches","mid"]
        for name,value in (("flags",[]),("exit_status",1),("masks",{"0":1,"4":1}),("kernels",[])):
            self.reject(base+[name],value)
        self.reject(base+["controls","LLMCPU_KV512_MID"],"0")
        self.reject(base+["slot","n_ctx"],4096)
        for phase,source in ((False,self.check),(True,self.timing)):
            trace = source["launches"]["mid"]["trace"]
            self.reject(base+["trace"],[s for s in trace if s!=f.HINT],phase)
            self.reject(base+["trace"],[s for s in trace if s!=f.MID],phase)
            self.reject(["launches","paired","trace"],trace,phase)
        trace = self.check["launches"]["mid"]["trace"][:]
        i = trace.index(f.MID)
        trace[i-1],trace[i] = trace[i],trace[i-1]
        self.reject(base+["trace"],trace)

    def test_vocabulary_and_deliveries(self):
        source = self.check["launches"]["paired"]["trace"]
        for prefix in ("llmcpu slots view ","llmcpu slots scores ","llmcpu delivered "):
            i = next(i for i,s in enumerate(source) if s.startswith(prefix))
            self.reject(["launches","paired","trace",i],source[i]+"0")
        i = next(i for i,s in enumerate(source) if s.startswith("llmcpu slots scores "))
        self.reject(["launches","paired","trace",i],source[i][:-64]+"1"*64)
        self.reject(["rows",7,"tokens",3],1)
        self.reject(["rows",1,"text"],"Changed")
        self.reject(["rows",0,"stop"],"eos")

    def test_rounds(self):
        s = self.timing["summary"]["metrics"]
        for size in ("1025","1537","1793"):
            m = s[size]["body_ms"]
            self.assertEqual((m["paired_ms"],m["mid_ms"]),(93,62))
            self.assertEqual((m["median_ratio"],m["combined"],m["wins"]),(1.5,1.5,8))
            self.assertEqual((m["paired_first"],m["mid_first"]),(1.5,1.5))
            self.assertEqual(m["ratios"],[1.5]*8)
        self.reject(["summary","metrics","1025","body_ms","wins"],7,True)
        self.reject(["rows",6,"place"],1,True)
        self.reject(["rows",6,"pair"],1,True)
        self.reject(["rows",6,"arm"],"mid",True)
        self.reject(["rows",6,"parked_ticks"],2,True)
        self.reject(["rows",20,"tokens",1],3,True)

    def test_clocks(self):
        base = ["rows",6,"clocks"]
        self.assertIsNone(self.timing["rows"][5]["clocks"])
        self.reject(base+["arrival_ns",3],1,True)
        self.reject(base+["arrival_ns",31],49_000_000,True)
        self.reject(base+["wall_ns"],96_000_000,True)
        self.reject(base+["decode_ms"],5000,True)
        self.reject(base+["prompt_ms"],5000,True)
        self.reject(["rows",7,"clocks","start_ns"],7_001_000_000,True)
        self.reject(["rows",2,"clocks"],self.timing["rows"][6]["clocks"],True)

    def test_first_visible_key(self):
        events = self.check["launches"]["mid"]["trace"]
        start = events.index(f.MARK)
        self.assertEqual(events[start-1],"llmcpu slots view 0 1 0 1024 0 1 0")
        self.assertEqual(events[start:start+3],[f.MARK,f.HINT,f.MID])
        self.assertTrue(events[start+3].startswith("llmcpu slots scores 0 1024 0 151936 "))
        for move in (-3,3):
            changed = events[:]
            markers = changed[start:start+3]
            del changed[start:start+3]
            changed[start+move:start+move] = markers
            self.reject(["launches","mid","trace"],changed)

    def test_stream(self):
        parts = [dict(index=0,id_slot=0,content="word",tokens=[i],stop=False) for i in range(32)]
        parts.append(dict(index=0,id_slot=0,content="",tokens=[],stop=True,stop_type="limit",truncated=False,
                          generation_settings=dict(temperature=0,seed=1,ignore_eos=True,n_predict=32,backend_sampling=False),
                          timings=dict(prompt_n=1,cache_n=1024,predicted_n=32,prompt_ms=.9,predicted_ms=31.)))
        def request(path,payload):
            self.assertEqual(path,"/completion")
            self.assertEqual(payload,dict(id_slot=0,prompt=f.prompts()[1025],n_predict=32,temperature=0,seed=1,
                                          ignore_eos=True,cache_prompt=True,return_tokens=True,stream=True))
            return nullcontext([b"data: "+f.encode(x) for x in parts])
        def read():
            client = type("Client",(),{"request":staticmethod(request)})()
            with patch.object(f,"ticks",return_value=0),\
                    patch.object(f,"perf_counter_ns",side_effect=range(10**6,40*10**6,10**6)):
                return f.send(client,None,(1025,1024,0,0,"paired"))
        row = read()
        self.assertEqual(row["tokens"],list(range(32)))
        self.assertEqual(row["text"],"word"*32)
        self.assertEqual(f.measurements(row),dict(first_ms=1.,body_ms=31.,wall_ms=34.,decode_ms=31.))
        parts[-1]["timings"]["cache_n"] = 0
        with self.assertRaises(ValueError):
            read()

    def test_proof_binding(self):
        raw = f.encode(self.timing)
        for other in (None,self.proof+b"\n",raw):
            with self.assertRaises(ValueError):
                f.validate(raw,PINS,other)
        with self.assertRaises(ValueError):
            f.validate(self.proof,PINS,self.proof)
        self.reject(["proof_sha256"],"4"*64,True)
        self.reject(["launches","paired","trace"],self.check["launches"]["paired"]["trace"],True)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,remaining = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*remaining])
