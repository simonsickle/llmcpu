"""Exercise the Qwen3 4B paired-attention protocol using synthetic outputs and clocks."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import four as f

PINS = None


def example(row,phase):
    n,cached = row["n"],row["cached"]
    trace = []
    for i,tok in enumerate(row["tokens"]):
        pos = n-1+i
        if phase=="check":
            size = 1 if i else n-cached
            trace.append(f"llmcpu slots view 0 {size} 0 {pos+1-size} {int(not i)} 1 {size if not i else 0}")
        if pos==4095 and n==4095:
            trace.extend([f.MARK,f.HINT,f.FOUR])
        if pos==4096 and n==4095 and row["arm"]=="long":
            trace.append(f.LONG)
        if phase=="check":
            trace.append(f"llmcpu slots scores 0 {pos} {int(not i)} 151936 {pos:064x}")
            trace.append(f"llmcpu delivered {tok}")
    return trace


def fixture(proof=None):
    phase = "time" if proof else "check"
    doc = dict(phase=phase,proof_sha256=f.digest(proof) if proof else None,config=f.config(phase,PINS),
               launches={},rows=[],summary={})
    kernels = sorted(["llmcpu Q4_K raw GEMV AVX-512 VNNI","llmcpu greedy AVX2",
                      "llmcpu tiled attention AVX-512","llmcpu tiled attention K pack AVX-512",
                      "llmcpu tiled attention mask AVX-512"])
    for arm in f.ARMS:
        doc["launches"][arm] = dict(flags=f.FLAGS.copy(),controls=f.controls(phase,arm),exit_status=0,
                                   slot=f.SLOT.copy(),trace=[],kernels=kernels[:],masks={"0":2,"2":2,"4":2,"0,2,4":8})
    for serial,(n,cached,pair,place,arm) in enumerate(f.schedule(phase),1):
        clocks = None
        if pair>=0:
            unit = (3 if arm=="paired" else 2)*10**6
            clocks = dict(start_ns=serial*10**9,arrival_ns=[unit*i for i in range(1,18)],wall_ns=18*unit,
                          prompt_ms=unit/1e6,decode_ms=unit*16/1e6)
        row = dict(n=n,cached=cached,pair=pair,place=place,arm=arm,parked_ticks=0,clocks=clocks,
                   prompt_n=n-cached,predicted_n=17,stop="limit",text="fixture",tokens=list(range(n,n+17)),
                   input_sha256=f.digest(f.encode(f.prompts()[n])))
        doc["rows"].append(row)
        doc["launches"][arm]["trace"].extend(example(row,phase))
    for arm in f.ARMS:
        doc["launches"][arm]["counts"] = f.totals([r for r in doc["rows"] if r["arm"]==arm])
    doc["summary"] = f.summary(doc,f.validate(proof,PINS) if proof else None)
    return doc


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = fixture()
        cls.proof = f.encode(cls.check)
        cls.timing = fixture(cls.proof)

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
            changed = f.table(f.SOURCE.read_bytes())[name] if name in f.CHANGED else "0"*64
            with self.assertRaises(ValueError):
                f.identity(f.ledger(files|{name:changed}))
        for changed in ({"../replacement":"c"*64},{"scripts/x.py":"a"*64}):
            with self.assertRaises(ValueError):
                f.identity(f.ledger(files|changed))
        files.pop(f.BINARY)
        with self.assertRaises(ValueError):
            f.identity(f.ledger(files))
        self.reject(["config","build","server"],"b"*64)
        self.reject(["config","ubatch"],512)

    def test_prompt_work(self):
        bank = f.prompts()
        for x,y,shared in ((4095,4097,3840),(4097,7169,4096)):
            self.assertEqual((len(bank[x]),len(bank[y])),(x,y))
            self.assertEqual(next(i for i,(a,b) in enumerate(zip(bank[x],bank[y])) if a!=b),shared)
        for doc,proof,prompt,cached in [(self.check,None,7427,19200),(self.timing,self.proof,7443,109312)]:
            f.validate(f.encode(doc),PINS,proof)
            for launch in doc["launches"].values():
                self.assertEqual(launch["counts"]["prompt_tokens_total"],prompt)
                self.assertEqual(launch["counts"]["prompt_tokens_cached_total"],cached)
        self.assertEqual(self.check["summary"]["fp32"],12914560)
        self.assertEqual(len(self.timing["rows"]),42)
        self.reject(["rows",2,"cached"],4096)
        self.reject(["rows",3,"prompt_n"],258)
        self.reject(["rows",9,"input_sha256"],"e"*64)
        self.reject(["launches","paired","counts","n_decode_total"],84)

    def test_launch_and_dispatch(self):
        base = ["launches","long"]
        for name,value in (("flags",[]),("exit_status",1),("masks",{"0":1,"4":1}),("kernels",[])):
            self.reject(base+[name],value)
        self.reject(base+["controls","LLMCPU_KV512_LONG"],"0")
        self.reject(base+["slot","n_ctx"],4096)
        for phase,source in ((False,self.check),(True,self.timing)):
            trace = source["launches"]["long"]["trace"]
            self.reject(base+["trace"],[s for s in trace if s!=f.FOUR],phase)
            self.reject(base+["trace"],[s for s in trace if s!=f.LONG],phase)
            self.reject(["launches","paired","trace"],trace,phase)
        trace = self.check["launches"]["long"]["trace"][:]
        i = trace.index(f.LONG)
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
        for size in ("4097","7169"):
            m = s[size]["body_ms"]
            self.assertEqual((m["paired_ms"],m["long_ms"]),(48,32))
            self.assertEqual((m["median_ratio"],m["combined"],m["wins"]),(1.5,1.5,8))
            self.assertEqual((m["paired_first"],m["long_first"]),(1.5,1.5))
            self.assertEqual(m["ratios"],[1.5]*8)
        self.reject(["summary","metrics","4097","body_ms","wins"],7,True)
        self.reject(["rows",6,"place"],1,True)
        self.reject(["rows",6,"pair"],1,True)
        self.reject(["rows",6,"arm"],"long",True)
        self.reject(["rows",6,"parked_ticks"],2,True)
        self.reject(["rows",20,"tokens",1],3,True)

    def test_clocks(self):
        base = ["rows",6,"clocks"]
        self.assertIsNone(self.timing["rows"][5]["clocks"])
        self.reject(base+["arrival_ns",3],1,True)
        self.reject(base+["arrival_ns",16],49_000_000,True)
        self.reject(base+["wall_ns"],49_000_000,True)
        self.reject(base+["decode_ms"],5000,True)
        self.reject(base+["prompt_ms"],5000,True)
        self.reject(["rows",7,"clocks","start_ns"],7_001_000_000,True)
        self.reject(["rows",2,"clocks"],self.timing["rows"][6]["clocks"],True)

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
