"""Exercise the optional Linux transparent huge page trial without a model."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import huge as f

PINS = None


def example(row,phase):
    n,cached = row["n"],row["cached"]
    trace = []
    for i,tok in enumerate(row["tokens"]):
        pos = n-1+i
        if phase!="time":
            size = 1 if i else n-cached
            trace.append(f"llmcpu slots view 0 {size} 0 {pos+1-size} {int(not i)} 1 {size if not i else 0}")
        if phase!="avx2" and pos==4095 and n==4095:
            trace.extend([f.MARK,f.HINT])
        if phase!="avx2" and pos==4096 and n==4095:
            trace.append(f.LONG)
        if phase!="time":
            trace.append(f"llmcpu slots scores 0 {pos} {int(not i)} 151936 {pos:064x}")
            trace.append(f"llmcpu delivered {tok}")
    return trace


def snapshot(stage,hinted):
    rss = 0 if stage=="ready" else (512*1024 if stage!="7169" else 850*1024)
    huge = rss if hinted else 0
    return dict(vma_kib=f.KV_KIB,rss_kib=rss,huge_kib=huge,hinted=hinted,
                proc_rss_kib=rss+680*1024,proc_anon_kib=rss+256*1024,proc_huge_kib=huge)


def fixture(proof=None,fallback=None,*,phase="check",advised=True):
    if proof:
        phase = "time"
    doc = dict(phase=phase,proof_sha256=f.digest(proof) if proof else None,config=f.config(phase,PINS),
               fallback_sha256=f.digest(fallback) if fallback else None,launches={},rows=[],summary={})
    kernels = sorted(["llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu greedy AVX2","llmcpu Q8_0 16-token prompt AVX-512 VNNI",
                      "llmcpu tiled attention AVX-512","llmcpu tiled attention K pack AVX-512",
                      "llmcpu tiled attention mask AVX-512"])
    if phase=="avx2":
        kernels = ["llmcpu Q8_0 GEMV AVX2-FMA","llmcpu Q8_0 prompt AVX2-FMA","llmcpu greedy AVX2"]
    for arm in f.ARMS:
        advice = [f.event("mapped")]
        if arm=="huge":
            advice.append(f.event("huge-advised" if advised else "huge-unavailable"))
        advice.extend([f.event("cleared")]*2)
        mem = {stage:snapshot(stage,arm=="huge" and advised) for stage in f.STAGES}
        doc["launches"][arm] = dict(memory=mem,advice=advice,flags=f.FLAGS.copy(),controls=f.controls(phase,arm),exit_status=0,
                                   slot=f.SLOT.copy(),trace=[],kernels=kernels[:],masks={"0":2,"2":2,"4":2,"0,2,4":8})
    for serial,(n,cached,pair,place,arm) in enumerate(f.schedule(phase),1):
        clocks = None
        if phase=="time" and pair!=-1:
            unit = (3 if arm=="pages" else 2)*10**6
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
        cls.avx2 = fixture(phase="avx2")
        cls.fallback = f.encode(cls.avx2)
        cls.timing = fixture(cls.proof,cls.fallback)

    def reject(self,where,value,timed=False):
        doc = deepcopy(self.timing if timed else self.check)
        dest = doc
        for k in where[:-1]:
            dest = dest[k]
        self.assertNotEqual(dest[where[-1]],value)
        dest[where[-1]] = value
        with self.assertRaises(ValueError):
            f.validate(f.encode(doc),PINS,self.proof if timed else None,self.fallback if timed else None)

    def test_deployment(self):
        f.identity(PINS)
        files = f.table(PINS)
        for name in (f.DRIVER,"scripts/local.py",f.HEADER):
            changed = f.HEADER_SHA if name in f.CHANGED else "0"*64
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
            f.validate(f.encode(doc),PINS,proof,self.fallback if proof else None)
            for launch in doc["launches"].values():
                self.assertEqual(launch["counts"]["prompt_tokens_total"],prompt)
                self.assertEqual(launch["counts"]["prompt_tokens_cached_total"],cached)
        self.assertEqual(self.check["summary"]["fp32"],12914560)
        self.assertEqual(len(self.timing["rows"]),42)
        self.reject(["rows",2,"cached"],4096)
        self.reject(["rows",3,"prompt_n"],258)
        self.reject(["rows",9,"input_sha256"],"e"*64)
        self.reject(["launches","pages","counts","n_decode_total"],84)

    def test_launch_and_dispatch(self):
        base = ["launches","huge"]
        for name,value in (("flags",[]),("exit_status",1),("masks",{"0":1,"4":1}),("kernels",[])):
            self.reject(base+[name],value)
        self.reject(base+["controls","LLMCPU_KV512_LONG"],"0")
        self.reject(base+["slot","n_ctx"],4096)
        for phase,source in ((False,self.check),(True,self.timing)):
            trace = source["launches"]["huge"]["trace"]
            self.reject(base+["trace"],[s for s in trace if s!=f.HINT],phase)
            self.reject(base+["trace"],[s for s in trace if s!=f.LONG],phase)
            self.reject(["launches","pages","trace"],trace+[f.HINT],phase)
        trace = self.check["launches"]["huge"]["trace"][:]
        i = trace.index(f.LONG)
        trace[i-1],trace[i] = trace[i],trace[i-1]
        self.reject(base+["trace"],trace)

    def test_vocabulary_and_deliveries(self):
        source = self.check["launches"]["pages"]["trace"]
        for prefix in ("llmcpu slots view ","llmcpu slots scores ","llmcpu delivered "):
            i = next(i for i,s in enumerate(source) if s.startswith(prefix))
            self.reject(["launches","pages","trace",i],source[i]+"0")
        i = next(i for i,s in enumerate(source) if s.startswith("llmcpu slots scores "))
        self.reject(["launches","pages","trace",i],source[i][:-64]+"1"*64)
        self.reject(["rows",7,"tokens",3],1)
        self.reject(["rows",1,"text"],"Changed")
        self.reject(["rows",0,"stop"],"eos")

    def test_rounds(self):
        s = self.timing["summary"]["metrics"]
        for size in ("4097","7169"):
            m = s[size]["body_ms"]
            self.assertEqual((m["pages_ms"],m["huge_ms"]),(48,32))
            self.assertEqual((m["median_ratio"],m["combined"],m["wins"]),(1.5,1.5,8))
            self.assertEqual((m["pages_first"],m["huge_first"]),(1.5,1.5))
            self.assertEqual(m["ratios"],[1.5]*8)
        self.reject(["summary","metrics","4097","body_ms","wins"],7,True)
        self.reject(["rows",6,"place"],1,True)
        self.reject(["rows",6,"pair"],1,True)
        self.reject(["rows",6,"arm"],"huge",True)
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
        self.reject(["rows",2,"clocks"],None,True)

    def test_linux_smaps(self):
        def block(name,span,rss,huge=0,hint=False):
            return (f"ab-ff rw-p 00000000 00:00 0 {name}\n"
                    f"Size: {span} kB\nRss: {rss} kB\nAnonymous:  {rss} kB\n"
                    f"AnonHugePages: {huge} kB\nVmFlags: rd wr mr mw me ac {'hg' if hint else 'nh'}\n")
        unrelated = block("[heap]",f.KV_KIB*2,10000,2048)+block("",65536,2048)
        area = block("",f.KV_KIB+8,6144,4096,True)
        m = f.smaps(unrelated+area)
        self.assertEqual(m,dict(vma_kib=f.KV_KIB+8,rss_kib=6144,huge_kib=4096,hinted=True,
                                proc_rss_kib=18192,proc_anon_kib=18192,proc_huge_kib=6144))
        self.assertFalse(f.smaps(block("[anon:cache]",f.KV_KIB,0))["hinted"])
        for text in (unrelated,area+area,area.replace("rw-p","rw-s"),area.replace("6144","6140",1)):
            with self.assertRaises(ValueError):
                f.smaps(text)

    def test_memory_provenance(self):
        arm = ["launches","huge"]
        base = arm+["memory","4097"]
        for field,value in (("vma_kib",0),("huge_kib",2**21),("hinted",False),("rss_kib",0),
                            ("proc_huge_kib",0),("proc_anon_kib",0),("proc_rss_kib",42)):
            self.reject(base+[field],value)
        self.reject(arm+["advice"],[f.event("mapped"),f.event("cleared")])
        self.reject(["launches","pages","memory","ready","hinted"],True)
        self.reject(["summary","memory","pages","ready","rss_kib"],100)
        self.reject(["summary","setup","4095","huge"],12.5,True)
        self.reject(["summary","eligible"],False)

    def test_gate(self):
        self.assertTrue(f.gate(self.check,self.avx2))
        with self.assertRaises(ValueError):
            f.gate(self.avx2,self.check)
        for phase in ("avx2","check"):
            other = fixture(phase=phase,advised=False)
            f.validate(f.encode(other),PINS)
            self.assertFalse(f.gate(other,self.avx2) if phase=="check" else f.gate(self.check,other))
        for stage,limit in (("4097",224*1024),("7169",392*1024)):
            launch = deepcopy(self.check["launches"])
            snap = launch["huge"]["memory"][stage]
            snap["huge_kib"] = limit
            self.assertTrue(f.memory(launch)[1])
            snap["vma_kib"] += 4
            self.assertFalse(f.memory(launch)[1])
            snap["huge_kib"] += 4
            self.assertTrue(f.memory(launch)[1])
            snap["huge_kib"] = 0
            self.assertFalse(f.memory(launch)[1])
        launch = deepcopy(self.avx2["launches"])
        launch["pages"]["memory"]["4097"].update(huge_kib=2048,proc_huge_kib=2048)
        self.assertFalse(f.memory(launch)[1])
        other = f.encode(fixture(advised=False))
        with self.assertRaises(ValueError):
            f.validate(f.encode(dict(self.timing,proof_sha256=f.digest(other))),PINS,other,self.fallback)

    def test_avx2(self):
        f.validate(self.fallback,PINS)
        for field,bad in [("kernels",["llmcpu greedy AVX2","llmcpu Q8_0 GEMV AVX-512 VNNI"]),
                          ("trace",self.check["launches"]["huge"]["trace"]),
                          ("controls",f.controls("check","huge"))]:
            doc = deepcopy(self.avx2)
            doc["launches"]["huge"][field] = bad
            with self.assertRaises(ValueError):
                f.validate(f.encode(doc),PINS)
        self.reject(["fallback_sha256"],"e"*64,True)
        for bad in (None,self.fallback+b"\n",self.proof):
            with self.assertRaises(ValueError):
                f.validate(f.encode(self.timing),PINS,self.proof,bad)

    def test_proof_binding(self):
        raw = f.encode(self.timing)
        for other in (None,self.proof+b"\n",raw):
            with self.assertRaises(ValueError):
                f.validate(raw,PINS,other,self.fallback)
        with self.assertRaises(ValueError):
            f.validate(self.proof,PINS,self.proof)
        self.reject(["proof_sha256"],"4"*64,True)
        self.reject(["launches","pages","trace"],self.check["launches"]["pages"]["trace"],True)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,remaining = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*remaining])
