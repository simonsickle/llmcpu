"""Check GPT-OSS prompt schedules, markers, score transcripts and clocks without weights."""
from argparse import ArgumentParser
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import prompt as p


def fixture(pins,phase="check",proof=None,fallback=None):
    timed = phase=="time"
    if timed:
        proof = proof or p.encode(fixture(pins))
        fallback = fallback or p.encode(fixture(pins,"avx2"))
    doc = dict(config=p.config(phase,pins),phase=phase,launches={},rows=[],summary={},
               proof_sha256=p.digest(proof) if timed else None,fallback_sha256=p.digest(fallback) if timed else None)
    size = p.count(phase)
    for i,(n,pair,place,arm) in enumerate(p.schedule(phase),1):
        clocks = None
        if pair>=0:
            unit = (3 if arm=="plain" else 2)*10**6
            clocks = dict(start_ns=i*10**9,arrival_ns=[unit*j for j in range(1,9)],wall_ns=9*unit,
                          prompt_ms=unit/1e6,decode_ms=7*unit/1e6)
        doc["rows"].append(dict(n=n,pair=pair,place=place,arm=arm,stop="limit",prompt_n=n,cached=0,
                                predicted_n=size,parked_ticks=0,clocks=clocks,input_sha256=p.digest(p.encode(p.prompts()[n])),
                                output_sha256=p.digest(p.encode(list(range(n,n+size)))),text_sha256=f"{n:064x}",
                                triple=bool(pair==-1 and arm=="triple" and n==128),
                                scores=[] if timed else [f"{j:064x}" for j in range(n,n+size)]))
    for arm in p.ARMS:
        rows = [r for r in doc["rows"] if r["arm"]==arm]
        kernels = ["llmcpu greedy AVX2","llmcpu gpt-oss partial rollback, no probe"]
        if phase!="avx2":
            kernels.extend(["llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI"])
            if arm=="triple":
                kernels.append(p.MARK)
        doc["launches"][arm] = dict(controls=p.controls(phase,arm),flags=p.FLAGS.copy(),counts=p.totals(rows),
                                    exit_status=0,slot=p.SLOT.copy(),kernels=sorted(kernels),masks={"0,2,4":7})
    doc["summary"] = p.summary(doc,p.validate(proof,pins) if timed else None)
    return doc


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {phase:fixture(PINS,phase) for phase in p.PHASES}
        cls.refs = [p.encode(cls.docs[k]) for k in ("check","avx2")]

    def reject(self,keys,value,phase="check"):
        doc = deepcopy(self.docs[phase])
        cursor = doc
        for k in keys[:-1]:
            cursor = cursor[k]
        self.assertNotEqual(cursor[keys[-1]],value)
        cursor[keys[-1]] = value
        with self.assertRaises(ValueError):
            p.validate(p.encode(doc),PINS,*(self.refs if phase=="time" else []))

    def test_work(self):
        for phase,total,generated,values in (("check",911,24,4826112),("avx2",272,4,804352),("time",6281,120,0)):
            doc = self.docs[phase]
            p.validate(p.encode(doc),PINS,*(self.refs if phase=="time" else []))
            self.assertTrue(p.console(doc).endswith((p.digest(p.encode(doc))+"\n").encode()))
            for launch in doc["launches"].values():
                self.assertEqual(launch["counts"]["prompt_tokens_total"],total)
            s = doc["summary"]
            self.assertEqual((s["prompt"],s["generated"],s["fp32"]),(total,generated,values))
        for key,value in (("cached",128),("prompt_n",5),("stop","eos"),("predicted_n",99),
                          ("input_sha256","e"*64),("output_sha256","f"*64),("text_sha256","b"*64)):
            self.reject(["rows",3,key],value)
        self.reject(["rows",3,"scores",1],"a"*64)
        self.reject(["rows",3,"scores"],[])
        self.reject(["rows",3,"scores",0],"e"*64,"avx2")

    def test_boundaries(self):
        for phase in ("check","time"):
            self.reject(["rows",1,"triple"],True,phase)
            self.reject(["rows",3,"triple"],False,phase)
            self.reject(["rows",4,"triple"],True,phase)
            self.reject(["launches","triple","kernels"],self.docs[phase]["launches"]["plain"]["kernels"],phase)
        self.reject(["launches","triple","kernels"],self.docs["check"]["launches"]["triple"]["kernels"],"avx2")
        self.reject(["rows",3,"triple"],True,"avx2")
        self.reject(["launches","triple","controls","LLMCPU_MX_TRIPLE"],"0")
        self.reject(["launches","plain","masks"],{"0":3})
        self.reject(["launches","plain","flags"],[])
        self.reject(["launches","plain","counts","prompt_tokens_cached_total"],1)

    def test_trace(self):
        n = 128
        ids = list(range(n,n+8))
        lines = []
        for i,tok in enumerate(ids):
            pp,pos = int(i==0),n+i-1
            lines.extend((f"llmcpu slots view 0 {n if pp else 1} 0 {0 if pp else pos} {pp} 1 {n*pp}",
                          f"llmcpu slots scores 0 {pos} {pp} 201088 {tok:064x}",f"llmcpu delivered {tok}"))
        row = deepcopy(self.docs["check"]["rows"][2])
        scores = row.pop("scores")
        p.score_rows(lines,[row],[ids],"check")
        self.assertEqual(row["scores"],scores)
        for i in (0,1,2,22,23):
            bad = lines[:]
            bad[i] += "1"
            with self.assertRaises(ValueError):
                p.score_rows(bad,[row],[ids],"check")
        with self.assertRaises(ValueError):
            p.score_rows(lines,[row],[ids],"time")

    def test_clocks(self):
        for group in self.docs["time"]["summary"]["metrics"].values():
            self.assertEqual(len(group),5)
            for stats in group.values():
                self.assertEqual((stats["median_ratio"],stats["wins"],stats["ratios"]),(1.5,6,[1.5]*6))
        for key,value in (("start_ns",1),("wall_ns",100),("prompt_ms",15),("decode_ms",444)):
            self.reject(["rows",7,"clocks",key],value,"time")
        for key,value in (("pair",2),("place",0),("arm","plain"),("parked_ticks",99),("scores",["a"*64])):
            self.reject(["rows",7,key],value,"time")
        self.reject(["summary","metrics","128","prompt_ms","wins"],5,"time")
        self.reject(["rows",5,"clocks"],self.docs["time"]["rows"][7]["clocks"],"time")

    def test_stream(self):
        parts = [dict(index=0,id_slot=0,content="word",tokens=[i],stop=False) for i in range(8)]
        parts.append(dict(index=0,id_slot=0,content="",tokens=[],stop=True,stop_type="limit",truncated=False,
                          generation_settings=dict(temperature=0,seed=1,ignore_eos=True,n_predict=8,backend_sampling=False),
                          timings=dict(prompt_n=128,cache_n=0,predicted_n=8,prompt_ms=.9,predicted_ms=7.)))
        def request(path,payload):
            self.assertEqual(path,"/completion")
            self.assertEqual(payload,dict(id_slot=0,prompt=p.prompts()[128],n_predict=8,temperature=0,seed=1,
                                          ignore_eos=True,cache_prompt=False,return_tokens=True,stream=True))
            return nullcontext([b"data: "+p.encode(x) for x in parts])
        def read():
            client = type("Client",(),{"request":staticmethod(request)})()
            with patch.object(p,"ticks",return_value=0),\
                    patch.object(p,"perf_counter_ns",side_effect=range(10**6,20*10**6,10**6)):
                return p.send(client,None,(128,0,0,"plain"),"time")
        row,tokens = read()
        self.assertEqual(tokens,list(range(8)))
        self.assertEqual(p.measurements(row),dict(first_ms=1.,body_ms=7.,wall_ms=10.,prompt_ms=.9,decode_ms=7.))
        self.assertEqual(row["output_sha256"],p.digest(p.encode(tokens)))
        self.assertEqual(row["text_sha256"],p.digest(b"word"*8))
        self.assertTrue({"tokens","text"}.isdisjoint(row))
        parts[-1]["timings"]["cache_n"] = 1
        with self.assertRaises(ValueError):
            read()

    def test_binding(self):
        rows = p.table(PINS)
        for k in (p.DRIVER,"scripts/local.py"):
            with self.assertRaises(ValueError):
                p.identity(p.ledger(rows|{k:"0"*64}))
        for k in p.OLD:
            with self.assertRaises(ValueError):
                p.identity(p.ledger(rows|{k:p.OLD[k]}))
        for refs in ([],self.refs[:1],self.refs[::-1],[self.refs[0],self.refs[0]]):
            with self.assertRaises(ValueError):
                p.validate(p.encode(self.docs["time"]),PINS,*refs)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
