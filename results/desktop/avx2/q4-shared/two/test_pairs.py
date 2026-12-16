"""Check both CPU paths, wide fallback and cross-linked replay without models."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys
import unittest

import pairs as p


PINS = None


def graph_trace(row):
    """Synthetic slot schedule with one stream arriving a few steps late."""
    solo = row["arm"]=="solo"
    replies = row["replies"]
    lines = []
    def emit(work):
        first,j = work[0]
        slot = first["slot"]
        prompt = int(j==0)
        n = first["prompt_n"] if prompt else len(work)
        start = 0 if prompt else first["prompt_n"]-1+j
        lines.append(f"llmcpu slots view {0 if solo else 2} {n} {slot} {start} {prompt} {len(work)} {n if prompt else 0}")
        if len(work)==2:
            lines.append("llmcpu slots order 2 3")
        for r,i in work:
            position = r["prompt_n"]-1+i
            digest = p.digest(p.encode([r["name"],position,r["tokens"][i]]))
            lines.append(f"llmcpu slots scores {r['slot']} {position} {prompt} 151936 {digest}")
        lines.extend(f"llmcpu delivered {r['tokens'][i]}" for r,i in work)

    if solo:
        for r in replies:
            for j in range(64):
                emit([(r,j)])
        return lines
    lead = row["place"]%2
    lag = 63-row["n2"]
    for j in range(lag+1):
        emit([(replies[lead],j)])
    emit([(replies[1-lead],0)])
    for j in range(1,row["n2"]+1):
        emit([(r,j+(lag if i==lead else 0)) for i,r in enumerate(replies)])
    for j in range(64-lag,64):
        emit([(replies[1-lead],j)])
    return lines


def fixture(pins,phase="check",proof=None,fallback=None,wide=None):
    if phase in p.TIMED and proof is fallback is wide is None:
        proof,fallback,wide = (p.encode(fixture(pins,k)) for k in p.CHECKS)
    doc = dict(phase=phase,config=p.config(phase,pins),proof_sha256=p.digest(proof) if proof else None,
               fallback_sha256=p.digest(fallback) if fallback else None,
               wide_sha256=p.digest(wide) if wide else None,launches={},rows=[])
    calls = Counter()
    for index,(pair,place,arm) in enumerate(p.schedule(phase)):
        n2 = 0 if arm=="solo" else 63-(index%4)
        calls[arm] += 128-n2
        origin = (index+1)*10**11 if pair else None
        row = dict(pair=pair,place=place,arm=arm,n2=n2,calls=128-n2,origin_ns=origin,replies=[],
                   parked_ticks={a:0 for a in p.arms(phase) if a!=arm},metrics=p.metrics(pair+1,calls[arm]))
        for i,name in enumerate(p.tasks(pair)):
            ids = list(p.PROMPTS[name])
            # Distinct synthetic trajectories catch matching vltime with the AVX2 proof.
            offset = p.CHECKS.index(dict(time="check",vltime="vl").get(phase,phase))*1000
            first_id = offset+(0 if name=="cache" else 100)
            tokens = list(range(first_id,first_id+64))
            clock = None
            if pair:
                start = origin+10000*(i+1)
                step = (dict(plain=12,group=9)[arm]+place)*10**6
                first = start+(80+20*i)*10**6
                arrivals = [first+step*j for j in range(64)]
                clock = dict(start_ns=start,arrival_ns=arrivals,end_ns=arrivals[-1]+10**6,
                             prompt_ms=76+20*i,decode_ms=63*step/1e6)
            row["replies"].append(dict(name=name,slot=i if arm!="solo" else 0,ids=ids,tokens=tokens,
                text="Example reply to "+name,prompt_n=len(ids),predicted_n=64,cache_n=0,stop="limit",clocks=clock))
        doc["rows"].append(row)
    for arm in p.arms(phase):
        own = [r for r in doc["rows"] if r["arm"]==arm]
        isa = p.ISA[phase]
        kernels = ["llmcpu greedy AVX2",f"llmcpu Q4_K tiled {isa} 128x256 fma tail 2"]
        if phase in ("vl","vltime"):
            kernels.append("llmcpu VNNI encoding AVX-512VL")
        if arm=="solo" or phase!="wide" and arm=="plain":
            kernels.append("llmcpu Q4_K raw GEMV "+isa)
        if arm!="solo":
            kernels.append("llmcpu independent rows 3")
            if phase=="wide":
                kernels.append("llmcpu Q4_K rows AVX-512 VNNI")
            elif arm=="group":
                kernels.append(p.MARKERS[phase])
        doc["launches"][arm] = dict(**p.contract(phase,arm),slots=p.initial(arm),masks={"0,2,4":10},
            exit_status=0,kernels=sorted(kernels),trace=[] if phase in p.TIMED else graph_trace(own[0]),
            metrics=dict(own[-1]["metrics"]))
    doc["summary"] = p.summary(doc,p.requirements(pins,proof,fallback,wide,phase) if phase in p.TIMED else None)
    return doc


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = tuple(p.encode(fixture(PINS,phase)) for phase in p.CHECKS)
        cls.timed,cls.vltime = (p.encode(fixture(PINS,k,*cls.refs)) for k in p.TIMED)

    def reject(self,doc):
        refs = self.refs if doc["phase"] in p.TIMED else ()
        with self.assertRaises(ValueError):
            p.validate(p.encode(doc),PINS,*refs)

    def test_sources(self):
        table = p.table(PINS)
        for k in (p.DRIVER,"scripts/local.py",*p.BEFORE):
            with self.subTest(key=k),self.assertRaises(ValueError):
                p.identity(p.ledger(table|{k:p.BEFORE.get(k,"b"*64)}))

    def test_coverage(self):
        for phase,raw in zip(p.CHECKS,self.refs,strict=True):
            doc = p.validate(raw,PINS)
            s = doc["summary"]
            self.assertEqual(s["markers"],dict(solo=0,plain=0,group=int(phase!="wide")))
            self.assertEqual((s["outputs"],s["prompts"],s["fp32"]),(128,223,19447808))
            self.assertEqual(len(p.console(doc).splitlines()),4)
        for raw in (self.timed,self.vltime):
            doc = p.validate(raw,PINS,*self.refs)
            s = doc["summary"]
            self.assertEqual((s["requests"],s["outputs"],s["prompts"]),(18,1152,2007))
            self.assertEqual(len(p.console(doc).splitlines()),19)
            self.assertEqual(s["metrics"]["wall_ms"]["comparisons"]["plain/group"]["wins"],8)

    def test_balance(self):
        self.assertEqual(Counter(p.ORDER),dict.fromkeys(permutations(p.ARMS),4))
        for parity in (0,1):
            for col in zip(*p.ORDER[parity::2]):
                self.assertEqual(Counter(col),dict.fromkeys(p.ARMS,2))

    def test_controls(self):
        for phase in p.PHASES:
            for arm in p.arms(phase):
                env = p.contract(phase,arm)["controls"]
                self.assertEqual(env.get("LLMCPU_Q4_RAW_BATCH"),"1" if arm=="group" else None)
                isa = [env.get(k) for k in ("LLMCPU_VNNI","LLMCPU_AVX512")]
                expected = ["0","0"] if phase in ("time","check") else [None,None if phase=="wide" else "256"]
                self.assertEqual(isa,expected)
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),None if phase in p.TIMED else "1")

    def test_slot_assignment(self):
        for raw in (self.refs[0],self.timed):
            doc = json.loads(raw)
            doc["rows"][-1]["replies"][0]["slot"] = 1
            self.reject(doc)

    def test_wrong_score(self):
        doc = json.loads(self.refs[0])
        trace = doc["launches"]["group"]["trace"]
        i = trace.index("llmcpu slots order 2 3")+2
        trace[i] = trace[i][:-64]+"0"*64
        self.reject(doc)

    def test_trace_owner(self):
        for offset in (0,1,2,3,4):
            doc = json.loads(self.refs[0])
            lines = doc["launches"]["group"]["trace"]
            i = lines.index("llmcpu slots order 2 3")
            lines[i+offset] = lines[i+offset-1]
            self.reject(doc)

    def test_ordered_output(self):
        doc = json.loads(self.refs[0])
        lines = doc["launches"]["plain"]["trace"]
        i = lines.index("llmcpu slots order 2 3")+3
        lines[i],lines[i+1] = lines[i+1],lines[i]
        self.reject(doc)

    def test_answer_drift(self):
        for key in ("ids","tokens","text"):
            doc = json.loads(self.timed)
            for row in doc["rows"]:
                for r in row["replies"]:
                    if key=="text":
                        r[key] += " "
                    else:
                        r[key][-1] += 1
            self.reject(doc)

    def test_dispatch(self):
        for raw in self.refs:
            doc = json.loads(raw)
            phase = doc["phase"]
            kernels = doc["launches"]["group"]["kernels"]
            if phase=="wide":
                kernels.append(p.MARKERS["vl"])
                kernels.sort()
            else:
                kernels.remove(p.MARKERS[phase])
            self.reject(doc)
        doc = json.loads(self.timed)
        del doc["launches"]["group"]["controls"]["LLMCPU_Q4_RAW_BATCH"]
        self.reject(doc)

    def test_encoding(self):
        doc = json.loads(self.vltime)
        for launch in doc["launches"].values():
            launch["kernels"].remove("llmcpu VNNI encoding AVX-512VL")
        p.validate(p.encode(doc),PINS,*self.refs)
        for raw in (self.timed,self.vltime):
            doc = json.loads(raw)
            kernels = doc["launches"]["plain"]["kernels"]
            kernels.append("llmcpu Q4_K rows AVX-512 VNNI")
            kernels.sort()
            self.reject(doc)

    def test_matching_reference(self):
        a,b = map(json.loads,(self.timed,self.vltime))
        for row,alien in zip(a["rows"],b["rows"],strict=True):
            for r,s in zip(row["replies"],alien["replies"],strict=True):
                r["tokens"] = s["tokens"]
        self.reject(a)

    def test_missing_wide(self):
        with self.assertRaises(ValueError):
            p.validate(self.vltime,PINS,*self.refs[:2])
        doc = json.loads(self.timed)
        doc["wide_sha256"] = doc["proof_sha256"]
        self.reject(doc)

    def test_cumulative(self):
        doc = json.loads(self.timed)
        doc["rows"][5]["metrics"]["n_decode_total"] -= 1
        self.reject(doc)
        doc = json.loads(self.timed)
        parked = doc["rows"][6]["parked_ticks"]
        parked[next(iter(parked))] = 10000
        self.reject(doc)

    def test_low_coverage(self):
        doc = json.loads(self.timed)
        r = doc["rows"][-1]
        r.update(n2=59,calls=69)
        with self.assertRaisesRegex(ValueError,"grouping"):
            p.validate(p.encode(doc),PINS,*self.refs)

    def test_overlapping_intervals(self):
        doc = json.loads(self.timed)
        doc["rows"][4]["origin_ns"] = doc["rows"][3]["origin_ns"]
        self.reject(doc)
        doc = json.loads(self.timed)
        doc["rows"][4]["replies"][0]["clocks"]["arrival_ns"].reverse()
        self.reject(doc)

    def test_mixed_dispatch(self):
        doc = json.loads(self.vltime)
        kernels = doc["launches"]["group"]["kernels"]
        kernels.extend(["llmcpu Q4_K raw GEMV AVX2","llmcpu Q4_K tiled AVX2 128x256 fma tail 2"])
        kernels.sort()
        self.reject(doc)

    def test_wave(self):
        # Both synthetic workers rendezvous before returning. Neither the
        # server nor the measurement clock is used.
        def receive(client,slot,name,gate,measured):
            self.assertTrue(measured)
            gate.wait(timeout=5)
            return (slot,name)
        servers = {key:(None,None) for key in p.ARMS}
        before,after = p.metrics(2,131),p.metrics(3,196)
        with (patch.object(p,"ticks",side_effect=[22,23]),patch.object(p,"perf_counter_ns",return_value=456),
              patch.object(p,"send",side_effect=receive),patch.object(p.g,"counters",side_effect=[before,after]),
              p.ThreadPoolExecutor(max_workers=2) as pool):
            result = p.wave(servers,(2,0,"group"),pool)
        self.assertEqual(result["replies"],[(0,"brief"),(1,"cache")])
        self.assertEqual((result["origin_ns"],result["calls"],result["n2"]),(456,65,63))
        self.assertEqual(result["parked_ticks"],{"plain":1})

    def test_proof_order(self):
        with self.assertRaises(ValueError):
            p.validate(self.timed,PINS,*self.refs[::-1])

    def test_ratio(self):
        doc = json.loads(self.timed)
        doc["summary"]["metrics"]["body_ms"]["comparisons"]["plain/group"]["left_first"] *= 1.01
        self.reject(doc)

    def test_stream(self):
        def reply(route,payload):
            self.assertEqual((route,payload["prompt"],payload["id_slot"]),("/completion",p.PROMPTS["cache"],1))
            event = dict(index=0,id_slot=1,tokens=list(range(64)),content="sample",stop=True,
                         stop_type="limit",truncated=False,generation_settings=payload|dict(backend_sampling=False),
                         timings=dict(prompt_n=49,predicted_n=64))
            return nullcontext([b"data: "+p.encode(event),b"data: [DONE]\n"])
        row = p.send(SimpleNamespace(request=reply),1,"cache",None,False)
        p.answer(row,"cache",1,{},False)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
