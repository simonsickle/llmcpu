"""Small synthetic traces, with no server, model files or live timing."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

r=ModuleType("fixture_trace")
r.__file__=str(Path(__file__).resolve().with_name("trace.py"))
exec(compile(Path(r.__file__).read_bytes(),r.__file__,"exec"),r.__dict__)
AUTO=dict(avx2=False,timed=False)
RESTRICTED=dict(avx2=True,timed=False)
TIMED=dict(avx2=False,timed=True)


def launch(m,arm,round=0,place=0,start_ns=1_000_000_000,*,accept=None):
    """Build an independently replayable launch. Synthetic outputs and clocks."""
    cap,timed,wide=r.ARMS[arm],m["timed"],not m["avx2"]
    isa="AVX-512 VNNI" if wide else "AVX2"
    markers=["llmcpu greedy AVX2",f"llmcpu Q4_K tiled {isa} 128x256 fma tail 2",
             "llmcpu Q4_K raw GEMV "+isa,"llmcpu parallel BPE vocabulary"]
    slot=dict(id=0,n_ctx=2048,is_processing=False,speculative=bool(cap))
    if cap:
        slot["llmcpu_simple_kv"]=True
        markers.extend([r.POOL,r.READY,r.ORDER,"llmcpu parallel BPE vocabulary"])
    if wide:
        markers.append(r.g.MARKER)
    if wide and cap:
        markers.append(r.TWO)
    if arm=="paired":
        markers.append("llmcpu simple pair enabled")
    rows,lines=[],[]
    step=dict(x4=900_000,eager=800_000,paired=700_000)[arm]
    for name,n in r.STEPS.items():
        ids=r.IDS[name].copy()
        token=ids[0]
        tokens=list(range(token,token+n))
        text=f"fixture {token}"
        clock=None
        if timed:
            clock=dict(start_ns=start_ns,arrivals_ns=[start_ns+step*i for i in range(1,n+1)],
                       end_ns=start_ns+(n+1)*step,prompt_ms=step/1e6,predicted_ms=(n-1)*step/1e6)
            start_ns=clock["end_ns"]+1_000_000
        offered=accepted=i=0
        deferred=False
        while i<n:
            pair=bool(cap and 0<i<n-1)
            if pair and deferred:
                lines.append("llmcpu simple paired")
            kept=int(pair and (i%3!=0 if accept is None else accept))
            pp=int(i==0)
            count=len(ids) if pp else 1+pair
            pos=len(ids)+i-1
            if not timed:
                lines.append(f"llmcpu slots view 0 {count} 0 {0 if pp else pos} {pp} {1+pair} {pp*len(ids)}")
            if pair:
                lines.append("llmcpu verified batch 2")
            if not timed:
                for j in range(1+pair):
                    score=r.digest(r.encode([token,i+j,j>kept]))
                    lines.append(f"llmcpu slots scores 0 {pos+j} {pp} 151936 {score}")
            if pair:
                lines.extend([f"llmcpu simple reused 1 {kept}",f"llmcpu window 1 {kept} 1.000000 101 153"])
                offered+=1
                accepted+=kept
                deferred=arm=="paired" and kept and n-i>=4
            lines.extend(f"llmcpu delivered {t}" for t in tokens[i:i+kept+1])
            i+=1+kept
        rows.append(dict(name=name,prompt=r.QUESTIONS[name],ids=ids,tokens=tokens,text=text,
                         text_sha256=r.digest(text.encode()),stop="limit",prompt_n=len(ids),cache_n=0,
                         cap=n,ignore_eos=True,predicted_n=n,draft_n=offered,draft_n_accepted=accepted,clock=clock))
    return dict(arm=arm,cap=cap,round=round,place=place,affinity=r.CPUS.copy(),exit_status=0,slot=slot,
                kernels=sorted(markers),trace=lines,rows=rows,**r.contract(m,arm))


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.answers={}
        for arm in r.ARMS:
            r.verify_launch(AUTO,launch(AUTO,arm),arm,cls.answers)

    def reject(self,e,m=AUTO):
        with self.assertRaises(ValueError):
            r.verify_launch(m,e,e["arm"],self.answers)

    def test_all_paths(self):
        for m in (AUTO,RESTRICTED,TIMED):
            answers=deepcopy(self.answers) if m["timed"] else {}
            for arm,cap in r.ARMS.items():
                e=launch(m,arm)
                counts=r.verify_launch(m,e,arm,answers)
                self.assertEqual(len(counts),5)
                for c,n in zip(counts,(6,48,48,48,6),strict=True):
                    reject=c["offered"]-c["accepted"]
                    self.assertEqual(len(c["decisions"]),c["offered"])
                    self.assertEqual(sum(c["decisions"]),c["accepted"])
                    self.assertEqual(c["draft_us"],101*c["offered"])
                    self.assertEqual(c["verify_us"],153*c["offered"])
                    self.assertEqual(c["paired"],sum(c["decisions"][:-1]) if arm=="paired" else 0)
                    self.assertEqual(c["views"],0 if m["timed"] else n-c["accepted"])
                    self.assertEqual(c["score_rows"],0 if m["timed"] else n+reject)
                    self.assertEqual(c["discarded"],0 if m["timed"] else reject)
                    self.assertEqual(reject>0,bool(cap))
                self.assertEqual(counts[0],counts[-1])

    def test_singleton_at_limit(self):
        # Even lengths and a single emitted prefill ID force an unpaired
        # target call at the end when all or none are accepted.
        for accept in (False,True):
            answers={}
            r.verify_launch(AUTO,launch(AUTO,"x4"),"x4",answers)
            e=launch(AUTO,"eager",accept=accept)
            counts=r.verify_launch(AUTO,e,"eager",answers)
            for c,n in zip(counts,r.STEPS.values(),strict=True):
                self.assertEqual(c["offered"],(n-2)//(1+accept))
                self.assertEqual(c["accepted"],int(accept)*c["offered"])
            paired=r.verify_launch(AUTO,launch(AUTO,"paired",accept=accept),"paired",answers)
            for c,n in zip(paired,r.STEPS.values(),strict=True):
                self.assertEqual(c["paired"],n//2-2 if accept else 0)
            self.reject(launch(AUTO,"paired",accept=accept))
            self.reject(launch(TIMED,"eager",accept=accept),TIMED)

    def test_paired_marker_order_and_count(self):
        for m in (AUTO,RESTRICTED,TIMED):
            for mode in ("missing","duplicate","middle","early","late","rejection","boundary","extra","bad"):
                with self.subTest(mode=mode,phase=m):
                    e=launch(m,"paired")
                    lines=e["trace"]
                    mark="llmcpu simple paired"
                    a=lines.index(mark)
                    item=lines.pop(a)
                    if mode=="duplicate": lines[a:a]=[item,item]
                    if mode=="middle": lines.insert(a-1,item)
                    if mode=="early": lines.insert(0,item)
                    if mode=="late": lines.insert(a+1,item)
                    if mode=="rejection":
                        i=lines.index("llmcpu simple reused 1 0")
                        lines.insert(i+3,item)
                    if mode=="boundary":
                        end=e["rows"][0]["tokens"][-1]
                        lines.insert(lines.index(f"llmcpu delivered {end}")+1,item)
                    if mode=="extra": lines.append(item)
                    if mode=="bad": lines.insert(a,item+" ")
                    self.reject(e,m)
            e=launch(m,"eager")
            lines=e["trace"]
            lines.insert(next(i for i,v in enumerate(lines) if v.startswith("llmcpu delivered "))+1,r.PAIRED)
            self.reject(e,m)

    def test_paired_knob(self):
        for arm in r.ARMS:
            e=launch(AUTO,arm)
            e["controls"]["LLMCPU_SIMPLE_PAIR"]="0" if arm=="paired" else "1"
            self.reject(e)
        e=launch(AUTO,"paired")
        self.assertIn(r.PAIRED,e["trace"])
        self.assertEqual([k for k in e["trace"] if not k.startswith(r.TAGS)],[])
        self.assertNotIn(r.ENABLED,e["trace"])
        self.assertIn(r.ENABLED,e["kernels"])

    def test_discarded_score_is_not_a_delivery(self):
        e=launch(AUTO,"paired")
        lines=e["trace"]
        i=lines.index("llmcpu simple reused 1 0")
        def change(at):
            lines[at]=lines[at].rsplit(" ",1)[0]+" "+"f"*64
        change(i-1)
        r.verify_launch(AUTO,e,"paired",self.answers)
        change(i-2)
        self.reject(e)

    def test_trace_corruption(self):
        for mode in ("missing","duplicate","position","malformed","vocab","width","reuse","mass","time",
                     "trailing","prefill","delivery","eog","verdict","timed-score","timed-view"):
            with self.subTest(mode=mode):
                m=TIMED if mode.startswith("timed") else AUTO
                e=launch(m,"paired")
                lines=e["trace"]
                i=lines.index("llmcpu simple reused 1 0")
                if mode=="missing": lines.pop(i-1)
                if mode=="duplicate": lines.insert(i,lines[i-1])
                if mode=="position": lines[i-1]=lines[i-2]
                if mode=="malformed": lines[i-1]=lines[i-1][:-1]
                if mode=="vocab": lines[i-1]=lines[i-1].replace("151936","151935")
                if mode=="width": lines[i-3]="llmcpu verified batch 3"
                if mode=="reuse": lines[i]="llmcpu simple reused 1 1"
                if mode=="mass": lines[i+1]=lines[i+1].replace("1.000000","0.999999")
                if mode=="time": lines[i+1]=lines[i+1].replace(" 101 "," 0 ")
                if mode=="trailing": lines.append(lines[-1])
                if mode=="prefill": lines[0]=lines[0].replace("12","11")
                if mode=="delivery": lines[i+2]="llmcpu delivered 2"
                if mode=="eog": lines.insert(i,r.s.EARLY+"1 1")
                if mode=="verdict": lines[i+1]=lines[i+1].replace("1 0 ","1 2 ")
                if mode=="timed-score": lines.insert(0,launch(AUTO,"paired")["trace"][1])
                if mode=="timed-view": lines.insert(0,launch(AUTO,"paired")["trace"][0])
                self.reject(e,m)

    def test_controls(self):
        for arm,m,marker in (("paired",AUTO,r.TWO),("eager",AUTO,r.g.MARKER),("eager",AUTO,r.POOL),
                             ("eager",AUTO,r.ORDER),("eager",AUTO,r.READY),("eager",RESTRICTED,r.TWO),
                             ("x4",RESTRICTED,r.g.MARKER),("x4",AUTO,r.READY),("x4",AUTO,r.TWO),
                             ("eager",AUTO,r.TWO),("eager",AUTO,r.ENABLED),("paired",RESTRICTED,r.ENABLED),
                             ("paired",AUTO,r.ENABLED),("x4",AUTO,r.ENABLED),("paired",AUTO,r.PAIRED)):
            e=launch(m,arm)
            if marker in e["kernels"]:
                e["kernels"].remove(marker)
            else:
                e["kernels"]=sorted(e["kernels"]+[marker])
            self.reject(e,m)
        for field in (r.TWO,r.g.MARKER,"llmcpu Q4_K two t0_2 AVX-512 VNNI","llmcpu slots a","llmcpu profile"):
            e=launch(AUTO,"paired")
            e["kernels"]=sorted(e["kernels"]+[field])
            self.reject(e)
        e=launch(TIMED,"paired")
        e["controls"]["LLMCPU_TEST_SLOT_LOGITS"]="1"
        self.reject(e,TIMED)

    def test_completion(self):
        for key,val in dict(ids=[1,2],tokens=[1]*48,ignore_eos=1,stop="eos",cap=47,predicted_n=47,
                            text="new",prompt="else",draft_n=0,draft_n_accepted=0,clock={},cache_n=1).items():
            with self.subTest(key=key):
                e=launch(AUTO,"paired")
                e["rows"][2][key]=val
                self.reject(e)
        e=launch(AUTO,"x4")
        row=e["rows"][-1]
        row.update(text="changed",text_sha256=r.digest(b"changed"))
        self.reject(e)
        for arm in r.ARMS:
            with self.assertRaises(ValueError):
                r.verify_launch(TIMED,launch(TIMED,arm),arm,{})

    def test_intervals(self):
        for mode in ("order","missing","start","end","pp","decode","negative","nan","windows"):
            with self.subTest(mode=mode):
                e=launch(TIMED,"paired")
                c=e["rows"][1]["clock"]
                a=c["arrivals_ns"]
                if mode=="order": a[3],a[4]=a[4],a[3]
                if mode=="missing": a.pop()
                if mode=="start": c["start_ns"]=a[0]
                if mode=="end": c["end_ns"]=a[-1]
                if mode=="pp": c["prompt_ms"]=4
                if mode=="decode": c["predicted_ms"]=50
                if mode=="negative": c["predicted_ms"]=-1
                if mode=="nan": c["prompt_ms"]=float("nan")
                if mode=="windows":
                    lines=e["trace"]
                    i=lines.index("llmcpu window 1 1 1.000000 101 153")
                    lines[i]=lines[i].replace(" 153"," 999999")
                self.reject(e,TIMED)

    def stream(self,m,problem=None):
        row=launch(m,"eager")["rows"][0]
        t=row["clock"]
        times=t["arrivals_ns"] if t else [0]*6
        chunks=[(ns/1e9,dict(index=0,id_slot=0,tokens=[token],stop=False,content=row["text"] if not i else ""))
                for i,(token,ns) in enumerate(zip(row["tokens"],times,strict=True))]
        settings=dict(temperature=0,seed=1,n_predict=6,ignore_eos=True,backend_sampling=False)
        timings={k:row[k] for k in ("prompt_n","predicted_n","cache_n","draft_n","draft_n_accepted")}
        if t:
            timings.update(prompt_ms=t["prompt_ms"],predicted_ms=t["predicted_ms"])
        final=dict(index=0,id_slot=0,content="",tokens=[],stop=True,truncated=False,stop_type="limit",
                   generation_settings=settings,timings=timings)
        chunks.append((0,final))
        ids=row["ids"].copy()
        if problem=="tokenizer": ids.pop()
        if problem=="slot": chunks[1][1]["id_slot"]=1
        if problem=="seed": settings["seed"]=2
        if problem=="backend": settings["backend_sampling"]=True
        if problem=="group": chunks[2][1]["tokens"].extend(chunks[3][1]["tokens"]); chunks.pop(3)
        if problem=="partial": final["truncated"]=True
        if problem=="extra": chunks.append(chunks[-1])
        if problem=="unfinished": chunks.pop()
        client=SimpleNamespace(json=Mock(return_value={"tokens":ids}))
        local=SimpleNamespace(events=Mock(return_value=iter(chunks)))
        clock=Mock(side_effect=[t["start_ns"],t["end_ns"]] if t else [])
        with patch.object(r.base,"time",SimpleNamespace(perf_counter_ns=clock)):
            observed=r.request(local,client,"warm",m["timed"])
        self.assertEqual(observed,row)
        self.assertEqual(clock.call_count,2 if t else 0)
        client.json.assert_called_once_with("/tokenize",dict(content=r.WARM,add_special=True,parse_special=True))
        local.events.assert_called_once_with(client,"/completion",dict(id_slot=0,prompt=ids,n_predict=6,
            seed=1,temperature=0,cache_prompt=False,ignore_eos=True,return_tokens=True))

    def test_stream(self):
        self.stream(TIMED)
        self.stream(AUTO)
        for problem in ("tokenizer","slot","seed","backend","group","partial","extra","unfinished"):
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                self.stream(TIMED,problem)


if __name__=="__main__":
    unittest.main()
