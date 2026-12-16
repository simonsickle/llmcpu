"""Synthetic chat completions and clock checks with no running server or weights."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

r=ModuleType("fixture_trace")
r.__file__=str(Path(__file__).resolve().with_name("trace.py"))
exec(compile(Path(r.__file__).read_bytes(),r.__file__,"exec"),r.__dict__)
AUTO=dict(avx2=False,timed=False)
RESTRICTED=dict(avx2=True,timed=False)
TIMED=dict(avx2=False,timed=True)
LENGTHS=dict(warm=2,advice=11,python=96,records=14,translation=9,reset=2)


def launch(m,arm,round=0,place=0,start_ns=1_000_000_000,*,accept=None):
    """Build an independent example with natural stops and a capped answer."""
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
    for name in r.order(round):
        n=LENGTHS[name]
        if name in ("warm","reset"):
            ids,tokens,text=r.WARM_IDS.copy(),[19,151645],"4"
        else:
            seed=(r.TASKS.index(name)+1)*100
            ids=[151644,872,198,*range(seed,seed+20),151645,198,151644,77091,198]
            tokens=list(range(seed,seed+n))
            if n<96:
                tokens[-1]=151645
            text="fixture "+name
        clock=None
        if timed:
            clock=dict(start_ns=start_ns,arrivals_ns=[start_ns+step*i for i in range(1,n+1)],
                       end_ns=start_ns+(n+1)*step,prompt_ms=step/1e6,predicted_ms=(n-1)*step/1e6)
            start_ns=clock["end_ns"]+1_000_000
        offered=accepted=i=0
        deferred=False
        while i<n:
            pair=bool(cap and 0<i<r.STEPS[name]-1)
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
                    score=r.digest(r.encode([tokens[0],i+j,j>kept]))
                    lines.append(f"llmcpu slots scores 0 {pos+j} {pp} 151936 {score}")
            if pair:
                lines.extend([f"llmcpu simple reused 1 {kept}",f"llmcpu window 1 {kept} 1.000000 101 153"])
                offered+=1
                accepted+=kept
                deferred=arm=="paired" and kept and r.STEPS[name]-i>=4
            lines.extend(f"llmcpu delivered {t}" for t in tokens[i:i+kept+1])
            i+=1+kept
        rows.append(dict(name=name,prompt=r.prompt(name),ids=ids,tokens=tokens,text=text,
                         text_sha256=r.digest(text.encode()),stop="eos" if tokens[-1] in r.EOG else "limit",
                         prompt_n=len(ids),cache_n=0,cap=r.STEPS[name],ignore_eos=False,predicted_n=n,
                         draft_n=offered,draft_n_accepted=accepted,clock=clock))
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

    def test_questions_and_rotations(self):
        self.assertEqual(r.digest(r.encode(r.QUESTIONS)),
                         "4854b23e50e8e83c1ff4c89cd077028db8263ada6d7543adf7fd56a7a11468a4")
        self.assertEqual(r.order(0),tuple(LENGTHS))
        tasks=("advice","python","records","translation")
        for j in range(1,13):
            self.assertEqual(r.order(j),("warm",*tasks,"reset"))
            tasks=tasks[1:]+tasks[:1]
        for j in (-1,13,"0",True):
            with self.assertRaises(ValueError):
                r.order(j)
        e=launch(TIMED,"paired",5)
        e["round"]=6
        self.reject(e,TIMED)

    def test_launches(self):
        for m in (AUTO,RESTRICTED,TIMED):
            answers=deepcopy(self.answers) if m["timed"] else {}
            for j in (range(1,13) if m["timed"] else [0]):
                for arm,cap in r.ARMS.items():
                    e=launch(m,arm,j)
                    counts=r.verify_launch(m,e,arm,answers)
                    self.assertEqual(counts[0],counts[-1])
                    for name,c in zip(r.order(j),counts,strict=True):
                        n=LENGTHS[name]
                        dropped=int(bool(cap) and name in ("warm","reset","advice","records"))
                        self.assertEqual(c["bonuses"],dropped)
                        self.assertEqual(c["views"],n-c["accepted"]+dropped)
                        self.assertEqual(len(c["decisions"]),c["offered"])
                        self.assertEqual(sum(c["decisions"]),c["accepted"])
                        self.assertEqual(c["paired"],sum(c["decisions"][:-1]) if arm=="paired" else 0)
                        self.assertEqual((c["draft_us"],c["verify_us"]),(101*c["offered"],153*c["offered"]))
                        discard=c["offered"]-c["accepted"]+dropped
                        self.assertEqual(c["discarded"],0 if m["timed"] else discard)
                        self.assertEqual(c["score_rows"],0 if m["timed"] else n+discard)

    def test_early_stop_and_limit(self):
        # With a cap of 96, a width-one verification can start after
        # 94 deliveries. With 95 sent, the final position runs alone.
        for accept in (False,True):
            answers={}
            for arm in r.ARMS:
                e=launch(AUTO,arm,accept=accept)
                counts=r.verify_launch(AUTO,e,arm,answers)
                if arm=="x4":
                    continue
                for name,c in zip(LENGTHS,counts,strict=True):
                    n=LENGTHS[name]
                    steps=min(94,n-1)
                    windows=(steps+accept)//(1+accept)
                    self.assertEqual(c["offered"],windows)
                    self.assertEqual(c["accepted"],windows if accept else 0)
                    self.assertEqual(c["bonuses"],int(accept and n%2==0 and n<96))
                    self.assertEqual(c["paired"],windows-1 if arm=="paired" and accept else 0)
                self.reject(e)
        # A matched EOG has a verifier bonus but no delivered token or
        # pending pass at the start of the following request.
        e=launch(AUTO,"paired")
        i=e["trace"].index("llmcpu delivered 151645")
        for extra in (r.PAIRED,"llmcpu delivered 10"):
            changed=deepcopy(e)
            changed["trace"].insert(i+1,extra)
            self.reject(changed)

    def test_omitted_rows_are_not_deliveries(self):
        for match in (0,1):
            e=launch(AUTO,"paired")
            lines=e["trace"]
            # First match ends the warm-up, first rejection occurs in
            # the next request. Only row zero determines a delivered ID.
            i=lines.index(f"llmcpu simple reused 1 {match}")
            def change(at):
                lines[at]=lines[at].rsplit(" ",1)[0]+" "+"f"*64
            change(i-1)
            r.verify_launch(AUTO,e,"paired",self.answers)
            change(i-2)
            self.reject(e)
        e=launch(AUTO,"paired")
        i=e["trace"].index("llmcpu delivered 102")
        e["trace"][i-3]=e["trace"][i-3].rsplit(" ",1)[0]+" "+"a"*64
        self.reject(e)

    def test_markers_and_order(self):
        for m in (AUTO,RESTRICTED,TIMED):
            for mode in ("missing","duplicate","early","late","boundary","extra","bad","rejection"):
                with self.subTest(mode=mode,timed=m["timed"]):
                    e=launch(m,"paired",1 if m["timed"] else 0)
                    lines=e["trace"]
                    a=lines.index(r.PAIRED)
                    mark=lines.pop(a)
                    if mode=="duplicate": lines[a:a]=[mark,mark]
                    if mode=="early": lines.insert(a-1,mark)
                    if mode=="late": lines.insert(a+1,mark)
                    if mode=="boundary": lines.insert(lines.index("llmcpu delivered 151645")+1,mark)
                    if mode=="extra": lines.append(mark)
                    if mode=="bad": lines.insert(a,mark+" ")
                    if mode=="rejection": lines.insert(lines.index("llmcpu simple reused 1 0")+3,mark)
                    self.reject(e,m)
            e=launch(m,"eager",1 if m["timed"] else 0)
            e["trace"].insert(e["trace"].index("llmcpu delivered 102")+1,r.PAIRED)
            self.reject(e,m)

    def test_trace_corruption(self):
        for mode in ("missing","duplicate","position","malformed","vocab","width","reuse","mass","time",
                     "trailing","prefill","delivery","eog","verdict","timed-score","timed-view"):
            with self.subTest(mode=mode):
                m=TIMED if mode.startswith("timed") else AUTO
                e=launch(m,"paired",1 if m["timed"] else 0)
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
                if mode=="prefill": lines[0]=lines[0].replace("21","20")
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
        for arm in r.ARMS:
            e=launch(AUTO,arm)
            e["controls"]["LLMCPU_SIMPLE_PAIR"]="0" if arm=="paired" else "1"
            self.reject(e)
            with self.assertRaises(ValueError):
                r.verify_launch(TIMED,launch(TIMED,arm,1),arm,{})
        e=launch(TIMED,"paired",1)
        e["controls"]["LLMCPU_TEST_SLOT_LOGITS"]="1"
        self.reject(e,TIMED)

    def test_completion(self):
        for key,val in dict(ids=[1,2],tokens=[1]*11,ignore_eos=True,stop="limit",cap=11,predicted_n=10,
                            text="new",prompt="else",draft_n=0,draft_n_accepted=0,clock={},cache_n=1).items():
            with self.subTest(key=key):
                e=launch(AUTO,"paired")
                e["rows"][1][key]=val
                self.reject(e)
        for mode in ("prompt","output","inside","early","empty"):
            e=launch(AUTO,"x4")
            row=e["rows"][1]
            if mode=="prompt": row["ids"][3]+=1
            if mode=="output": row["tokens"][1]=False
            if mode=="inside": row["tokens"][1]=151643
            if mode=="early":
                row["tokens"][-1]=42
                row["stop"]="limit"
            if mode=="empty": row.update(text=" ",text_sha256=r.digest(b" "))
            self.reject(e)
        e=launch(AUTO,"x4")
        e["rows"][-1].update(text="changed",text_sha256=r.digest(b"changed"))
        self.reject(e)

    def test_intervals(self):
        for mode in ("order","missing","start","end","pp","decode","negative","nan","windows"):
            with self.subTest(mode=mode):
                e=launch(TIMED,"paired",1)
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
        row=launch(m,"eager",1 if m["timed"] else 0)["rows"][0]
        t=row["clock"]
        times=t["arrivals_ns"] if t else [0,0]
        chunks=[(ns/1e9,dict(index=0,id_slot=0,tokens=[token],stop=False,content=row["text"] if not i else ""))
                for i,(token,ns) in enumerate(zip(row["tokens"],times,strict=True))]
        settings=dict(temperature=0,seed=1,n_predict=16,ignore_eos=False,backend_sampling=False)
        timings={k:row[k] for k in ("prompt_n","predicted_n","cache_n","draft_n","draft_n_accepted")}
        if t:
            timings.update(prompt_ms=t["prompt_ms"],predicted_ms=t["predicted_ms"])
        final=dict(index=0,id_slot=0,content="",tokens=[],stop=True,truncated=False,stop_type="eos",
                   generation_settings=settings,timings=timings)
        chunks.append((0,final))
        ids=row["ids"].copy()
        if problem=="tokenizer": ids[4]+=1
        if problem=="slot": chunks[1][1]["id_slot"]=1
        if problem=="seed": settings["seed"]=2
        if problem=="backend": settings["backend_sampling"]=True
        if problem=="group": chunks[0][1]["tokens"].extend(chunks[1][1]["tokens"]); chunks.pop(1)
        if problem=="partial": final["truncated"]=True
        if problem=="extra": chunks.append(chunks[-1])
        if problem=="unfinished": chunks.pop()
        if problem=="ignore": settings["ignore_eos"]=True
        rendered=row["prompt"]+" " if problem=="template" else row["prompt"]
        client=SimpleNamespace(json=Mock(side_effect=[{"prompt":rendered},{"tokens":ids}]))
        messages=[dict(role="user",content=r.WARM)]
        chat=dict(messages=messages,reasoning_effort="none")
        local=SimpleNamespace(events=Mock(return_value=iter(chunks)),user_turn=Mock(return_value=messages),
                              chat_template=Mock(return_value=chat))
        clock=Mock(side_effect=[t["start_ns"],t["end_ns"]] if t else [])
        with patch.object(r,"time",SimpleNamespace(perf_counter_ns=clock)):
            observed=r.request(local,client,"warm",m["timed"])
        self.assertEqual(observed,row)
        self.assertEqual(clock.call_count,2 if t else 0)
        local.user_turn.assert_called_once_with([],r.WARM)
        local.chat_template.assert_called_once_with(client,messages,False)
        self.assertEqual(client.json.call_args_list,[call("/apply-template",chat),
            call("/tokenize",dict(content=rendered,add_special=True,parse_special=True))])
        local.events.assert_called_once_with(client,"/completion",dict(id_slot=0,prompt=ids,n_predict=16,
            seed=1,temperature=0,cache_prompt=False,ignore_eos=False,return_tokens=True))

    def test_stream(self):
        self.stream(TIMED)
        self.stream(AUTO)
        for problem in ("template","tokenizer","slot","seed","backend","group","partial","extra","unfinished","ignore"):
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                self.stream(TIMED,problem)


if __name__=="__main__":
    unittest.main()
