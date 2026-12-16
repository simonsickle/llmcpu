"""Model-free checks of target positions, dispatch, stop accounting and delivery."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType
import unittest
from unittest.mock import patch

r=ModuleType("fixture_trace")
r.__file__=str(Path(__file__).resolve().with_name("trace.py"))
exec(compile(Path(r.__file__).read_bytes(),r.__file__,"exec"),r.__dict__)
AUTO=dict(avx2=False,timed=False)
RESTRICTED=dict(avx2=True,timed=False)
TIMED=dict(avx2=False,timed=True)
LENGTHS=dict(warm=2,advice=11,python=96,records=14,translation=9,reset=2)


def launch(m,arm,round=0,place=0,start_ns=1_000_000_000,*,accept=None):
    """Construct synthetic deliveries from an independent sequence of proposals."""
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
        if arm=="quad":
            markers.append(r.FOUR)
        if arm in ("three","direct"):
            markers.append(r.ROWS)
    rows,lines=[],[]
    step=dict(direct=900_000,one=800_000,three=750_000,quad=650_000)[arm]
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
        offered=accepted=i=window=0
        while i<n:
            pp=int(i==0)
            width=0 if pp else min(r.STEPS[name]-i-1,cap)
            count=len(ids) if pp else 1+width
            pos=len(ids)+i-1
            if not timed:
                lines.append(f"llmcpu slots view 0 {count} 0 {0 if pp else pos} {pp} {1+width} {pp*len(ids)}")
            kept=0
            early=False
            if width:
                lines.append(f"llmcpu verified batch {width+1}")
                matches=(3,1,0,2)[window%4] if accept is None else (width if accept else 0)
                kept=min(matches,width)
                if kept>=n-i and n-i<width:
                    kept=n-i-1
                    early=True
                window+=1
            part=tokens[i:i+kept+1]
            if not timed:
                for j in range(1+width):
                    score=r.digest(r.encode([tokens[0],i+j,j>=len(part)]))
                    lines.append(f"llmcpu slots scores 0 {pos+j} {pp} 151936 {score}")
            if width:
                if early:
                    lines.append(f"llmcpu simple matched EOG {len(part)} {width}")
                fill=int(kept==width)
                lines.append(f"llmcpu simple reused {kept+1-fill} {fill}")
                lines.append(f"llmcpu window {width} {kept} 1.000000 101 153")
                offered+=width
                accepted+=kept
            lines.extend(f"llmcpu delivered {t}" for t in part)
            i+=len(part)
        rows.append(dict(name=name,prompt=r.prompt(name),ids=ids,tokens=tokens,text=text,
                         text_sha256=r.digest(text.encode()),stop="eos" if tokens[-1] in r.EOG else "limit",
                         prompt_n=len(ids),cache_n=0,cap=r.STEPS[name],ignore_eos=False,predicted_n=n,
                         draft_n=offered,draft_n_accepted=accepted,clock=clock))
    if wide and cap:
        markers.append(r.TWO)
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

    def test_captured_early_stops(self):
        # The earlier Q8 draft test includes zero, one, two and four
        # proposals. Compare every committed position to the direct run.
        import gzip
        import json
        folder=Path(r.s.__file__).parent/"raw"
        for phase,h in (("check","06eaa1fb36081dcc6b630730fb64a45fb9b398451dab8e137dc562af3e33e367"),
                        ("avx2","650f860caf0af506ccf84588f28deb333c60e5df4cf3ec189195135064f82a58")):
            raw=(folder/f"stop210-{phase}.json.gz").read_bytes()
            self.assertEqual(r.digest(raw),h)
            doc=json.loads(gzip.decompress(raw))
            direct=None
            for e in doc["launches"]:
                expected=doc["summary"]["arms"][e["arm"]]
                events=iter(e["trace"])
                scores,counts=zip(*(r.replay(row,events,e["cap"],False) for row in e["rows"]))
                self.assertIsNone(next(events,None))
                if e["cap"]==0:
                    direct=scores
                self.assertEqual(scores,direct)
                self.assertEqual([c["decisions"] for c in counts],expected["decisions"])
                for key in ("views","offered","accepted","bonuses","matched_eog","score_rows","discarded"):
                    self.assertEqual(sum(c[key] for c in counts),expected[key])

    def test_diagnostics_and_timing(self):
        self.assertEqual(r.digest(r.encode(r.QUESTIONS)),
                         "4854b23e50e8e83c1ff4c89cd077028db8263ada6d7543adf7fd56a7a11468a4")
        for j in (-1,9,"0",True):
            with self.assertRaises(ValueError):
                r.order(j)
        for m in (AUTO,RESTRICTED,TIMED):
            answers=deepcopy(self.answers) if m["timed"] else {}
            for j in (range(1,9) if m["timed"] else [0]):
                shift=max(0,j-1)%4
                self.assertEqual(r.order(j),("warm",*r.TASKS[shift:],*r.TASKS[:shift],"reset"))
                for arm,cap in r.ARMS.items():
                    counts=r.verify_launch(m,launch(m,arm,j),arm,answers)
                    self.assertEqual(counts[0],counts[-1])
                    for name,c in zip(r.order(j),counts,strict=True):
                        decisions,n=c["decisions"],LENGTHS[name]
                        self.assertEqual(c["views"],n-c["accepted"]+c["bonuses"])
                        self.assertEqual(c["offered"],sum(x[0] for x in decisions))
                        self.assertEqual(c["accepted"],sum(x[1] for x in decisions))
                        self.assertEqual(c["four"],sum(x[0]==3 for x in decisions))
                        self.assertEqual(c["matched_eog"],sum(x[3] for x in decisions))
                        self.assertEqual(c["bonuses"],sum(x[1]==x[2] for x in decisions))
                        self.assertEqual(c["draft_us"],101*len(decisions))
                        self.assertEqual(c["verify_us"],153*len(decisions))
                        discard=c["offered"]-c["accepted"]+c["bonuses"]
                        self.assertEqual(c["discarded"],0 if m["timed"] else discard)
                        self.assertEqual(c["score_rows"],0 if m["timed"] else n+discard)
                        self.assertEqual(bool(c["four"]),cap==3)

    def test_every_stop_length(self):
        # Cover both matched and rejected terminal IDs. The separate
        # singleton uses the last available position at the 96-token cap.
        for start in range(2,97,4):
            lengths=dict(zip(r.TASKS,[min(96,start+j) for j in range(4)]))
            with patch.dict(LENGTHS,lengths):
                for hit in (False,True):
                    answers={}
                    for arm,cap in r.ARMS.items():
                        e=launch(AUTO,arm,accept=hit)
                        counts=r.verify_launch(AUTO,e,arm,answers)
                        if not cap:
                            continue
                        for stop,c in zip(lengths.values(),counts[1:-1],strict=True):
                            last=(stop-2)%(cap+1)+1
                            available=min(cap,95-(stop-last))
                            bonus=int(hit and last==available)
                            early=int(hit and last<available)
                            self.assertEqual((c["bonuses"],c["matched_eog"]),(bonus,early))
                            singleton=int(stop==96 and (not hit or last==1))
                            remaining=stop-1-singleton
                            windows=(remaining+cap)//(cap+1) if hit else remaining
                            self.assertEqual(len(c["decisions"]),windows)
                            delivered=sum(x[2] for x in c["decisions"])
                            self.assertEqual(delivered,remaining)
                            if not hit and stop==96:
                                self.assertEqual([x[0] for x in c["decisions"][-3:]],
                                                 [min(cap,v) for v in (3,2,1)])

    def test_dispatch_and_controls(self):
        for m in (AUTO,TIMED,RESTRICTED):
            for arm in r.ARMS:
                j=int(m["timed"])
                for marker in (r.TWO,r.FOUR,r.POOL,r.READY,r.ORDER,r.g.MARKER,
                               "llmcpu Q4_K raw rows AVX2","llmcpu simple pair enabled"):
                    e=launch(m,arm,j)
                    if marker in e["kernels"]:
                        e["kernels"].remove(marker)
                    else:
                        e["kernels"]=sorted(e["kernels"]+[marker])
                    self.reject(e,m)
                e=launch(m,arm,j)
                e["controls"]["LLMCPU_Q4_FOUR"]="0" if arm=="quad" else "1"
                self.reject(e,m)
                e=launch(m,arm,j)
                e["controls"]["LLMCPU_Q4_TWO"]="t0_2"
                self.reject(e,m)
        e=launch(AUTO,"three")
        e["kernels"].remove(r.ROWS)
        self.reject(e)
        e=launch(AUTO,"quad")
        e["kernels"].append(r.FOUR)
        e["kernels"].sort()
        self.reject(e)
        e=launch(AUTO,"quad")
        e["flags"][e["flags"].index("--spec-draft-n-max")+1]="1"
        self.reject(e)

    def test_discarded_rows(self):
        for arm in ("one","quad"):
            e=launch(AUTO,arm)
            lines=e["trace"]
            # Only the first of the warm-up verification's score rows
            # belongs to a delivered ID. Remaining scores are unused.
            i=lines.index(f"llmcpu verified batch {e['cap']+1}")
            for j in range(i+2,i+e["cap"]+2):
                lines[j]=lines[j][:-64]+"f"*64
            r.verify_launch(AUTO,e,arm,self.answers)
            lines[i+1]=lines[i+1][:-64]+"f"*64
            self.reject(e)
        # A rejected middle proposal retains only scores through the
        # first mismatch. The following target call recomputes the suffix.
        e=launch(AUTO,"quad")
        lines=e["trace"]
        i=lines.index("llmcpu simple reused 2 0")
        for j in (i-1,i-2):
            lines[j]=lines[j][:-64]+"a"*64
        r.verify_launch(AUTO,e,"quad",self.answers)
        lines[i-3]=lines[i-3][:-64]+"a"*64
        self.reject(e)

    def test_window_events(self):
        for m in (AUTO,TIMED):
            j=int(m["timed"])
            for mode in ("position","width","keep","extra","remove","duplicate","wrong-ID","mass",
                         "time","fill","clock","batch","scores","shift","decision"):
                with self.subTest(m=m,mode=mode):
                    e=launch(m,"quad",j)
                    lines=e["trace"]
                    i=lines.index(r.EARLY+"1 3")
                    if mode=="position": lines[i]=r.EARLY+"2 3"
                    if mode=="width": lines[i]=r.EARLY+"1 2"
                    if mode=="keep": lines[i+2]=lines[i+2].replace("3 0 ","3 4 ")
                    if mode=="extra": lines.append(lines[-1])
                    if mode=="remove": lines.remove(lines[i])
                    if mode=="duplicate": lines.insert(i,lines[i])
                    if mode=="wrong-ID": lines[i+3]="llmcpu delivered 0"
                    if mode=="mass": lines[i+2]=lines[i+2].replace("1.000000","0.900000")
                    if mode=="time": lines[i+2]=lines[i+2].replace(" 101 "," 0 ")
                    if mode=="fill": lines[i+1]="llmcpu simple reused 1 1"
                    if mode=="clock": e["rows"][0]["clock"]=None if m["timed"] else {}
                    if mode=="batch": lines[lines.index("llmcpu verified batch 4")]="llmcpu verified batch 3"
                    if mode=="scores": lines.insert(0,launch(AUTO,"quad")["trace"][1])
                    if mode=="shift": e["rows"][1],e["rows"][2]=e["rows"][2],e["rows"][1]
                    if mode=="decision":
                        # A rejection instead of a match can return the same
                        # end token. It still changes the sequence of decisions.
                        e["trace"]=[line for line in lines if not line.startswith(r.EARLY)]
                    self.reject(e,m)

    def test_scores_and_terminal_validation(self):
        for mode in ("pos","vocab","short","extra","dropped","number","stop","hidden-eog","truncated",
                     "clock","empty","reset","offered","accepted","cap","view","width"):
            with self.subTest(mode=mode):
                e=launch(AUTO,"quad")
                row=e["rows"][1]
                lines=e["trace"]
                i=lines.index("llmcpu verified batch 4")+1
                if mode=="pos": lines[i]=lines[i+1]
                if mode=="vocab": lines[i]=lines[i].replace("151936","151935")
                if mode=="short": lines[i]=lines[i][:-1]
                if mode=="extra": lines.insert(i,lines[i])
                if mode=="dropped": lines.pop(i+3)
                if mode=="number": row["tokens"][1]=False
                if mode=="stop": row["stop"]="limit"
                if mode=="hidden-eog": row["tokens"][1]=151645
                if mode=="truncated": row["tokens"][-1]=10
                if mode=="clock": row["clock"]={}
                if mode=="empty": row.update(text=" ",text_sha256=r.digest(b" "))
                if mode=="reset": e["rows"][-1]["ids"][3]+=1
                if mode=="offered": row["draft_n"]+=1
                if mode=="accepted": row["draft_n_accepted"]+=1
                if mode=="cap": row["cap"]=95
                if mode=="view": lines[i-2]=lines[0]
                if mode=="width": lines[i-2]=lines[i-2].replace(" 4 "," 3 ")
                self.reject(e)

    def test_timing_replay(self):
        for arm in r.ARMS:
            with self.assertRaises(ValueError):
                r.verify_launch(TIMED,launch(TIMED,arm,1),arm,{})
        for mode in ("interval","arrival","duration","eog","scores","rotation","decisions"):
            e=launch(TIMED,"quad",1)
            c=e["rows"][1]["clock"]
            if mode=="interval":
                i=e["trace"].index("llmcpu window 3 0 1.000000 101 153")
                e["trace"][i]=e["trace"][i].replace(" 153"," 999999")
            if mode=="arrival": c["arrivals_ns"].pop()
            if mode=="duration": c["predicted_ms"]*=3
            if mode=="eog": e["rows"][1]["ignore_eos"]=True
            if mode=="scores": e["controls"]["LLMCPU_TEST_SLOT_LOGITS"]="1"
            if mode=="rotation": e["round"]=2
            if mode=="decisions": e=launch(TIMED,"quad",1,accept=True)
            self.reject(e,TIMED)


if __name__=="__main__":
    unittest.main()
