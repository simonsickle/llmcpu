"""Exercise width selection, target verification and request boundaries without a model."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from fractions import Fraction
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
        if arm in ("quad","adaptive"):
            markers.append(r.FOUR)
    rows,lines=[],[]
    step=dict(direct=900_000,one=800_000,quad=750_000,adaptive=650_000)[arm]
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
        history=""
        offered=accepted=i=window=0
        while i<n:
            pp=int(i==0)
            width=0 if pp else min(r.STEPS[name]-i-1,cap)
            if width and arm=="adaptive":
                # Independently use the inequality for expected progress per unit cost.
                recent=history[-16:]
                h,n_seen=recent.count("Y"),len(recent)
                p=Fraction(1+h,2+n_seen)
                width=3 if width>=3 and (1+p+p*p+p**3)*2>(1+p)*3 else 1
                lines.append(f"llmcpu simple adapt {h} {n_seen} {width}")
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
                history+="Y"*kept+("N" if kept!=width else "")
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

    def test_diagnostics_and_timing(self):
        self.assertEqual(r.digest(r.encode(r.QUESTIONS)),
                         "aa875a8efb1747bd5dd5ecfc61a40a996d18668f76c6754f4309c08685aeb0b2")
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
                        if arm!="adaptive":
                            self.assertEqual(bool(c["four"]),cap==3)
                        else:
                            self.assertTrue({d[0] for d in decisions}<={1,3})
                            self.assertEqual(decisions[0][0],1)

    def test_threshold(self):
        # Compare against exact expected progress for every history size.
        for n in range(17):
            for hits in range(n+1):
                p=Fraction(hits+1,n+2)
                h=[1]*hits+[0]*(n-hits)
                self.assertEqual(r.choice(h,3),3 if 2*(1+p+p*p+p**3)>3*(1+p) else 1)
                self.assertEqual([r.choice(h,i) for i in range(3)],[0,1,1])

    def test_every_stop_length(self):
        # Force early EOGs, missing bonuses, and tails at the fixed budget.
        early=bonus=0
        for start in range(2,97,4):
            lengths={task:min(96,start+j) for j,task in enumerate(r.TASKS)}
            with patch.dict(LENGTHS,lengths):
                for hit in (False,True):
                    e=launch(AUTO,"adaptive",accept=hit)
                    events=iter(e["trace"])
                    for row in e["rows"]:
                        scores,c=r.replay(row,events,3,False,adaptive=True)
                        n=len(row["tokens"])
                        self.assertEqual(len(scores),n)
                        self.assertEqual(c["discarded"],c["offered"]-c["accepted"]+c["bonuses"])
                        sent=1
                        for i,(w,kept,amount,matched) in enumerate(c["decisions"]):
                            remaining=n-sent
                            expected_width=3 if hit and i>=2 and row["cap"]-sent>=4 else 1
                            self.assertEqual(w,expected_width)
                            self.assertEqual(matched,hit and remaining<w)
                            self.assertEqual(kept,0 if not hit else remaining-1 if matched else w)
                            self.assertEqual(amount,min(kept+1,remaining))
                            sent+=amount
                        self.assertIn(n-sent,[0,1])
                        if sent<n:
                            self.assertEqual(n,96)
                        bonus+=c["bonuses"]
                        early+=c["matched_eog"]
                    self.assertIsNone(next(events,None))
        self.assertGreater(min(bonus,early),0)

    def test_observations(self):
        for m in (AUTO,TIMED,RESTRICTED):
            j=int(m["timed"])
            e=launch(m,"adaptive",j)
            lines=e["trace"]
            records=[k for k in lines if k.startswith(r.ADAPT)]
            self.assertEqual(records.count(r.ADAPT+"0 0 1"),6)
            # The miss after two successful predictions contributes one
            # observed verdict, ignoring both unverified successors.
            self.assertEqual(records[1:5],[r.ADAPT+x for x in ("0 0 1","1 1 1","2 2 3","2 3 1")])
            for old,new in (("0 0 1","0 0 3"),("2 2 3","2 2 1"),("2 3 1","2 5 1"),
                            ("11 16 1","12 16 1"),("12 16 3","12 17 3"),("1 1 1","1 01 1")):
                bad=deepcopy(e)
                bad["trace"][lines.index(r.ADAPT+old)]=r.ADAPT+new
                self.reject(bad,m)
            i=lines.index(r.ADAPT+"2 2 3")
            for change in ([],[lines[i]]*2,[lines[i+1],lines[i]]):
                bad=deepcopy(e)
                bad["trace"][i:i+1]=change
                self.reject(bad,m)
            bad=deepcopy(e)
            bad["trace"][-1]=r.ADAPT+"0 0 1"
            self.reject(bad,m)
            # Preserving every delivered answer while changing proposal
            # choices still violates the timed replay contract.
            if m["timed"]:
                self.reject(launch(m,"adaptive",j,accept=True),m)
            else:
                ref={}
                r.verify_launch(m,launch(m,"direct"),"direct",ref)
                with self.assertRaisesRegex(ValueError,"Missing adaptive width"):
                    r.verify_launch(m,launch(m,"adaptive",accept=False),"adaptive",ref)

    def test_dispatch_and_controls(self):
        for m in (AUTO,RESTRICTED,TIMED):
            for arm in r.ARMS:
                e=launch(m,arm,int(m["timed"]))
                for marker in (r.TWO,r.FOUR,r.POOL,r.READY,r.ORDER,r.g.MARKER,
                               "llmcpu Q4_K raw rows AVX2","llmcpu simple pair enabled",r.ADAPT+"0 0 1"):
                    bad=deepcopy(e)
                    if marker in bad["kernels"]:
                        bad["kernels"].remove(marker)
                    else:
                        bad["kernels"]=sorted(bad["kernels"]+[marker])
                    self.reject(bad,m)
                for key in ("LLMCPU_SIMPLE_ADAPT","LLMCPU_Q4_TWO","LLMCPU_Q4_FOUR"):
                    bad=deepcopy(e)
                    bad["controls"][key]="0" if key in bad["controls"] else "1"
                    self.reject(bad,m)
                bad=deepcopy(e)
                bad["trace"].insert(0,r.ADAPT+"0 0 1")
                self.reject(bad,m)
        e=launch(AUTO,"adaptive")
        e["flags"][e["flags"].index("--spec-draft-n-max")+1]="1"
        self.reject(e)

    def test_target_and_clocks(self):
        for mode in ("score","discard","id","position","reset","prompt","verdict","offered","mass",
                     "accepted","batch","extra","view","fill","rotation","width","stop","dropped"):
            with self.subTest(mode=mode):
                e=launch(AUTO,"adaptive")
                lines=e["trace"]
                i=lines.index("llmcpu window 3 0 1.000000 101 153")
                # The disagreement uses the first of four scores. The
                # following three are discarded and may differ.
                if mode=="discard":
                    for j in range(i-4,i-1):
                        lines[j]=lines[j][:-64]+"f"*64
                    r.verify_launch(AUTO,e,"adaptive",self.answers)
                    continue
                if mode=="score": lines[i-5]=lines[i-5][:-64]+"f"*64
                if mode=="id": lines[i+1]="llmcpu delivered 0"
                if mode=="position": lines[i-5]=lines[i-4]
                if mode=="reset": e["rows"][-1]["ids"][3]+=1
                if mode=="prompt": e["rows"][2]["prompt"]+=" "
                if mode=="verdict": lines[i]=lines[i].replace("3 0 ","3 4 ")
                if mode=="offered": e["rows"][1]["draft_n"]+=1
                if mode=="accepted": e["rows"][1]["draft_n_accepted"]+=1
                if mode=="mass": lines[i]=lines[i].replace("1.000000","0.500000")
                if mode=="batch": lines[i-6]="llmcpu verified batch 2"
                if mode=="extra": lines.append(lines[-1])
                if mode=="view": lines[i-7]=lines[0]
                if mode=="fill": lines[i-1]="llmcpu simple reused 1 1"
                if mode=="rotation": e["rows"][1],e["rows"][2]=e["rows"][2],e["rows"][1]
                if mode=="width": e["rows"][1]["cap"]=95
                if mode=="stop": e["rows"][1]["stop"]="limit"
                if mode=="dropped": lines.pop(i-2)
                self.reject(e)
        for mode in ("interval","arrival","duration","eog","scores","rotation"):
            e=launch(TIMED,"adaptive",1)
            c=e["rows"][1]["clock"]
            if mode=="interval":
                i=e["trace"].index("llmcpu window 3 0 1.000000 101 153")
                e["trace"][i]=e["trace"][i].replace(" 153"," 999999")
            if mode=="arrival": c["arrivals_ns"].pop()
            if mode=="duration": c["predicted_ms"]*=3
            if mode=="eog": e["rows"][1]["ignore_eos"]=True
            if mode=="scores": e["controls"]["LLMCPU_TEST_SLOT_LOGITS"]="1"
            if mode=="rotation": e["round"]=2
            self.reject(e,TIMED)

    def test_previous_widths(self):
        # Reconstruct real fixed-width windows and scores from the earlier
        # workload. These archived questions are never measured here.
        import gzip
        import json
        for phase,checksum in (("check","fdf9995550450195bc7b4a912f396a4e9c07e9f82e3668a38a0567658db211fc"),
                               ("avx2","71d1e9a07e00336251a03a5e7b0a818ef5d770a67dabf10306c20ede294abb97")):
            raw=(r.SOURCE.parent/"raw"/f"width271-{phase}.json.gz").read_bytes()
            self.assertEqual(r.digest(raw),checksum)
            doc=json.loads(gzip.decompress(raw))
            for e,reference in zip(doc["launches"],doc["summary"]["launches"],strict=True):
                events=iter(e["trace"])
                scores,counts=zip(*(r.replay(row,events,e["cap"],False) for row in e["rows"]))
                self.assertIsNone(next(events,None))
                if e["arm"]=="direct":
                    direct=scores
                self.assertEqual(scores,direct)
                self.assertEqual(list(counts),reference["counts"])


if __name__=="__main__":
    unittest.main()
