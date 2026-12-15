"""Synthetic slot schedules for offline proof and timing regression tests."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import audit
import paired
import work as w


def setup(alias="qwen3-0.6b",weights="repack",isa="auto"):
    source={k:w.HELPERS.get(k,"a"*64) for k in w.FILES}
    m=w.metadata(alias,weights,isa,"0"*64,source)
    raw={}
    for i,(k,text) in enumerate(w.prompts().items()):
        raw[k]=dict(tokens=[1,2 if k.startswith(("warm-","reset-")) else i+3])
        if k in w.CHAT_KEYS: raw[k].update(prompt="<user>"+text+"\n")
    return m,raw,w.inputs(m,raw)


def entry(m,ids,arm,ctx,timed=False):
    markers=(["llmcpu Q8_0 GEMV AVX2-FMA"] if m["isa"]=="avx2" else
             ["llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu greedy AVX2"])
    return dict(ctx=ctx,arm=arm,input_digest=w.digest(ids),controls=w.controls(m,arm,timed),flags=w.flags(m,arm,ctx),
                ordered=int(arm!="solo"),kernels=markers)


def sample(m,ids,arm,ctx):
    e=entry(m,ids,arm,ctx)
    trace=[]
    e.update(trace=trace,delivered=[],waves={})
    mode=0 if arm=="solo" else 2

    def graph(rows,step):
        owners=[r["slot"] for r in rows]
        first=rows[0]
        size=first["prompt_n"]
        n=len(rows) if step else size
        start=size-1+step if step else 0
        trace.append(f"llmcpu slots view {mode} {n} {owners[0]} {start} {int(not step)} {len(rows)} {0 if step else n}")
        if len(owners)>1:
            if owners[-1]-owners[0]+1>n:
                trace.append(f"llmcpu gaps rows {n} "+" ".join(map(str,owners)))
            trace.append(f"llmcpu slots order {n} 3")
        for row in rows:
            h=w.digest([row["input_sha256"],step])
            trace.append(f'llmcpu slots scores {row["slot"]} {row["prompt_n"]-1+step} {int(not step)} {m["width"]} {h}')

    def play(rows):
        for r in rows: graph([r],0)
        for i in range(1,max(r["output_n"] for r in rows)):
            live=[r for r in rows if r["output_n"]>i]
            while live:
                group=[live.pop(0)]
                if group[0]["prompt_n"]-1+i<256:
                    while live and live[0]["prompt_n"]-1+i<256:
                        if arm=="default" and live[0]["slot"]!=group[-1]["slot"]+1: break
                        group.append(live.pop(0))
                graph(group,i)

    for wave,tasks in w.waves(ctx).items():
        rows=[]
        for rank,(key,s,n,cap) in enumerate(tasks):
            steps=cap if wave!="natural" or key=="count" else 2
            tok=[ids[key][1]]*steps
            slot=0 if mode==0 else rank%4 if s is None else s
            r=dict(case=key,slot=slot,prompt_n=len(ids[key]),input_sha256=w.digest(ids[key]),tokens=tok,
                   output_n=len(tok),output_sha256=w.digest(tok))
            if wave=="natural":
                r.update(cap=cap,stop="limit" if steps==cap else "eos",text_sha256=w.digest(key))
            rows.append(r)
            e["delivered"].extend(tok)
        e["waves"][wave]=rows
        if mode==0 or wave in ("warm","reset"):
            for r in rows: play([r])
        elif wave=="natural":
            for r in rows[:4]: graph([r],0)
            graph(rows[:4],1)
            play([rows[4]])
            for step in range(2,rows[1]["output_n"]): graph([rows[1]],step)
            play(rows[5:])
        else: play(rows)
    e["metrics"]=dict(calls=sum(x.startswith("llmcpu slots view ") for x in trace),
                      prompt=sum(r["prompt_n"] for rows in e["waves"].values() for r in rows),
                      tokens=len(e["delivered"]))
    return e


def fixture():
    m,raw,ids=setup()
    doc=dict(meta=m,inputs=raw,launches=[sample(m,ids,a,n) for n in w.CONTEXTS for a in w.ARMS])
    doc["result"]=audit.evaluate(doc)[0]
    return doc


def timed(doc,ctx=512,pairs=6):
    h,m,raw,refs,_=audit.proof(w.encode(doc))
    gold=refs[ctx]
    ids=w.inputs(m,raw)
    entries=[]
    for pair,arm,sequence in paired.order(pairs):
        e=entry(m,ids,arm,ctx,True)
        e.update(pair=pair,intervals={})
        for key in ("warm","reset"):
            e[key]=[dict(gold[k],slot=s) for k,s,n,cap in w.waves(ctx)[key]]
        for group in sequence:
            waves={}
            starts=[]
            now=0
            for phase,jobs in paired.layout(ctx,pair,group).items():
                starts.append(now)
                rows=[]
                for i,(k,s,n,cap) in enumerate(jobs):
                    slot=i%4 if s is None else s
                    a=now+i//4*64+i%4*5
                    b=a+64-(i%4)*2-int(arm=="gaps")
                    rows.append(dict(gold[k],slot=slot,clock_ns=[a,b]))
                waves[phase]=rows
                now=max(r["clock_ns"][1] for r in rows)+1
            all_rows=[r for batch in waves.values() for r in batch]
            total=sum(r["output_n"] for r in all_rows)
            metrics=dict(tokens=total,prompt=sum(r["prompt_n"] for r in all_rows),calls=total-1)
            e["intervals"][group]=dict(waves=waves,metrics=metrics,starts_ns=starts,wall_ns=now-1)
        entries.append(e)
    return dict(meta=paired.metadata(h,m,ctx,pairs),launches=entries,
                result=paired.summary(entries,ctx,pairs,m,ids,gold))


class Checks(unittest.TestCase):
    def test_all_masks(self):
        m,raw,ids=setup("granite-moe","mapped","avx2")
        for ctx in w.CONTEXTS:
            e=sample(m,ids,"gaps",ctx)
            stats,_=audit.scores(e,m,"gaps",ctx,ids)
            self.assertEqual(set(w.MASKS)&stats["full"].keys(),set(w.MASKS))
            self.assertEqual(bool(stats["late"]),ctx==512)
            self.assertEqual(len(stats["late"]),8 if ctx==512 else 0)

    def test_score_drift(self):
        d=fixture()
        trace=d["launches"][-1]["trace"]
        i=next(i for i,x in enumerate(trace) if x.startswith("llmcpu gaps rows 2 1 3"))+2
        trace[i]=trace[i].rsplit(" ",1)[0]+" "+"0"*64
        with self.assertRaisesRegex(ValueError,"changed complete score"): audit.evaluate(d)

    def test_owner_and_marker(self):
        m,raw,ids=setup()
        e=sample(m,ids,"gaps",512)
        for field in ("missing","width","bad_owner","policy","pitch","first","overlap"):
            data=deepcopy(e)
            t=data["trace"]
            i=t.index("llmcpu gaps rows 3 0 1 3")
            if field=="missing": t.pop(i)
            if field=="width": t[i]="llmcpu gaps rows 2 0 1 3"
            if field=="bad_owner": t[i]="llmcpu gaps rows 3 0 2 3"
            if field=="policy": data["controls"]["LLMCPU_SLOT_POLICY"]="pool8"
            if field=="pitch": data["flags"]=w.flags(m,"gaps",256)
            if field=="first": data["waves"]["natural"][1]["slot"]=3
            if field=="overlap": data["waves"]["warm"][0]["slot"]=2
            with self.subTest(field=field),self.assertRaises(ValueError): audit.scores(data,m,"gaps",512,ids)

    def test_no_grouped_late(self):
        m,raw,ids=setup()
        e=sample(m,ids,"gaps",512)
        t=e["trace"]
        i=t.index("llmcpu slots view 2 1 1 256 0 1 0")
        early=t[i:i+4]
        self.assertIn(" 3 256 ",early[3])
        t[i:i+4]=["llmcpu slots view 2 2 1 256 0 2 0","llmcpu gaps rows 2 1 3",
                  "llmcpu slots order 2 3",early[1],early[3]]
        e["metrics"]["calls"]-=1
        with self.assertRaisesRegex(ValueError,"Late row"): audit.scores(e,m,"gaps",512,ids)

    def test_controls(self):
        import bench
        for weight in w.WEIGHTS:
            for isa in w.ISAS:
                m,_,_=setup(weights=weight,isa=isa)
                for ctx in w.CONTEXTS:
                    for arm in w.ARMS:
                        for timed in (False,True):
                            args=SimpleNamespace(binary="server",model="model",scores=not timed)
                            argv=["server","-m","model",*w.flags(m,arm,ctx)]
                            env=w.controls(m,"solo" if arm=="solo" else "default",False)
                            if timed: del env["LLMCPU_TEST_SLOT_LOGITS"]
                            entry=dict(arm=arm,ctx=ctx)
                            bench.configure(args,m,entry,argv,env)
                            self.assertEqual(env,w.controls(m,arm,timed))

    def test_replay(self):
        score=fixture()
        timing=timed(score)
        data=paired.verify(w.encode(timing),w.encode(score))
        self.assertEqual(data["natural"]["wall_s"]["wins"],6)
        self.assertEqual(len(data["sparse"]["per_request_ms"]),12)

    def test_changed_timing(self):
        score=fixture()
        timing=timed(score,256,4)
        h,m,raw,refs,_=audit.proof(w.encode(score))
        ids=w.inputs(m,raw)
        for key in ("stop","clock","last","control","arm"):
            e=deepcopy(timing["launches"][1])
            queue=e["intervals"]["natural"]
            if key=="stop": queue["waves"]["natural"][0]["stop"]="limit"
            if key=="clock": queue["waves"]["natural"][4]["clock_ns"]=[1,2]
            if key=="last": queue["wall_ns"]+=1
            if key=="control": e["controls"]["LLMCPU_TEST_IDS"]="1"
            if key=="arm": e["arm"]="default"
            with self.subTest(key=key),self.assertRaises(ValueError):
                paired.launch(e,256,1,"gaps",list(paired.GROUPS),m,ids,refs[256])


if __name__=="__main__":
    unittest.main()
