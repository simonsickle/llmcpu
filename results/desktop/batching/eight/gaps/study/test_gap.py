"""Synthetic membership, position, control and score regression checks. No model or server."""
from copy import deepcopy
import unittest

import cases as c
import verify as v


def fixture(variant,profile="smoke"):
    files={name:v.BASIS.get(name,"f"*64) for name in v.SOURCES}
    m=v.metadata(variant,"qwen3-0.6b",profile,"a"*64,files,False)
    tokenization={k:[1,5 if k.startswith(("warm-","reset-")) else 10+i] for i,k in enumerate(c.texts(profile))}
    ids=c.inputs(profile,tokenization,m["width"])
    launches=[]
    for arm in c.ARMS:
        trace=[]
        rows=[]
        delivered=[]
        mode=0 if arm=="solo" else 8
        calls=0

        def graph(tasks,index):
            nonlocal calls
            calls+=1
            first=tasks[0]
            n=len(tasks) if index else first[2]
            start=0 if not index else first[2]-1+index
            owners=[t[1] for t in tasks]
            trace.append(f"llmcpu slots view {mode} {n} {owners[0]} {start} {int(index==0)} {len(owners)} {n if not index else 0}")
            if len(owners)>1:
                if any(y!=x+1 for x,y in zip(owners,owners[1:])):
                    trace.append(f"llmcpu gaps {variant} {n} "+" ".join(map(str,owners)))
                trace.append(f"llmcpu slots order {n} 3")
            for key,slot,size,cap in tasks:
                trace.append(f"llmcpu slots scores {slot} {size-1+index} {int(not index)} {m['width']} "+c.digest([size,index]))

        def play(tasks):
            for t in tasks:
                graph([t],0)
            for i in range(1,max(t[3] for t in tasks)):
                batch=[t for t in tasks if t[3]>i]
                while batch:
                    q=[batch.pop(0)]
                    while batch:
                        step=batch[0][1]-q[-1][1]
                        if arm=="pool8" and step!=1: break
                        if variant=="stride" and len(q)>1 and step!=q[1][1]-q[0][1]: break
                        q.append(batch.pop(0))
                    graph(q,i)

        for phase,requested in c.waves(profile).items():
            jobs=[(k,0 if arm=="solo" else s,n,cap) for k,s,n,cap in requested]
            for key,slot,n,cap in jobs:
                tokens=[n+i for i in range(cap)]
                rows.append(dict(case=key,slot=slot,prompt_n=n,output_n=cap,input_sha256=c.digest(ids[key]),
                                 output_sha256=c.digest(tokens),tokens=tokens))
                delivered.extend(tokens)
            if arm=="solo" or phase in ("warm","reset"):
                for t in jobs: play([t])
            elif phase=="refill":
                for t in jobs[:-1]: graph([t],0)
                for t in jobs[:-1]: graph([t],1)
                play([jobs[-1]])
                for t in jobs[:-1]:
                    for i in range(2,t[3]): graph([t],i)
            else: play(jobs)
        e=dict(arm=arm,trace=trace,ordered=int(any("slots order " in x for x in trace)),
               eight=int("llmcpu slots order 8 3" in trace),controls=v.controls(arm,False),flags=v.flags(arm),
               metrics=dict(calls=calls,prompt=sum(map(len,ids.values())),tokens=len(delivered)),
               input_digest=c.digest(ids),delivered=delivered,rows=rows,kernels=["llmcpu Q8_0 GEMV AVX2-FMA"])
        if profile=="full": e["overflow"]="HTTP 400 request (257 tokens) exceeds available context (256)"
        launches.append(e)
    return dict(meta=m,tokenization=tokenization,launches=launches)


class Checks(unittest.TestCase):
    def test_all(self):
        for variant in c.MODES:
            for profile in c.SETS:
                doc=fixture(variant,profile)
                result=v.evaluate(doc)
                self.assertTrue(result["passed"],result["coverage"])

    def test_gap(self):
        base=fixture("stride")
        for marker in ("llmcpu gaps rows 3 0 2 4","llmcpu gaps stride 3 0 2 5","llmcpu gaps stride 3 0 0 0",
                       "llmcpu gaps stride 3 0 2 8","llmcpu gaps stride 3 0 1 2",None):
            d=deepcopy(base)
            trace=d["launches"][2]["trace"]
            i=trace.index("llmcpu gaps stride 3 0 2 4")
            if marker: trace[i]=marker
            else: trace.pop(i)
            with self.subTest(marker=marker),self.assertRaises(ValueError): v.evaluate(d)

    def test_terminal(self):
        d=fixture("rows")
        t=d["launches"][2]["trace"]
        i=next(i for i,s in enumerate(t) if s.startswith("llmcpu slots scores "))
        w=t[i].split()
        w[4]="256"
        t[i]=" ".join(w)
        with self.assertRaises(ValueError): v.evaluate(d)

    def test_control(self):
        for control in ("LLMCPU_TEST_SLOT_LOGITS","LLMCPU_TEST_IDS","LLMCPU_SLOT_GAPS"):
            d=fixture("rows")
            del d["launches"][2]["controls"][control]
            with self.assertRaises(ValueError): v.evaluate(d)

    def test_changed_score(self):
        d=fixture("rows")
        t=d["launches"][2]["trace"]
        i=t.index("llmcpu gaps rows 3 0 2 5")+3
        t[i]=t[i].rsplit(" ",1)[0]+" "+"b"*64
        result=v.evaluate(d)
        self.assertFalse(result["passed"])
        self.assertEqual(result["differences"]["gaps"]["irregular3-2"]["same_history"],[1])


if __name__=="__main__":
    unittest.main()
