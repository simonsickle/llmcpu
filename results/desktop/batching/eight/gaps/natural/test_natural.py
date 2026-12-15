"""Synthetic score and request schedules. This test never loads a server or model."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import check as q
from check import c, ck, v


def dump(obj):
    return json.dumps(obj,separators=(",",":")).encode()


def fixture():
    files={k:v.BASIS.get(k,"f"*64) for k in v.SOURCES}
    m=q.metadata("qwen3-0.6b","0"*64,files)
    inputs={k:dict(prompt="<user>"+text+"\n",tokens=[1,i+2]) for i,(k,text,_) in enumerate(q.ALL)}
    ids=q.validate_inputs(inputs,m["width"])

    def row(key,s):
        cap=q.CAPS[key]
        steps=cap if key=="count" else (1 if key=="word" else 2)
        tokens=[ids[key][-1]+i for i in range(steps)]
        return dict(case=key,slot=s,prompt_n=len(ids[key]),cap=cap,tokens=tokens,output_n=steps,
                    input_sha256=c.digest(ids[key]),output_sha256=c.digest(tokens),text_sha256=c.digest(key),
                    stop="limit" if steps==cap else "eos")

    launches=[]
    for arm in c.ARMS:
        n=1 if arm=="solo" else 8
        probes=[row("probe",i%n) for i in range(8)]
        rows=[row(k,(2 if i==8 else i)%n) for i,k in enumerate(q.KEYS)]
        trace=[]
        def graph(items,i):
            first=items[0]
            w=len(items)
            length=w if i else first["prompt_n"]
            start=0 if not i else first["prompt_n"]+i-1
            pp=0 if i else length
            mode=0 if n==1 else 8
            trace.append(f'llmcpu slots view {mode} {length} {first["slot"]} {start} {int(not i)} {w} {pp}')
            if w>1:
                owners=[r["slot"] for r in items]
                if owners[-1]-owners[0]>=w:
                    trace.append(f"llmcpu gaps rows {w} "+" ".join(map(str,owners)))
                trace.append(f"llmcpu slots order {w} 3")
            for r in items:
                h=c.digest([r["case"],i])
                trace.append(f'llmcpu slots scores {r["slot"]} {r["prompt_n"]+i-1} {int(not i)} {m["width"]} {h}')
        def one(r):
            for i in range(r["output_n"]): graph([r],i)
        for r in probes: one(r)
        if n==1:
            for r in rows: one(r)
        else:
            for r in rows[:9]: graph([r],0)
            if arm=="gaps":
                graph(rows[:2]+rows[3:8],1)
            else:
                graph(rows[:2],1)
                graph(rows[3:8],1)
            graph([rows[8]],1)
            for i in range(2,rows[1]["output_n"]): graph([rows[1]],i)
            for r in rows[9:]: one(r)
        calls=sum(x.startswith("llmcpu slots view ") for x in trace)-16
        for r in reversed(probes): one(r)
        launches.append(dict(arm=arm,controls=v.controls(arm,False),flags=v.flags(arm),ordered=int(n==8),eight=0,
                             trace=trace,submitted=q.KEYS,input_digest=c.digest(ids),warm=probes,reset=probes[::-1],
                             delivered=[t for r in probes+rows+probes[::-1] for t in r["tokens"]],rows=rows,
                             kernels=["llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu greedy AVX2"],
                             metrics=dict(calls=calls,prompt=64,tokens=sum(r["output_n"] for r in rows))))
    doc=dict(meta=m,inputs=inputs,launches=launches)
    doc["result"]=q.evaluate(doc)[0]
    return doc


def timed(score,pairs=4):
    h,m,inputs,gold,_=q.proof(dump(score))
    entries=[]
    for pair,arm,_ in ck.order(pairs):
        e=deepcopy(score["launches"][c.ARMS.index(arm)])
        del e["trace"],e["delivered"]
        e.update(pair=pair,controls=ck.controls(arm,False),rows=[],submitted=q.tasks(pair))
        for i,k in enumerate(e["submitted"]):
            s=i%8
            start=i//8*64+s*5
            e["rows"].append(dict(gold[k],slot=s,clock_ns=[start,start+64-2*s-int(arm=="gaps")]))
        e["wall_ns"]=max(r["clock_ns"][1] for r in e["rows"])
        entries.append(e)
    return dict(meta=q.timed_meta(h,m,pairs),launches=entries,summary=q.summary(entries,m,inputs,gold,pairs))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score=fixture()
        cls.timing=timed(cls.score)

    def test_scores_and_timing(self):
        summary=q.check_timing(dump(self.timing),dump(self.score))
        self.assertEqual(len(summary["per_request"]),32)
        self.assertEqual(summary["per_request"]["city"]["latency_ms"]["wins"],4)
        for n in (4,6,8):
            trials=list(ck.order(n))
            for i in range(0,len(trials),4):
                block=trials[i:i+4]
                self.assertEqual(len({tuple(q.tasks(p)) for p,a,_ in block}),1)
                self.assertEqual({a for p,a,_ in block[::2]},{"pool8","gaps"})

    def test_controls(self):
        import bench
        args=SimpleNamespace(binary="server",model="model",scores=True)
        for args.scores in (True,False):
            for arm in c.ARMS:
                argv=["server","-m","model",*v.flags(arm)]
                env=v.controls("solo" if arm=="solo" else "pool8",False)
                if not args.scores: del env["LLMCPU_TEST_SLOT_LOGITS"]
                bench.configure({},argv,env,args,arm)
                self.assertEqual(env,(v.controls if args.scores else ck.controls)(arm,False))

    def test_archive(self):
        import publish
        import report
        m=self.score["meta"]
        native={"binary":m["server_sha256"],"sources":m["source"]}
        ref=dump(self.score)+b"\n"
        queue=deepcopy(self.timing)
        queue["meta"]["proof_sha256"]=c.sha(ref)
        checked={}
        for suffix,doc in (("scores",self.score),("time4",queue)):
            k="gapchat62-q3-"+suffix
            body=dump(doc)+b"\n"
            lines=[publish.logline(e) for e in doc["launches"]]+[f"Verified {k}.json {c.sha(body)}"]
            log=("\n".join(lines)+"\n").encode()
            checked[k]=publish.record(k,body,log,native,lambda key:(ref,None))
            with self.assertRaises(ValueError): publish.record(k,body+b"\n",log,native,None)
        publish.coverage(checked,False)
        with self.assertRaises(ValueError): publish.coverage(checked,True)
        self.assertIn(b"| city | 2 | 2 | eos |",report.report(checked))
        with self.assertRaises(ValueError):
            publish.record("gapchat62-q3-scores",ref,b"wrong",native,None)

    def test_corruption(self):
        for key in ("digest","mask","output","stop","case","probe","metric"):
            d=deepcopy(self.score)
            e=d["launches"][2]
            trace=e["trace"]
            i=next(i for i,x in enumerate(trace) if x.startswith("llmcpu gaps "))
            if key=="mask": trace[i]=trace[i].replace("0 1 3","0 1 1")
            if key=="digest": trace[i+2]=trace[i+2].rsplit(" ",1)[0]+" "+"0"*64
            if key=="output": e["rows"][8]["text_sha256"]="e"*64
            if key=="stop": e["rows"][0]["stop"]="limit"
            if key=="case": e["rows"][4]["case"]="city"
            if key=="probe": e["reset"][0]["slot"]=3
            if key=="metric": e["metrics"]["calls"]+=1
            with self.subTest(key=key),self.assertRaises(ValueError): q.proof(dump(d))

    def test_bad_timing(self):
        for key in ("proof","clock","id","answer","pair","summary"):
            d=deepcopy(self.timing)
            e=d["launches"][1]
            if key=="proof": d["meta"]["proof_sha256"]="0"*64
            if key=="clock": e["rows"][9]["clock_ns"]=[0,40]
            if key=="id": e["controls"]["LLMCPU_TEST_IDS"]="1"
            if key=="answer": e["rows"][5]["text_sha256"]="0"*64
            if key=="pair": e["pair"]=3
            if key=="summary": d["summary"]["per_request"]["city"]["latency_ms"]["wins"]=1
            with self.subTest(key=key),self.assertRaises(ValueError): q.check_timing(dump(d),dump(self.score))


if __name__=="__main__":
    unittest.main()
