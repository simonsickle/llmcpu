"""Exercise the archived gate with synthetic tokens only."""
import json
from unittest import TestCase, main

import protocol as p


def fixture(alias="granite-moe",ctx=4096,avx2=False):
    m=p.metadata(alias,ctx,avx2,"1"*64,{s:"3"*64 for s in p.SCRIPTS})
    n=ctx//2
    docs=[(key,[1]*(n+256)+[i+2]) for i,(key,_,_) in enumerate(p.QUESTIONS)]
    edges=[[4,3,2],[1]*(n-1),[1]*n,[1]*n+[7],[1]*n+[7],[1]*(ctx-10)]
    inputs=docs+list(zip(p.EDGE_NAMES,edges))
    isa="AVX2" if avx2 else "AVX-512 VNNI"
    if alias=="granite-moe":
        products=["llmcpu Q4_K raw GEMV "+isa,"llmcpu Q4_K routed tiled "+isa]
    else:
        mode="AVX2-FMA" if avx2 else isa
        products=["llmcpu Q8_0 GEMV "+mode,
                  "llmcpu Q8_0 "+("prompt" if avx2 else "16-token prompt")+" "+mode]
    markers=sorted(products+["llmcpu greedy AVX2"])

    def launch(arm,scores):
        rows=[]
        for key,ids in inputs if scores else docs:
            cache,_=p.audit.reuse(rows[-1] if rows else None,ids,"blocks" if arm=="reuse" else "fresh")
            row=dict(name=key,ids=ids,tokens=[7]*8,text="answer",text_sha256=p.sha(b"answer"),
                     prompt_n=len(ids)-cache,cache_n=cache)
            if scores:
                row["scores"]=["1"*64]*8
            else:
                row.update(wall_s=0.4,ttft_s=0.15,prompt_ms=20,predicted_ms=30)
            rows.append(row)
        data=dict(rows=rows,trace=p.trace(rows,m,arm,scores),events=markers,launch=p.contract(m,arm,scores))
        if not scores:
            data.update(queue_s=2 if arm=="reuse" else 3,setup_s=0.1)
        return data
    proof=dict(meta=m,scores=True,proof_sha256=None,rounds=[{arm:launch(arm,True) for arm in p.ARMS}])
    raw=json.dumps(proof).encode()
    timed=dict(meta=m,scores=False,proof_sha256=p.sha(raw),
               rounds=[{arm:launch(arm,False) for arm in seq} for seq in p.PAIRS])
    return proof,timed,raw


class LongContexts(TestCase):
    def test_granite(self):
        proof,timed,raw=fixture()
        p.verify(timed,proof=raw)
        self.assertEqual(p.summarize(proof)["fp32_per_arm"],3539160)
        self.assertEqual(p.summarize(timed)["queue_s"]["paired"],1.5)

    def test_qwen(self):
        proof,timed,raw=fixture("qwen3-0.6b",8192)
        p.verify(timed,proof=raw)
        self.assertEqual(p.summarize(proof)["fp32_per_arm"],10939392)
        self.assertEqual(p.summarize(proof)["credits"][3:],[0,0,3840,3840,4096,4096])

    def test_context(self):
        proof,timed,raw=fixture("qwen3-0.6b",4096,True)
        p.verify(proof)
        with self.assertRaises(ValueError):
            fixture("granite-moe",8192)
        with self.assertRaises(ValueError):
            p.verify(timed,proof=raw+b"\n")
        with self.assertRaises(ValueError):
            p.verify(proof,server="2"*64)

    def test_answer_credit(self):
        proof,_,_=fixture()
        m=proof["meta"]
        data=proof["rounds"][0]["reuse"]
        r=data["rows"][6]
        self.assertEqual(r["cache_n"],1792)
        for key,value in (("cache_n",2048),("tokens",[0]*8),("text","other"),("scores",["0"*64]*8)):
            changed={**r,key:value}
            if key=="cache_n":
                changed["prompt_n"]=1
            rows=data["rows"].copy()
            rows[6]=changed
            with self.subTest(key=key),self.assertRaises(ValueError):
                p.launch(m,"reuse",{**data,"rows":rows},True,proof["rounds"][0]["fresh"]["rows"])

    def test_launch_trace(self):
        proof,_,_=fixture()
        m=proof["meta"]
        data=proof["rounds"][0]["fresh"]
        for key,value in (("launch",p.contract(m,"reuse",True)),("events",["llmcpu greedy AVX2"]),
                          ("trace",data["trace"][:-1]),("rows",data["rows"][:-1])):
            with self.subTest(key=key),self.assertRaises(ValueError):
                p.launch(m,"fresh",{**data,key:value},True)

    def test_timing(self):
        _,timed,_=fixture()
        m=timed["meta"]
        data=timed["rounds"][0]["recompute"]
        for key,value in (("queue_s",0.1),("setup_s",False),("launch",p.contract(m,"recompute",True))):
            with self.subTest(key=key),self.assertRaises(ValueError):
                p.launch(m,"recompute",{**data,key:value},False)


if __name__=="__main__":
    main()
