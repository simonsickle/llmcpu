"""Check synthetic reductions, all without models, executables or a network."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
import protocol as p
import study

M=list(range(100,108))
TAIL=[102,5,103,6,104,105,102,5,103,7,104,8]
FIXTURE=Path.cwd()/p.FIXTURE


def synth(mode):
    qs=p.questions(mode,FIXTURE)
    texts=["482",None] if mode=="smoke" else ["482","2","5","7","Paris","R117","Cedar",None,"Paris"]
    arms=[]
    for alias in p.ALIASES:
        a=dict(arm=alias,flags=p.FLAGS,controls=p.ENV,slots=[p.SLOT],masks=[[0,2,4]],operations=sorted(p.OPS),
               kv=[2048,512],marker_ids=M,suffix=TAIL,rows=[])
        prior=[]
        lines=["CPU_Mapped model buffer size",*p.OPS]
        samples=[]
        for i,(q,text) in enumerate(zip(qs,texts,strict=True)):
            limit=text is None
            ids=[1]*50 if i==0 or mode=="smoke" else [2]*320 if i<4 else [3]*650
            ids=ids+[9 if i in (7,8) else 9 if i==4 else i+20]+TAIL
            generated=[51] if limit else [51,100]
            samples.append(generated)
            n=len(generated)
            use=i>0 and alias=="reuse"
            count=0
            if use:
                k=next((j for j,(x,y) in enumerate(zip(prior,ids)) if x!=y),min(len(ids),len(prior)))
                count=(k-1)//256*256 if k else 0
                lines.append(f"llmcpu prefix blocks {k} {previous_size} {len(ids)} {count}")
            row=dict(input=ids,rendered_sha256=p.digest(q),scores=[],marker=None,terminal=not limit,embedded=False,
                     output_sha256=p.digest(generated) if text else None,body_sha256=p.sha(text.encode()) if text else None,
                     reply=dict(id=q["id"],response=text,stop="limit" if limit else "eos",prompt_tokens=len(ids),
                                generated_tokens=n,answer_status="limit" if limit else "complete"),
                     counts=dict(prompt_n=len(ids)-count,cache_n=count,predicted_n=n,tokens_cached=len(ids)+n-1))
            for j,token in enumerate(generated):
                start=count if j==0 else len(ids)-1+j
                n_eval=len(ids)-count if j==0 else 1
                pre=int(j==0)
                lines.extend([f"llmcpu slots view 0 {n_eval} 0 {start} {pre} 1 {pre*n_eval}",
                              f"llmcpu slots scores 0 {len(ids)+j-1} {pre} 201088 "+p.digest([j,token]),
                              f"llmcpu delivered {token}"])
            a["rows"].append(row)
            prior=ids+generated[:-1]
            previous_size=len(ids)
        raw=b"creating non-SWA KV cache, size = 2048 cells\ncreating      SWA KV cache, size = 512 cells"
        a["operations"],a["kv"]=study.evidence(raw,a["rows"],samples,lambda _:lines)
        arms.append(a)
    doc=dict(meta=p.meta(mode,qs),all_ids_equal=True,arms=arms)
    doc["result"]=p.evaluate(doc,FIXTURE)
    return doc


class Audit(unittest.TestCase):
    def test_arms(self):
        for mode in ("smoke","complete"):
            doc=synth(mode)
            self.assertTrue(doc["result"]["passed"])
            doc["all_ids_equal"]=False
            self.assertFalse(p.evaluate(doc,FIXTURE)["passed"])
            doc["all_ids_equal"]=True
            doc["arms"][0]["rows"][0]["scores"][0]="f"*64
            self.assertFalse(p.evaluate(doc,FIXTURE)["passed"])

    def test_forgery(self):
        doc=synth("complete")
        for field,wrong in (("terminal",False),("embedded",True),("body_sha256","f"*64),("scores",[]),
                            ("marker",[320,333,333,0]),("delivery_verified",False)):
            bad=deepcopy(doc)
            bad["arms"][1]["rows"][2][field]=wrong
            with self.assertRaises(p.Invalid):
                p.evaluate(bad,FIXTURE)
        for k in ("prompt_n","cache_n","predicted_n","tokens_cached"):
            bad=deepcopy(doc)
            bad["arms"][1]["rows"][7]["counts"][k]+=1
            with self.assertRaises(p.Invalid):
                p.evaluate(bad,FIXTURE)
        bad=deepcopy(doc)
        bad["arms"][0]["rows"][7]["reply"]["response"]="placeholder"
        with self.assertRaises(p.Invalid):
            p.evaluate(bad,FIXTURE)

    def test_ordinal_replay(self):
        raw=(json.dumps(synth("complete"))+"\n").encode()
        class Proof:
            def read_bytes(self):
                return raw
        record=p.replay_record(Proof(),FIXTURE)
        self.assertEqual(len(record["ordinal_sha256"]),9)
        self.assertNotEqual(record["ordinal_sha256"][-2],record["ordinal_sha256"][-1])
        self.assertEqual(record["policies"],["reuse","recompute"])
        self.assertEqual(record["proof_sha256"],p.sha(raw))


if __name__=="__main__":
    unittest.main()
