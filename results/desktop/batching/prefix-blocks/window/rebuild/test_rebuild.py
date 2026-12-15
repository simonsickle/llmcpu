"""Synthetic mutations of the published eight-request proof. No executable or weights needed."""
from copy import deepcopy
from itertools import permutations
import json
import unittest

import check
import gate as g


def fixture(alias,avx2):
    runs={name:dict(arm,rows=arm["rows"].copy()) for name,arm in g.reference(alias)["runs"].items()}
    for name,arm in runs.items():
        arm["launch"]=deepcopy(g.launch_contract(name,avx2))
        if avx2:
            arm["events"]=g.reduced_markers(alias).copy()
    return dict(meta=g.metadata(alias,avx2,g.SERVER[avx2]),runs=runs)


class RebuiltWindow(unittest.TestCase):
    def test_all_fixed_endpoint_orders(self):
        # Derive every edge directly from the IDs, independently of the planner and prefix bound.
        for alias in g.ALIASES:
            runs=g.reference(alias)["runs"]
            prompts=[row["ids"] for row in runs["fresh"]["rows"]]
            edge={}
            for i,j in permutations(range(8),2):
                a,b=prompts[i],prompts[j]
                edge[i,j]=max(k for k in range(0,min(len(a),len(b)),256) if a[:k]==b[:k])
            scores={}
            for middle in permutations(range(1,7)):
                order=(0,*middle,7)
                scores[order]=sum(edge[i,j] for i,j in zip(order,order[1:]))
            self.assertEqual(len(scores),720)
            self.assertEqual(max(scores.values()),5120)
            self.assertEqual(sum(n==5120 for n in scores.values()),8)
            self.assertEqual(scores[tuple(runs["window"]["order"])],5120)
            self.assertEqual(scores[tuple(range(8))],768)

    def test_complete(self):
        raw = [(name,json.dumps(fixture(*k)).encode(),None) for k,name in check.NAMES.items()]
        summary=check.validate(raw,g.SERVER,True)
        self.assertEqual(sum(s["fp32_per_arm"] for s in summary.values()),25739648)
        self.assertEqual({tuple(s["credits"]) for s in summary.values()},{(0,768,5120)})
        with self.assertRaises(ValueError):
            check.validate(raw[:3],g.SERVER,True)
        with self.assertRaises(ValueError):
            check.validate([raw[0],raw[0]],g.SERVER,False)

    def test_score_drift_in_all_three_arms(self):
        d=fixture("granite-moe",True)
        for name,arm in d["runs"].items():
            arm["rows"][0]=dict(arm["rows"][0],scores=arm["rows"][0]["scores"].copy())
            arm["rows"][0]["scores"][0]="1"*64
            arm["trace"]=g.proof.trace_for(arm["rows"],49155,name!="fresh")
        with self.assertRaisesRegex(ValueError,"prior scores"):
            g.validate(d)

    def test_launch_and_trace(self):
        d=fixture("qwen3-0.6b",False)
        m=d["meta"]
        for key,value in (("avx2",True),("server_sha256",g.SERVER[True]),("steps",64),
                          ("weights","repack"),("temperature",False),("client_sha256","0"*64)):
            with self.subTest(field=key), self.assertRaises(ValueError):
                g.validate({**d,"meta":{**m,key:value}})
        original=d["runs"]["window"]
        for key,value in (("affinity",[0,2]),("controls",g.controls("fresh",False)),
                          ("flags",g.FLAGS+["--cache-prompt"]),("emitted",original["order"]),
                          ("slot",dict(original["launch"]["slot"],llmcpu_prefix_block=256.0))):
            bad={**original,"launch":{**original["launch"],key:value}}
            with self.subTest(field=key),self.assertRaises(ValueError):
                g.validate_arm(m,"window",bad)
        for key,value in (("trace",original["trace"][:-1]),("order",list(range(8))),
                          ("rows",original["rows"][:-1]),("events",g.reduced_markers(m["model"]))):
            with self.subTest(field=key),self.assertRaises(ValueError):
                g.validate_arm(m,"window",{**original,key:value})

    def test_isa_and_request_ownership(self):
        d=fixture("granite-moe",True)
        arm=d["runs"]["window"]
        for marker in ("llmcpu Q4_K raw GEMV AVX-512 VNNI","llmcpu unrelated"):
            with self.subTest(marker=marker),self.assertRaises(ValueError):
                g.validate_arm(d["meta"],"window",{**arm,"events":sorted(arm["events"]+[marker])})
        for k,v in (("cache_n",0),("prompt_n",5),("text","new"),("tokens",[0]*8),
                    ("ids",[1]*1100),("scores",["1"*64]*8),("original",True)):
            rows=arm["rows"].copy()
            rows[1]={**rows[1],k:v}
            with self.subTest(key=k),self.assertRaises(ValueError):
                g.validate_arm(d["meta"],"window",{**arm,"rows":rows})

    def test_log_and_duplicates(self):
        doc=fixture("qwen3-0.6b",True)
        raw=json.dumps(doc).encode()
        with self.assertRaises(ValueError):
            check.record(raw,g.SERVER,b"PASS\n")
        with self.assertRaises(ValueError):
            check.record(b'{"meta":{},'+raw[1:],g.SERVER)


if __name__=="__main__":
    unittest.main()
