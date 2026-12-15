"""Granite checks built on the published HTTP fixture, entirely in memory."""
from copy import deepcopy
from hashlib import sha256
import os
import unittest
from unittest.mock import patch

import run
import study as s

fixture = run.module("requests_fixture", s.REQUESTS/"test_audit.py")


def example(layout):
    cfg = s.settings(layout)
    files = dict.fromkeys((*s.HELPERS,*s.PUBLIC,"server","checker","run.py","study.py"),"7"*64)
    files.update(s.SOURCE, upstream="5"*64)
    ident = dict(files=files,settings=cfg)
    h = "a"*64
    proof = dict(kind="scores",identity=ident,rounds=1,fixed={},replay={},trials=[])
    timing = dict(kind="time",identity=ident,rounds=4,trials=[],proof_sha256=h)
    for report in (proof, timing):
        kind = "smoke" if report is proof else "paired"
        for row in fixture.example(kind,report["rounds"])["trials"]:
            if row["arm"]=="dual":
                row["arm"]="rows"
            row["kernels"]=sorted(s.req.COMMON | s.markers(layout,row["arm"]) |
                                  {s.MAPPED if layout=="mapped" else s.req.BASE})
            if report is proof:
                row["scores"]={k:[h]*n for k,(_,n) in s.req.CASES.items()}
            report["trials"].append(row)
    for arm in ("upstream",*s.ARMS):
        events = ([s.REFERENCE] if arm=="upstream" else
                  proof["trials"][s.ARMS.index(arm)]["kernels"])
        proof["fixed"][arm] = dict(events=events,values=dict(width=s.WIDTH,positions=456,
            logits=s.WIDTH*456,input_sha256=h,logits_sha256=h,top_sha256=h))
    def tag(ids):
        return sha256(s.sequence_ids(ids)).hexdigest()
    for row in proof["trials"][0]["requests"][-2:]:
        ids = row["stream_ids"]
        n, count = row["prompt_n"],len(ids)-1
        proof["replay"][row["case"]]=dict(events=[s.REFERENCE, f"llmcpu replay {n} {count}"],
            prefix_sha256=tag(row["prompt_ids"]), values=dict(width=s.WIDTH,positions=count,logits=count*s.WIDTH,
            input_sha256=tag(ids[:-1]),top_sha256=tag(ids[1:]),logits_sha256=h),
            top=ids[1:],sampler_differences=[],scores=[h]*count)
    timing["summary"]=s.summary(timing["trials"])
    return proof, timing, h


class Tests(unittest.TestCase):
    def test_environment(self):
        with patch.dict(os.environ,{"LLMCPU_GRANITE_ROWS":"1","LLMCPU_STOCK":"1","LLAMA_ARG_CTX":"99",
                                    "GGML_TEST":"y","LLMCPU_Q4_REPACK_GEMV":"1"}):
            self.assertNotIn(s.FLAG,run.env("prior"))
            self.assertNotIn("LLMCPU_STOCK",run.env("upstream"))
            opts = run.env("rows",True)
            self.assertEqual(opts[s.FLAG],"1")
            self.assertEqual(opts["LLMCPU_STOCK"],"0")
            self.assertFalse(set(opts)&{"LLAMA_ARG_CTX","GGML_TEST","LLMCPU_Q4_REPACK_GEMV"})

    def test_layouts(self):
        for layout in ("mapped","repack"):
            proof, timing, h = example(layout)
            s.verify(timing,proof,h)
            self.assertEqual(timing["summary"][s.req.A]["after_first_ms"]["wins"],4)
            self.assertEqual(timing["summary"][s.req.B]["predicted_ms"]["paired"],2)
            with self.assertRaises(ValueError):
                s.verify(timing,proof,"0"*64)
            for name in s.markers(layout,"rows"):
                bad = deepcopy(proof)
                bad["trials"][1]["kernels"].remove(name)
                with self.assertRaises(ValueError):
                    s.verify(bad)

    def test_mutations(self):
        proof, timing, h = example("repack")
        for path in [("fixed","rows","values","top_sha256"), ("replay",s.req.C,"scores",0),
                     ("trials",1,"scores",s.req.COLD,0),("trials",1,"scores",s.req.B,63),
                     ("trials",0,"requests",0,"text_sha256"),("trials",1,"requests",0,"delivered_sha256")]:
            bad = deepcopy(proof)
            target=bad
            for k in path[:-1]:
                target=target[k]
            target[path[-1]]="f"*64
            with self.subTest(field=path), self.assertRaises(ValueError):
                s.verify(bad)
        timing["trials"].reverse()
        with self.assertRaises(ValueError):
            s.verify(timing,proof,h)


if __name__=="__main__":
    unittest.main()
