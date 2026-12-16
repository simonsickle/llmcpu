"""Small, model-free tests. Fixtures never become benchmark captures."""
from copy import deepcopy
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch

import protocol as p
from protocol import s,req
import serve


def fixture(n):
    cfg=p.config(n)
    prior=p.history(n)
    fields=prior["identity"]["files"]
    # Synthetic executable IDs. Never use these in a real run.
    files={key:"f"*64 for key in p.manifest(p.ROOT,{k:None for k in p.EXES})}
    files.update({k:fields[k] for k in (*s.HELPERS,"upstream","tests/desktop_logits.cpp")})
    files.update({k:p.digest(p.DESKTOP/k) for k in p.PUBLIC})
    files.update({k:p.digest(p.HERE/k) for k in p.DRIVERS})
    files.update(p.SOURCE)
    files.update(server="1"*64,checker="2"*64)
    proof=dict(kind="proof",config=cfg,files=files,fixed={},trials=[],replay=prior["replay"])
    timed=dict(kind="time",config=cfg,files=files,proof_sha256="9"*64,trials=[])
    for arm in ("upstream",*p.ARMS):
        ref=deepcopy(prior["fixed"]["upstream" if arm=="upstream" else "prior"])
        ref["granite"]=p.fixed_markers(n,arm)
        proof["fixed"][arm]=ref

    with p.workload(cfg):
        for scoring,doc in ((True,proof),(False,timed)):
            for index,arm,cases in p.schedule(scoring):
                t=deepcopy(prior["trials"][0])
                t.pop("placement",None)
                t["launch"]=dict(args=p.flags(cfg),env=p.controls(arm,scoring),placement=p.placement(cfg))
                t["round"]=index
                t["arm"]=arm
                rows={r["case"]:r for r in t["requests"]}
                t["requests"]=[rows[case] for case in cases]
                t["kernels"]=[x for x in t["kernels"] if not x.startswith(s.PREFIX)]
                start=t["setup_ms"]
                for row in t["requests"]:
                    row["start_ms"]=start+1
                    start=row["start_ms"]+row["wall_ms"]
                if scoring:
                    t["trace"]=p.trace_receipt(p.transcript(n,arm,t["requests"],t["scores"]))
                else:
                    del t["scores"]
                    t["trace"]=p.timing_markers(n,arm)
                doc["trials"].append(t)
        timed["summary"]=p.clocks(timed["trials"])
    return proof,timed


class Protocol(unittest.TestCase):
    def test_proof_and_timing(self):
        for n in (2,4):
            proof,timed=fixture(n)
            p.verify(timed,proof,"9"*64)
            trace=proof["trials"][2]["trace"]
            self.assertEqual((trace["granite"],trace["q4"],trace["q6"],trace["lines"]),(4303,2244,2057,4879))
            self.assertEqual(timed["summary"]["sequence"]["wall_ms"]["paired"],1)
            self.assertEqual(timed["summary"]["sequence"]["wall_ms"]["opposite"],[1]*4)

    def test_schedule(self):
        with p.workload(p.config(4)):
            plan=list(p.schedule(False))
            self.assertEqual(len(plan),16)
            for i in range(0,8,2):
                self.assertEqual(plan[i][2],plan[i+8][2])
                self.assertNotEqual(plan[i][1],plan[i+8][1])
            for j in range(1,5):
                self.assertEqual({plan[i][2][j] for i in range(0,8,2)},{*req.WARM,s.LATE})

    def test_transcript(self):
        proof,_=fixture(2)
        t=proof["trials"][-1]
        events=p.transcript(2,"pipe",t["requests"],t["scores"])
        self.assertEqual(events[1:3],p.ROW_MARKS)
        self.assertTrue(events[3].startswith("llmcpu slots scores "))
        self.assertEqual(events[6:29],[p.layer(2,i) for i in range(23)])
        self.assertNotIn(p.layer(2,23),events)
        self.assertRaises(ValueError,p.require_trace,events[:29]+[p.layer(2,23)]+events[29:],events)
        self.assertRaises(ValueError,p.require_trace,events[:6]+events[7:],events)
        self.assertEqual(p.timing_markers(2,"pipe"), [*p.ROW_MARKS,p.MARK+"2 q6_K",p.MARK+"2 q4_K"])
        for invalid in (events[:-1],events[:1]+events[2:],events[:1]+events[1:],
                        events[:1]+[events[1]]+events[1:],events[1:]+events[:1]):
            if invalid==events:
                self.assertEqual(p.require_trace(invalid,events),t["trace"])
            else:
                self.assertRaises(ValueError,p.require_trace,invalid,events)

    def test_tamper(self):
        proof,timed=fixture(2)
        for field,change in (
                (("files","checker"),"d"*64),
                (("fixed","pipe","granite",1),"wrong layer"),
                (("trials",2,"scores",req.A,0),"0"*64),
                (("trials",1,"launch","env",p.FLAG),"1"),
                (("trials",1,"launch","placement","leader"),[0]),
                (("trials",2,"trace","granite"),4494),
                (("replay",s.LATE,"scores",0),"1"*64),
                (("trials",0,"requests",0,"cache_n"),1)):
            other=deepcopy(proof)
            obj=other
            for k in field[:-1]:
                obj=obj[k]
            obj[field[-1]]=change
            self.assertRaises(ValueError,p.verify,timed,other,"9"*64)
        bad=deepcopy(timed)
        bad["summary"]["sequence"]["wall_ms"]["paired"]=2
        self.assertRaises(ValueError,p.verify,bad,proof,"9"*64)
        bad=deepcopy(timed)
        bad["trials"][1]["launch"]["env"][p.DETAIL]="1"
        self.assertRaises(ValueError,p.verify,bad,proof,"9"*64)
        self.assertRaises(ValueError,p.verify,timed,proof,"8"*64)

    def test_launcher(self):
        # Exercise the real local.running argument builder and stop before spawn.
        # Both socket and Popen are replaced. No server or model is required.
        sys.path.insert(0,str(Path(os.environ.get("LIVE72_REPO",p.ROOT))/"scripts"))
        import local
        import bench_desktop as api
        rr=serve.base.module("request_runner",s.REQUESTS/"run.py")
        class Stop(Exception):
            pass
        model=Path(local.MODEL_FILES[s.MODEL])
        def halt(*args,**kw):
            raise Stop
        for n in (2,4):
            cfg=p.config(n)
            with p.workload(cfg),patch.object(local.socket,"socket") as socket, \
                 patch.object(serve.subprocess,"Popen",halt):
                socket.return_value.__enter__.return_value.getsockname.return_value=("127.0.0.1",10000)
                for phase in (True,False):
                    for plan in list(p.schedule(phase))[:3 if phase else 2]:
                        self.assertRaises(Stop,serve.launch,rr,None,api,local,model,
                                          Path("llama-server"),cfg,plan,phase)


if __name__=="__main__":
    unittest.main()
