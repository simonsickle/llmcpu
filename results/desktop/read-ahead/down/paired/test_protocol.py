"""Synthetic reports constructed in memory only. Never time or launch a model."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import tempfile
import unittest
import sys

import protocol as p
from protocol import proof
from run import dry


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.h=proof.helpers(Path(cls.tmp.name),args.repo,proof.build(),args.history,None)
        cls.cases={}
        for q in p.QUESTIONS:
            cfg=p.config(cls.h,q,args.proof_root)
            comp,_=p.prerequisite(cls.h,"compare-"+q,args.proof_root)
            rows={}
            for arm in ("layer","split"):
                rec=deepcopy(comp["arms"][arm])
                rec.pop("summary")
                rec.pop("environment")
                resident=rec.pop("resident")
                events=[re.sub(r"(clocks|first_ns|down_ns) \d+",r"\1 0",s) for s in rec.pop("events")]
                rows[arm]=dict(arm=arm,controls=p.env(arm),flags=p.FIXED,pool=p.POOL,cpus=p.CPUS,
                               resident=resident,events=events,result=rec)
            cls.cases[q]=(cfg,rows)

    def fixture(self,q,n):
        cfg,rows=self.cases[q]
        out=[]
        costs=[]
        for i in range(n):
            pair=[]
            measurements={}
            for j,arm in enumerate(p.schedule(i)):
                row=dict(deepcopy(rows[arm]),index=i,position=j)
                pair.append(row)
                measurements[arm]=p.check_row(self.h,cfg,row,i,j)
            out.append(pair)
            costs.append(measurements)
        return dict(config=cfg,runs=out,pairs=n,previous=None,summary=p.metrics(costs))

    def test_launch(self):
        dry(self.h[1])

    def test_rotations(self):
        self.assertEqual("".join("A" if k=="layer" else "B" for k in p.ORDER),"ABBABAAB")
        for i in range(0,8,2):
            self.assertEqual(p.schedule(i),tuple(reversed(p.schedule(i+1))))
        for q in p.QUESTIONS:
            cfg,_=self.cases[q]
            pilot=self.fixture(q,4)
            doc=self.fixture(q,8)
            p.validate(self.h,cfg,pilot)
            p.validate(self.h,cfg,doc)
            previous=json.dumps(pilot).encode()
            doc["previous"]=proof.sha(previous)
            p.validate(self.h,cfg,doc,previous)
            with self.assertRaises(ValueError):p.validate(self.h,cfg,doc)
            with self.assertRaises(ValueError):p.validate(self.h,cfg,doc,previous+b"\n")

    def test_evidence(self):
        cfg,_=self.cases["code"]
        original=self.fixture("code",4)
        for i in range(14):
            doc=deepcopy(original)
            row=doc["runs"][0][1]
            if i==0:row["controls"]["LLMCPU_RAW_DOWN_TIME"]="1"
            elif i==1:row["controls"].pop("LLMCPU_RAW_DOWN")
            elif i==2:row["flags"].remove("--no-cache-prompt")
            elif i==3:row["events"]=[s.replace("clocks 0","clocks 1") for s in row["events"]]
            elif i==4:row["events"]=[s.replace("finished ","failed ") for s in row["events"]]
            elif i==5:row["result"]["repeat"]["output_sha256"]="a"*64
            elif i==6:row["result"]["launch"]["read_bytes"]+=1
            elif i==7:doc["summary"]["launch_wall_s"]["paired"]+=1
            elif i==8:row["resident"]=1
            elif i==9:doc["runs"][0].reverse()
            elif i==10:doc["config"]["proofs"]["full"]["log"]="0"*64
            elif i==11:row["events"].pop()
            elif i==12:row["result"]["first"]["ttft_s"]=0
            else:row["cpus"]=[0,2,3]
            with self.assertRaises(ValueError,msg=str(i)):p.validate(self.h,cfg,doc)

    def test_inactive(self):
        full,_=p.prerequisite(self.h,"full",args.proof_root)
        decode,_=p.prerequisite(self.h,"decode",args.proof_root)
        q,_=p.prerequisite(self.h,"compare-code",args.proof_root)
        for row in full["arms"]["split"]["summary"]["groups"]:
            row.update(deferred=0,cold=0,finished=0)
        with self.assertRaises(ValueError):p.gates("code",full,decode,q)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--history",action="store_true")
    parser.add_argument("--proof-root",type=Path)
    args,extra=parser.parse_known_args()
    unittest.main(argv=[__file__]+extra)
