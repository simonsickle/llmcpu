"""Synthetic IPC transcripts for the direct scheduler. No child processes are launched."""
from copy import deepcopy
import json
import unittest

import control as c
from control import r
from test_kv import fixture


def simulated(check,prefix=517,proof=None):
    primary=fixture(prefix=0)
    parent=json.dumps(primary).encode()
    alias=primary["settings"]["model"]
    cfg=c.settings(alias,check,prefix)
    ids,ref=c.compare(cfg,primary)
    headers={}
    events={}
    for key in c.ARMS:
        original=primary["phases"][key]
        headers[key]={**original["header"],"tokens":ids[:max(cfg["lengths"])]}
        events[key]=original["events"] if check else []
    build=dict(binary={"direct":"3"*64,"kvwide.cpp":r.WRAPPER,"direct.cpp":r.sha(c.derive.make())},
               drivers={name:r.digest(c.HERE/name) for name in c.DRIVERS},controller=r.digest(c.HERE/"control.py"))
    records=[]
    base=0
    clock=1_000_000
    for n,command,mode,pair,place in c.signals(cfg):
        top,scores=ref[n]
        if command=="P":
            row=dict(prefix=n,seed=top[0],score=scores[0])
        elif command=="D":
            row=dict(prefix=n,scores=scores,base=base)
            if mode:
                base=n//256*256
        else:
            row=dict(prefix=n,mode=mode,place=place,pair=pair,top=top,usage=[0]*4)
            if command=="T":
                times=[100 if mode else 200]*16
                row.update(hits=[],wall_ns=times,cpu_ns=times,window=[clock+1,clock+4000],
                           host=[clock,clock+5000],parked_ticks=0)
                clock+=6000
            else:
                hits=[[0,0,(n+i+1)*224*mode,(n+i+1)*224*mode] for i in range(16)]
                row.update(hits=hits,wall_ns=[],cpu_ns=[],window=[0,0])
        records.append(row)
    doc=dict(settings=cfg,build=build,records=records,headers=headers,events=events,
             summary=c.summarize(cfg,records),primary_sha256=r.sha(parent),
             proof_sha256=r.sha(proof) if proof else None)
    return doc,parent


class Direct(unittest.TestCase):
    def test_primary_subset(self):
        proof,parent=simulated(True)
        c.verify(proof,parent)
        raw=json.dumps(proof).encode()
        timed,_=simulated(False,proof=raw)
        c.verify(timed,parent,raw)
        self.assertEqual(timed["summary"]["517"]["wall_ns"]["paired"],2)

    def test_all(self):
        doc,parent=simulated(True,0)
        c.verify(doc,parent)
        self.assertEqual(len(doc["records"]),24)
        self.assertEqual(doc["summary"]["fp32_per_arm"],7748736)

    def test_hits_and_order(self):
        doc,parent=simulated(True)
        doc["records"][3]["hits"][0]=[224*518,224*518,0,0]
        with self.assertRaisesRegex(ValueError,"coverage"):
            c.verify(doc,parent)
        doc,parent=simulated(True)
        doc["events"]["plain"].append(r.GROUP)
        with self.assertRaisesRegex(ValueError,"evidence"):
            c.verify(doc,parent)

    def test_overlap(self):
        proof,parent=simulated(True)
        raw=json.dumps(proof).encode()
        timed,_=simulated(False,proof=raw)
        for key,value in (("window",[1,5000]),("host",[1,2]),("parked_ticks",2),
                          ("pair",1),("wall_ns",[600]*16),("hits",[[0]*4]*16)):
            row=deepcopy(timed["records"][6])
            row[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.check_record(timed["settings"],{517:(row["top"],[])},(517,"T",0,0,0),row,0)
        overlap=timed["records"][7]
        overlap["host"]=[1,overlap["host"][1]]
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            c.verify(timed,parent,raw)


if __name__=="__main__":
    unittest.main()
