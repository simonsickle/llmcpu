"""Replay pinned historical responses and synthetic timing/eviction records offline."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import office as r


PINS=Path(__file__).with_name("launch.sha256")
with patch.dict(sys.modules,{"holds":r}):
    prior=r.helper(r.BASE/"interleaved/test_holds.py",
                   "20cc335b5b935fd3fbfff0ce23632709426dfc45f50647152bb50a74bd755af1")
_edges=prior.diagnostic


def diagnostic(m,e):
    plain=r.history(m)
    arm=e["arm"]
    if e["case"]=="edges":
        _edges(m,e)
    else:
        e.update(launch=r.contract(m,arm),rows=[],vmhwm_kib=[],prefix=[],stdout=plain["stdout"])
        slots=r.SLOTS["eight"] if arm=="four" else [0]*8
        last={}
        for slot,base in zip(slots,plain["rows"],strict=True):
            n,marker=r.audit.reuse(last.get(slot),base["ids"],"blocks")
            if marker:
                e["prefix"].append(marker)
            tokens,scores=r.score_trace(dict(base,slot=0),m["width"])
            row=dict(base,slot=slot,cached=n,trace=[])
            for i,(token,score) in enumerate(zip(tokens,scores,strict=True)):
                pos,pp=len(base["ids"])-1+i,int(i==0)
                start=n if pp else pos
                count=pos-start+1
                row["trace"]+=[f"llmcpu slots view 0 {count} {slot} {start} {pp} 1 {count*pp}",
                              f"llmcpu slots scores {slot} {pos} {pp} {m['width']} {score}",
                              f"llmcpu delivered {token}"]
            last[slot]=dict(ids=row["ids"],tokens=tokens)
            e["rows"].append(row)
            e["vmhwm_kib"].append(100_000+len(e["rows"])*10_000)
    events=plain["markers"].copy()
    if arm=="four":
        size=(224 if m["key"]=="q2" else 1152)*1024**2
        events.extend(f"llmcpu KV pages {mode} {size} bytes" for mode in ("mapped","cleared"))
    e["markers"]=sorted(events)


prior.diagnostic=diagnostic
fixture=prior.fixture


class TestOffice(prior.TestHolds):
    def test_limit_is_not_a_natural_stop(self):
        rows=[dict(id=name,response="",stop="eos") for _,name,_ in r.h.q.QUESTIONS]
        for row,want in zip(rows,r.quality("eight",rows)["expected"],strict=True):
            row["response"]=want
        self.assertEqual(r.quality("eight",rows)["correct"],8)
        rows[1]["stop"]="limit"
        self.assertEqual(r.quality("eight",rows)["correct"],7)

    @classmethod
    def setUpClass(cls):
        cls.pins=PINS.read_bytes()
        cls.proof,cls.fallback=[r.encode(fixture("q3",cls.pins,p)) for p in ("check","avx2")]

    def test_controls(self):
        for key in r.MODELS:
            refs=[r.encode(fixture(key,self.pins,p)) for p in ("check","avx2")]
            for raw in refs:
                doc=r.validate(raw,self.pins)
                s=doc["summary"]
                old=r.history(doc["config"])
                self.assertEqual(s["eight"]["four"]["cached"],[0]*3+[1024]*5)
                self.assertEqual(s["eight"]["one"]["total"],768)
                self.assertEqual(s["edges"]["four"]["cached"],[0,0,0,0,768,0,0])
                self.assertEqual(s["eight"]["quality"]["correct"],5 if key=="q2" else 8)
                self.assertEqual(s["eight"]["quality"]["expected"][1],"Cedar")
                self.assertTrue(s["eight"]["quality"]["exact"][1])
                self.assertEqual(s["edges"]["quality"]["correct"],0)
                settings=deepcopy(doc["launches"][0]["launch"])
                settings["slot"]=settings.pop("slots")[0]
                self.assertEqual(settings,old["launch"])
            timed=fixture(key,self.pins,"time",*refs)
            clocks=r.validate(r.encode(timed),self.pins,*refs)["summary"]
            self.assertEqual(clocks["first_ms"]["wins"],4)
            self.assertEqual(clocks["follow_ms"]["one"],700)
            self.assertEqual(clocks["last_ms"]["four"],600)

    def test_history(self):
        # Both policies agree with each other on this substitution.
        # Only an independently pinned historical score can reject it.
        doc=r.validate(self.proof,self.pins)
        for e in doc["launches"][:2]:
            row=e["rows"][1]
            row["trace"][1]=row["trace"][1].rsplit(" ",1)[0]+" "+"a"*64
        with self.assertRaisesRegex(ValueError,"Historical scores"):
            r.validate(r.encode(doc),self.pins)

    def test_dense(self):
        doc=r.validate(self.proof,self.pins)
        self.reject(doc,[
            (("launches",0,"launch","controls","LLMCPU_PREFIX_DENSE"),"qwen2.5-1.5b"),
            (("launches",1,"launch","slots",0,"llmcpu_prefix_dense"),"qwen2.5-1.5b"),
            (("launches",1,"launch","controls","LLMCPU_SLOT_DENSE"),"qwen3-4b"),
            (("launches",1,"markers"),doc["launches"][0]["markers"]),
            (("summary","eight","quality","exact",1),False),
            (("summary","eight","historical_sha256"),"f"*64),
        ])
        self.reject(r.validate(self.fallback,self.pins),[
            (("launches",0,"markers"),doc["launches"][0]["markers"]),
        ])


if __name__=="__main__":
    p=ArgumentParser(add_help=False)
    p.add_argument("--pins",type=Path,default=PINS)
    args,rest=p.parse_known_args()
    PINS=args.pins
    unittest.main(argv=[__file__,*rest])
