"""Synthetic checks only. These do not access a GGUF or run any server."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import unittest

import ready as r

PINS = None


def entry(phase,arm,mixed=(8,8,8,0,0,0,0),duration=1):
    ref = r.reference()
    timed = phase=="time"
    events = sorted(r.p.REQUIRED)
    for i,n in enumerate([0,*mixed,*([0]*8)]):
        if arm!="layer":
            warm = 24-n if i else 0
            cold = 24-n-warm
            events.append(f"{r.HEAD}mode {1 if arm=='observe' else 2} routes 24 warm {warm} cold {cold} "
                          f"mixed {n} ready_experts {warm*4+n} reordered {n if arm=='active' else 0} errors 0")
        hints = (n+1)*4096 if i<8 else 0
        events.append("llmcpu raw GGUF demand routes 24 projections 72 "
                      f"selected_bytes {24*4*r.p.EXPERT} hint_bytes {hints} fallback 0")
    records,stats = r.windows(events,arm)
    rows = []
    for j in range(2):
        rows.append(dict(input_sha256=ref["input_sha256"],output_sha256=ref["output_sha256"],
                         prompt_tokens=1,cache=0,output_tokens=8,stop="limit",
                         scores=[] if timed else [f"{k:064x}" for k in range(8)],
                         arrival_s=[duration*i/8 for i in range(1,9)] if timed else []))
    costs = None
    if timed:
        def io(n):
            return {k:n for k in r.IO}
        response = dict(ttft_s=duration/8,wall_s=duration,output_sha256=ref["output_sha256"],**io(1))
        costs = dict(setup_s=0.125,input_sha256=ref["input_sha256"],ready=io(1),
                     launch=dict(ttft_s=1+duration/8,wall_s=1+duration,**io(2)),
                     first=response.copy(),repeat=response.copy(),through_repeat=io(3),
                     first_minus_repeat=dict(ttft_s=0.0,wall_s=duration-duration,**io(0)))
    return dict(arm=arm,cpus=r.p.CPUS,resident=0,status=0,flags=r.p.FLAGS+r.EXTRA,controls=r.controls(phase,arm),
                pool=r.p.POOL,rows=rows,events=events,coverage=r.coverage(records,stats),costs=costs)


def fixture(proof=None,mixed=(8,8,8,0,0,0,0)):
    phase = "check" if proof is None else "time"
    doc = dict(phase=phase,proof_sha256=r.digest(proof) if proof else None,config=r.config(phase,PINS),
               launches=[entry(phase,arm,mixed,duration=2 if arm=="layer" else 1)
                         for group in r.schedule(phase) for arm in group])
    doc["summary"] = r.summary(doc)
    return doc


class Ready(unittest.TestCase):
    def test_source_inventory(self):
        files = r.table(PINS)
        r.identity(PINS)
        for key in r.CSV_FILES:
            with self.subTest(key=key), self.assertRaises(ValueError):
                r.identity(r.ledger(files|{key:"0"*64}))
        swapped = files.copy()
        swapped["src/unexpected.cpp"] = swapped.pop("Makefile")
        missing = {k:h for k,h in files.items() if k not in r.CSV_FILES}
        for bad in (swapped,files|{"src/unexpected.cpp":"0"*64},missing):
            with self.assertRaises(ValueError):
                r.identity(r.ledger(bad))

    def test_timing_gate_requires_both(self):
        for mixed,opened in [((8,8,8,0,0,0,0),True),((8,8,7,0,0,0,0),False),
                             ((12,12,0,0,0,0,0),False),((0,)*7,False)]:
            doc = fixture(mixed=mixed)
            self.assertEqual(doc["summary"]["gate_open"],opened)
            proof = r.encode(doc)
            r.validate(proof,PINS)
            if opened:
                self.assertEqual(r.prerequisite(PINS,proof),r.digest(proof))
            else:
                with self.assertRaises(ValueError):
                    r.prerequisite(PINS,proof)
        for pos in (1,2):
            doc = fixture()
            doc["launches"][pos] = entry("check",doc["launches"][pos]["arm"],mixed=(0,)*7)
            self.assertFalse(r.summary(doc)["gate_open"])

    def test_statistics_and_low_mixed_measured_launch(self):
        proof = r.encode(fixture())
        trial = fixture(proof,mixed=(0,)*7)
        r.validate(r.encode(trial),PINS,proof)
        self.assertEqual(trial["summary"]["mixed"]["decode"],[0]*6)
        result = trial["summary"]["first_decode_s"]
        self.assertEqual(result["ratios"],[2]*6)
        self.assertEqual(result["wins"],6)
        self.assertEqual(result["combined"],2)
        with self.assertRaises(ValueError):
            r.validate(r.encode(trial),PINS)
        for edit in ("order","time","proof","timed-score","empty"):
            row = json.loads(r.encode(trial))
            a = row["launches"][0]["rows"][0]
            if edit=="order":
                row["launches"].reverse()
                row["launches"][0],row["launches"][2] = row["launches"][2],row["launches"][0]
            elif edit=="time":
                a["arrival_s"][2]=0
            elif edit=="proof":
                row["proof_sha256"]="f"*64
            elif edit=="timed-score":
                a["scores"]=["f"*64]
            else:
                row["launches"].pop()
            with self.assertRaises(ValueError):
                r.validate(r.encode(row),PINS,proof)

    def test_preceding_controls(self):
        for key,val in (("resident",1),("flags",[]),("cpus",[0,1,2]),("status",1),
                        ("operations",1),("events",[]),("coverage",{}),("controls",{})):
            doc = fixture()
            doc["launches"][2][key] = val
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.validate(r.encode(doc),PINS)
        for key,val in (("cache",1),("prompt_tokens",2),("output_tokens",7),
                        ("scores",["f"*64]*8),("stop","eos"),("output_sha256","a"*64)):
            doc = fixture()
            doc["launches"][1]["rows"][1][key] = val
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.validate(r.encode(doc),PINS)

    def test_bad_classification(self):
        for a,b in (("routes 24","routes 23"),("mixed 8","mixed 9"),("reordered 8","reordered 0"),
                    ("errors 0","errors 1"),("mode 2","mode 1"),("ready_experts 72","ready_experts 73"),
                    ("ready_experts 72","ready_experts 89"),("projections 72","projections 71"),
                    ("fallback 0","fallback 1"),("selected_bytes 1269043200","selected_bytes 1269043201")):
            doc = fixture()
            lines = doc["launches"][2]["events"]
            i = next(j for j,s in enumerate(lines) if a in s)
            lines[i] = lines[i].replace(a,b)
            with self.subTest(change=a),self.assertRaises(ValueError):
                r.validate(r.encode(doc),PINS)

    def test_position_and_native_output(self):
        ids = list(range(8))
        lines = []
        for j in ids:
            pp = int(j==0)
            lines.extend((f"llmcpu slots view 0 1 0 {j} {pp} 1 {pp}",
                          f"llmcpu slots scores 0 {j} {pp} {r.VOCAB} {j:064x}",f"llmcpu delivered {j}"))
        self.assertEqual(r.score_lines(lines*2,[ids,ids]),[[f"{k:064x}" for k in ids]]*2)
        for corrupt in [lines[:-1],lines+lines,lines[1:],lines[::-1]]:
            with self.assertRaises(ValueError):
                r.score_lines(corrupt,[ids])
        with self.assertRaises(ValueError):
            r.score_lines(lines,[ids[::-1]])


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,remaining = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*remaining])
