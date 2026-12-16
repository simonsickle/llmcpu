"""Synthetic checks only. These do not access a GGUF or run any server."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import unittest

import recent as r

PINS = None


def entry(phase,arm,counts=(8,8,8,0,0,0,0),duration=1,miss=False):
    ref = r.reference()
    timed = phase=="time"
    events = sorted(r.p.REQUIRED)
    assert len(counts)==7 and all(0<=n<=24 for n in counts)
    last = max([9+j for j,n in enumerate(counts) if n] or [-1])
    previous = 0
    # The mock uses separated, single-expert runs in all 24 layers.
    # A count of one contributes the volume of a four-expert layer.
    for i,n in enumerate([0]*9+list(counts)):
        lost = int(miss and i==last and arm=="observe")
        hints = r.p.WINDOW if i<8 or lost else 0
        if arm!="layer":
            follow = int(i%8!=0 and previous)
            keep = int(not hints)
            runs = n*12
            skip = 3*runs if arm=="active" else 0
            events.append(f"{r.HEAD}mode {1 if arm=='observe' else 2} follow {follow} keep {keep} layers 24 "
                          f"runs {runs} windows 864 candidates {3*runs} skip {skip} missed {lost} "
                          f"candidate_bytes {runs*r.STRIDE} missed_bytes {lost*r.p.WINDOW}")
            previous = keep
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


def fixture(proof=None,counts=(8,8,8,0,0,0,0),miss=False):
    phase = "check" if proof is None else "time"
    doc = dict(phase=phase,proof_sha256=r.digest(proof) if proof else None,config=r.config(phase,PINS),
               launches=[entry(phase,arm,counts,duration=2 if arm=="layer" else 1,miss=miss)
                         for group in r.schedule(phase) for arm in group])
    doc["summary"] = r.summary(doc)
    return doc


class Recent(unittest.TestCase):
    def test_source_inventory(self):
        files = r.table(PINS)
        r.identity(PINS)
        for key in (*r.CSV_FILES,*r.table(r.Q4.read_bytes()),"scripts/local.py","src/desktop/gap_rows.cmake"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                r.identity(r.ledger(files|{key:"0"*64}))
        parent = r.table(r.GAPS.read_bytes())
        for key in r.CHANGED-{r.ADDED}:
            with self.subTest(key=key),self.assertRaises(ValueError):
                r.identity(r.ledger(files|{key:parent[key]}))
        swapped = files.copy()
        swapped["src/unexpected.cpp"] = swapped.pop("Makefile")
        missing = {k:h for k,h in files.items() if k not in r.CSV_FILES}
        for bad in (swapped,files|{"src/unexpected.cpp":"0"*64},missing):
            with self.assertRaises(ValueError):
                r.identity(r.ledger(bad))

    def test_timing_gate_requires_both(self):
        for counts,opened in [((8,8,8,0,0,0,0),True),((8,8,7,0,0,0,0),False),
                             ((12,12,0,0,0,0,0),False),((0,)*7,False)]:
            doc = fixture(counts=counts)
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
            doc["launches"][pos] = entry("check",doc["launches"][pos]["arm"],counts=(0,)*7)
            self.assertFalse(r.summary(doc)["gate_open"])

    def test_observer_miss_closes_gate(self):
        doc = fixture(miss=True)
        self.assertFalse(doc["summary"]["gate_open"])
        self.assertEqual(doc["summary"]["coverage"]["observe"]["repeat_decode"]["missed"],1)
        r.validate(r.encode(doc),PINS)
        with self.assertRaises(ValueError):
            r.prerequisite(PINS,r.encode(doc))

    def test_coverage(self):
        report = fixture()["summary"]
        self.assertEqual(report["fp32_per_arm"],3217408)
        self.assertEqual(report["coverage"]["active"]["repeat_decode"]["skip"],864)
        self.assertEqual(report["coverage"]["observe"]["repeat_decode"]["candidate_bytes"],1269043200)
        for arm in r.MODE:
            for phase,n in (("first_graph",1),("decode",7),("repeat_first_graph",1),("repeat_decode",7),
                            ("repeat",8)):
                x = report["coverage"][arm][phase]
                self.assertEqual((x["routes"],x["graphs"]),(24*n,n))
                self.assertEqual(x["windows"],0 if arm=="layer" else 864*n)
                if arm!="active" or phase not in ("repeat_decode","repeat"):
                    self.assertEqual(x["skip"],0)

    def test_statistics_and_low_coverage_measured_launch(self):
        proof = r.encode(fixture())
        trial = fixture(proof,counts=(0,)*7)
        r.validate(r.encode(trial),PINS,proof)
        self.assertEqual([x["repeat_decode"]["skip"] for x in trial["summary"]["active_coverage"]],[0]*6)
        self.assertEqual(trial["config"]["primary"],"repeat_decode_s")
        result = trial["summary"]["repeat_decode_s"]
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
        for a,b in (("routes 24","routes 23"),("layers 24","layers 23"),("follow 0","follow 1"),
                    ("keep 0","keep 1"),("mode 2","mode 1"),("windows 864","windows 863"),
                    ("runs 96","runs 95"),("candidates 288","candidates 287"),("skip 288","skip 0"),
                    ("missed 0","missed 1"),("candidate_bytes 423014400","candidate_bytes 423014399"),
                    ("missed_bytes 0","missed_bytes 1"),("projections 72","projections 71"),
                    ("fallback 0","fallback 1"),("selected_bytes 1269043200","selected_bytes 1269043201")):
            doc = fixture()
            lines = doc["launches"][2]["events"]
            i = next(j for j,s in enumerate(lines) if a in s)
            lines[i] = lines[i].replace(a,b)
            with self.subTest(change=a),self.assertRaises(ValueError):
                r.windows(lines,"active")

    def test_prompt_boundary_and_missing_history(self):
        for graph in (0,1,8,9):
            lines = entry("check","active")["events"]
            events = [j for j,s in enumerate(lines) if s.startswith(r.HEAD)]
            if graph!=9:
                lines[events[graph]] = lines[events[9]].replace("keep 1","keep "+str(int(graph==8)))
            else:
                lines[events[graph]] = lines[events[graph]].replace("follow 1","follow 0")
            with self.subTest(graph=graph),self.assertRaises(ValueError):
                r.windows(lines,"active")

    def test_order_and_misses(self):
        lines = entry("check","observe",miss=True)["events"]
        i = next(j for j,s in enumerate(lines) if "missed 1" in s)
        for a,b in (("missed 1","missed 0"),("missed_bytes 2097152","missed_bytes 2097153"),
                    ("skip 0","skip 288")):
            bad = list(lines)
            bad[i] = bad[i].replace(a,b)
            with self.subTest(change=a),self.assertRaises(ValueError):
                r.windows(bad,"observe")
        for bad in (lines[:i]+lines[i+1:],lines+[lines[i]],lines[:i]+lines[i:i+2][::-1]+lines[i+2:]):
            with self.assertRaises(ValueError):
                r.windows(bad,"observe")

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
